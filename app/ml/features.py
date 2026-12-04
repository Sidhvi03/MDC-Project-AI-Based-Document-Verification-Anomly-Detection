"""Step 7: feature engineering.

analyse_image()  runs the REAL pipeline of the web app on one image (preprocessing -> OCR -> fields ->
                 fingerprint) and returns everything the later steps need.
pair_features()  compares two fingerprints and returns the five similarity features

    I  invoice number   1.0 if equal, else Jaro-Winkler similarity
    V  seller name      trigram cosine similarity (fuzzy)
    D  invoice date     1 - |difference in days| / 365   (0 when a year or more apart)
    A  total amount     1 - |A1 - A2| / max(A1, A2)
    P  page appearance  pHash similarity, corrected for chance (random pages agree on ~50 % of the bits)

plus extra columns: three exact-match flags (I_exact, D_exact, A_exact) and the tax similarity T
(1 - |T1 - T2| / max(T1, T2), with T_exact). T is NOT one of the five features of the project plan; it exists
because a change of the tax amount alone is invisible to I, V, D, A and P. Step 9 compares the model with
and without it. A feature is None when one of the two
invoices does not have that value (e.g. the OCR could not read it).
The same function is used when the trained model checks a new upload, so training and use agree.
"""
import datetime
import time
from pathlib import Path

from app.config import PREPROCESSED_DIR
from app.modules.fingerprint import name_similarity, phash_similarity

FEATURES = ("I", "V", "D", "A", "P")
EXTRA_FEATURES = ("I_exact", "D_exact", "A_exact", "T", "T_exact")


# ------------------------------------------------------------------ similarity functions
def jaro_winkler(a, b, prefix_scale=0.1):
    """Jaro-Winkler similarity (0..1): rewards strings that agree in most characters and in the first few."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    window = max(max(len(a), len(b)) // 2 - 1, 0)
    a_hit, b_hit = [False] * len(a), [False] * len(b)
    matches = 0
    for i, ch in enumerate(a):
        for j in range(max(0, i - window), min(len(b), i + window + 1)):
            if not b_hit[j] and b[j] == ch:
                a_hit[i] = b_hit[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    k = transpositions = 0
    for i in range(len(a)):
        if a_hit[i]:
            while not b_hit[k]:
                k += 1
            if a[i] != b[k]:
                transpositions += 1
            k += 1
    jaro = (matches / len(a) + matches / len(b) + (matches - transpositions / 2) / matches) / 3
    prefix = 0
    for x, y in zip(a[:4], b[:4]):
        if x != y:
            break
        prefix += 1
    return jaro + prefix * prefix_scale * (1 - jaro)


def date_similarity(d1, d2):
    try:
        days = abs((datetime.date.fromisoformat(d1) - datetime.date.fromisoformat(d2)).days)
    except (TypeError, ValueError):
        return None
    return max(0.0, 1.0 - days / 365.0)


def amount_similarity(a1, a2):
    if a1 is None or a2 is None:
        return None
    a1, a2 = float(a1), float(a2)
    biggest = max(abs(a1), abs(a2))
    if biggest == 0:
        return 1.0
    return max(0.0, 1.0 - abs(a1 - a2) / biggest)


def pair_features(fp_a, fp_b):
    """Features of one pair of fingerprints (dicts with I, V, D, A, P). Missing values give None."""
    out = {k: None for k in FEATURES + EXTRA_FEATURES}
    if fp_a.get("I") and fp_b.get("I"):
        out["I_exact"] = 1.0 if fp_a["I"] == fp_b["I"] else 0.0
        out["I"] = 1.0 if out["I_exact"] else jaro_winkler(fp_a["I"], fp_b["I"])
    if fp_a.get("V") and fp_b.get("V"):
        out["V"] = min(1.0, name_similarity(fp_a["V"], fp_b["V"]))     # cosine can come out 1.0000000000000002
    d = date_similarity(fp_a.get("D"), fp_b.get("D"))
    if d is not None:
        out["D"] = d
        out["D_exact"] = 1.0 if fp_a["D"] == fp_b["D"] else 0.0
    a = amount_similarity(fp_a.get("A"), fp_b.get("A"))
    if a is not None:
        out["A"] = a
        out["A_exact"] = 1.0 if abs(float(fp_a["A"]) - float(fp_b["A"])) < 0.005 else 0.0
    p = phash_similarity(fp_a.get("P"), fp_b.get("P"))
    if p is not None:
        out["P"] = max(0.0, (p - 0.5) / 0.5)
    t = amount_similarity(fp_a.get("T"), fp_b.get("T"))
    if t is not None:
        out["T"] = t
        out["T_exact"] = 1.0 if abs(float(fp_a["T"]) - float(fp_b["T"])) < 0.005 else 0.0
    return out


# ------------------------------------------------------------------ the real pipeline on one image
def analyse_image(path, cache_dir):
    """Preprocessing -> OCR (cached) -> fields -> fingerprint, exactly as in app/main.py."""
    from app.ml.ocr_cache import cached_ocr
    from app.modules.extraction import extract_fields
    from app.modules.fingerprint import build_fingerprint
    from app.modules.ocr import extract_party_names_by_layout, field_evidence
    from app.modules.preprocessing import preprocess_image

    started = time.time()
    path = Path(path)
    prep, quality = preprocess_image(path)
    try:
        ocr = cached_ocr(prep, cache_dir)
        fields = extract_fields(ocr["text"])
        fields.update(extract_party_names_by_layout(prep, ocr=ocr))
        evidence = field_evidence(fields, ocr["words"])
        fingerprint = build_fingerprint(fields, prep)
        tax = fields.get("tax_amount")
        fingerprint["T"] = round(float(tax), 2) if tax is not None else None      # extra feature of Step 7
    finally:
        if Path(prep) != path and Path(prep).parent == PREPROCESSED_DIR:
            Path(prep).unlink(missing_ok=True)          # the corrected copy is not needed afterwards
    keep = ("invoice_no", "invoice_date", "seller", "client", "net_total", "tax_amount", "total")
    return {
        "ok": True,
        "fields": {k: fields.get(k) for k in keep},
        "confidence": {k: (evidence.get(k) or {}).get("conf") for k in ("invoice_no", "invoice_date", "seller", "total")},
        "fingerprint": fingerprint,
        "quality_problems": quality.get("problems", []),
        "applied": quality.get("applied", []),
        "ocr_mean_conf": ocr.get("mean_conf"),
        "seconds": round(time.time() - started, 2),
    }