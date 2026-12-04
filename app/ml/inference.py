"""Step 10: use the trained model inside the web app.

MlEngine.analyse() compares a NEW invoice with every earlier invoice:
  1. pair features (I, V, D, A, P, T) of the new invoice against each earlier one   (same function as in training)
  2. the selected model gives the probability of Unique / Duplicate / Modified for every earlier invoice
  3. the earlier invoice that looks most related (highest P(duplicate) + P(modified)) is the "match"
  4. its most probable class is the decision; a field-by-field table explains it
The result has the same keys as the rule-based detect_duplicate() (status, reason, match_id ...), so the rest
of the app does not care which engine produced it.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.ml.features import pair_features
from app.modules.extraction import extract_fields
from app.modules.fingerprint import build_fingerprint

LABELS = ["U", "D", "M"]
STATUS = {"U": "NO_MATCH", "D": "DUPLICATE", "M": "MODIFIED"}
WORD = {"U": "unique", "D": "duplicate", "M": "modified"}
MIN_CONTENT_FEATURES = 3          # of I, V, D, A the new invoice must have at least this many to be checked
MIN_COMPARABLE = 4          # of I, V, D, A, T both invoices need at least this many readable values to be compared
CONTENT = ("I", "V", "D", "A", "T")
PLAN_WEIGHTS = {"I": 0.30, "V": 0.25, "D": 0.15, "A": 0.20, "P": 0.10}


def record_fingerprint(record):
    """Fingerprint of an earlier invoice. Records saved before the tax feature existed get T from their stored OCR text."""
    raw = record.get("fingerprint")
    fp = None
    if raw:
        try:
            fp = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except ValueError:
            fp = None
    if fp is None:
        fp = build_fingerprint(record)
    if fp.get("T") is None and record.get("ocr_text"):
        tax = extract_fields(record["ocr_text"]).get("tax_amount")
        fp["T"] = round(float(tax), 2) if tax is not None else None
    return fp


def _weighted_score(f):
    """The plan's weighted score (for reference only; the decision comes from the model)."""
    parts = [(w, f[k]) for k, w in PLAN_WEIGHTS.items() if f.get(k) is not None]
    total = sum(w for w, _ in parts)
    return round(sum(w * v for w, v in parts) / total, 4) if total else None


def _row(label, key, current, matched, feats, exact_key=None):
    sim = feats.get(key)
    if sim is None:
        status = "missing"
    elif exact_key is not None:
        status = "match" if feats.get(exact_key) == 1.0 else "mismatch"
    else:
        status = "match" if sim >= 0.999 else ("similar" if sim >= 0.9 else "mismatch")
    return {"field": label, "key": key, "current": current, "matched": matched,
            "similarity": None if sim is None else round(float(sim), 3), "status": status}


def explain(new_fields, new_fp, old_record, old_fp, feats):
    """Field-by-field comparison table (this invoice vs the matched invoice)."""
    show = lambda v: "-" if v in (None, "") else v
    return [
        _row("Invoice number", "I", show(new_fields.get("invoice_no")), show(old_record.get("invoice_no")), feats, "I_exact"),
        _row("Seller", "V", show(new_fields.get("seller")), show(old_record.get("seller")), feats),
        _row("Invoice date", "D", show(new_fields.get("invoice_date")), show(old_record.get("invoice_date")), feats, "D_exact"),
        _row("Total amount", "A", show(new_fields.get("total")), show(old_record.get("total")), feats, "A_exact"),
        _row("Tax amount", "T", show(new_fp.get("T")), show(old_fp.get("T")), feats, "T_exact"),
        _row("Page appearance", "P", "image", "image", feats),
    ]


class MlEngine:
    def __init__(self, model, features, info=None):
        self.model, self.features, self.info = model, list(features), info or {}

    @classmethod
    def load(cls, artifacts_dir):
        """Load model_artifacts/selected_model.joblib; returns None if it is not there (the app then uses the rules)."""
        import joblib
        artifacts_dir = Path(artifacts_dir)
        model_file, info_file = artifacts_dir / "selected_model.joblib", artifacts_dir / "selected_model.json"
        if not model_file.exists() or not info_file.exists():
            return None
        info = json.loads(info_file.read_text(encoding="utf-8"))
        return cls(joblib.load(model_file), info["features"], info)

    def _probabilities(self, frame):
        if hasattr(self.model, "predict_proba"):
            return np.asarray(self.model.predict_proba(frame))                      # columns U, D, M
        labels = self.model.predict(frame)                                          # models without probabilities
        return np.array([[1.0 if lab == c else 0.0 for c in LABELS] for lab in labels])

    def analyse(self, new_fields, new_fp, history):
        """new_fields: extracted fields of the new invoice, new_fp: its fingerprint, history: earlier records."""
        present = sum(1 for k in "IVDA" if new_fp.get(k) not in (None, ""))
        model_info = {"id": self.info.get("id"), "name": self.info.get("name"), "features": self.features}
        if present < MIN_CONTENT_FEATURES:
            return {"engine": "random_forest", "status": "NOT_CHECKABLE", "label": "not_checkable", "decision": None, "score": None,
                    "confidence": None, "model": model_info,
                    "reason": "Too few fields could be extracted to compare with earlier invoices."}
        if not history:
            return {
                "engine": "random_forest",
                "status": "NO_MATCH",
                "label": "unique",
                "decision": None,
                "score": None,
                "confidence": None,
                "model": model_info,
                "match_id": None,
                "best_id": None,
                "comparison": [],
                "matched_fields": [],
                "conflicting_fields": [],
                "top_matches": [],
                "compared": 0,
                "skipped": 0,
                "reason": (
                    "No earlier invoice to compare with: "
                    "this is the first invoice."
                ),
            }

        old_fps = [record_fingerprint(r) for r in history]
        feats = [pair_features(new_fp, fp) for fp in old_fps]
        # A value the OCR could not read would be filled in by the model with a typical value, which for most features is
        # ~1.0 ("same"). So an earlier invoice with too few readable fields could look like a match for ANY new invoice.
        # Such records are not compared at all.
        usable = [i for i, f in enumerate(feats) if sum(f.get(k) is not None for k in CONTENT) >= MIN_COMPARABLE]
        skipped = len(history) - len(usable)
        if not usable:
            return {
                "engine": "random_forest",
                "status": "NOT_CHECKABLE",
                "label": "not_checkable",
                "decision": None,
                "score": None,
                "confidence": None,
                "model": model_info,
                "match_id": None,
                "best_id": None,
                "comparison": [],
                "matched_fields": [],
                "conflicting_fields": [],
                "top_matches": [],
                "compared": 0,
                "skipped": skipped,
                "reason": (
                    "Duplicate comparison is inconclusive: "
                    f"all {skipped} earlier invoice(s) "
                    "have insufficient comparable fields."
                ),
            }
        frame = pd.DataFrame([{k: feats[i].get(k) for k in self.features} for i in usable], columns=self.features)
        proba = self._probabilities(frame)
        
        related = proba[:, 1] + proba[:, 2]

        # Prefer a model-predicted duplicate when all five
        # readable content fields agree with the earlier record.
        def strong_duplicate(j):
            f = feats[usable[j]]
            predicted = LABELS[int(np.argmax(proba[j]))]

            return (
                predicted == "D"
                and f.get("I_exact") == 1.0
                and f.get("V") is not None
                and f["V"] >= 0.999
                and f.get("D_exact") == 1.0
                and f.get("A_exact") == 1.0
                and f.get("T_exact") == 1.0
            )

        # Rank strong duplicate matches first.
        # Otherwise retain the original relatedness criterion.
        def match_rank(j):
            return (
                int(strong_duplicate(j)),
                float(related[j]),
                float(np.max(proba[j])),
                _weighted_score(feats[usable[j]]) or 0.0
            )

        ranked = sorted(
            range(len(usable)),
            key=match_rank,
            reverse=True
        )

        local = ranked[0]
        best = usable[local]
        p = proba[local]
        decision = LABELS[int(np.argmax(p))]

        record, fp, f = history[best], old_fps[best], feats[best]
        table = explain(new_fields, new_fp, record, fp, f)
        order = ranked[:3]

        matched = [r["field"] for r in table if r["status"] in ("match", "similar") and r["key"] != "P"]
        conflicting = [r["field"] for r in table if r["status"] == "mismatch" and r["key"] != "P"]
        confidence = float(p[LABELS.index(decision)])

        if decision == "D":
            reason = f"Duplicate of earlier invoice #{record.get('id')}: the same invoice with no change in its details."
        elif decision == "M":
            reason = (f"Looks like earlier invoice #{record.get('id')} but with changed details"
                      + (f" ({', '.join(conflicting)})." if conflicting else "."))
        else:
            reason = f"No earlier invoice matches. The closest one (#{record.get('id')}) is judged to be a different invoice."
        if skipped:
            reason += f" ({skipped} earlier invoice(s) were not compared: too few readable fields.)"
        return {
            "engine": "random_forest", "status": STATUS[decision], "label": WORD[decision], "decision": decision,
            "confidence": round(confidence, 4), "score": _weighted_score(f), "reason": reason,
            "probabilities": {c: round(float(p[i]), 4) for i, c in enumerate(LABELS)},
            "match_id": record.get("id") if decision != "U" else None, "best_id": record.get("id"),
            "comparison": table, "matched_fields": matched, "conflicting_fields": conflicting,
            "top_matches": [{"id": history[usable[int(i)]].get("id"), "related": round(float(related[int(i)]), 4)} for i in order],
            "compared": len(usable), "skipped": skipped, "model": model_info,
        }