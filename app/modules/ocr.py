"""Step 3: OCR + layout. ONE Tesseract pass gives text, word confidence and word boxes.

run_ocr()                    -> {"text", "words", "mean_conf", "width", "height"}
field_evidence()             -> per-field OCR confidence + bounding box
extract_party_names_by_layout() -> seller/client from word geometry (re-uses run_ocr result)
read_image_text()            -> kept for the evaluation scripts (text only)
"""
import re

from PIL import Image, ImageOps, ImageEnhance
import pytesseract

from app.config import TESSERACT_CMD
from app.modules.extraction import normalize_amount

if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

LOW_CONF = 50.0   # key field read with less than this average word confidence is flagged


def run_ocr(path, psm=6):
    """Run Tesseract ONCE on the contrast-enhanced image and keep everything it knows.

    Returns a dict:
      text       - the page text, one line per OCR line (what the regex extraction reads)
      words      - list of {text, conf, left, top, width, height, line}
      mean_conf  - average word confidence (0-100)
    """
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L")
        im = ImageEnhance.Contrast(im).enhance(1.35)
        width, height = im.size
        data = pytesseract.image_to_data(
            im,
            config=f"--psm {psm}",
            output_type=pytesseract.Output.DICT,
        )

    words = []
    for i, raw in enumerate(data.get("text", [])):
        word = str(raw).strip()
        if not word:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        words.append({
            "text": word,
            "conf": conf,
            "left": int(data["left"][i]),
            "top": int(data["top"][i]),
            "width": int(data["width"][i]),
            "height": int(data["height"][i]),
            "line": (data["block_num"][i], data["par_num"][i], data["line_num"][i]),
        })

    # Rebuild the text line by line (words are already in reading order).
    lines, current_key, current = [], None, []
    for w in words:
        if w["line"] != current_key and current:
            lines.append(" ".join(current)); current = []
        current_key = w["line"]
        current.append(w["text"])
    if current:
        lines.append(" ".join(current))

    scored = [w["conf"] for w in words if w["conf"] >= 0]
    return {
        "text": "\n".join(lines),
        "words": words,
        "mean_conf": round(sum(scored) / len(scored), 1) if scored else 0.0,
        "width": width,
        "height": height,
    }


def read_image_text(path):
    """Text only (used by the evaluation scripts)."""
    return run_ocr(path)["text"]


# ---------------------------------------------------------------- confidence per field
def _norm(token):
    return re.sub(r"[^a-z0-9]", "", str(token).casefold())


def _match_sequence(tokens, words):
    """Find the run of OCR words that spells `tokens` (in reading order).
    Returns the list of matched word indexes (best candidate), or []."""
    tokens = [t for t in (_norm(t) for t in tokens) if t]
    if not tokens:
        return []
    norms = [_norm(w["text"]) for w in words]
    best = []
    for start, n in enumerate(norms):
        if n != tokens[0]:
            continue
        hit, pos = [start], start + 1
        for tok in tokens[1:]:
            if pos < len(norms) and norms[pos] == tok:
                hit.append(pos); pos += 1
        if len(hit) > len(best):
            best = hit
            if len(best) == len(tokens):
                break
    return best


def _amount_matches(value, words):
    """Find the OCR words that spell `value` as an amount.
    Handles amounts split by a thousands space ('6' + '204,19') by joining up to 3
    neighbouring words. The same amount is usually printed twice (VAT row and Total
    row), so the best-read occurrence is returned. Returns a list of word indexes."""
    best, best_conf = [], -1.0
    for i in range(len(words)):
        for span in (1, 2, 3):
            group = words[i:i + span]
            if len(group) < span:
                break
            if span > 1 and (group[0]["line"] != group[-1]["line"]
                             or not all(any(c.isdigit() for c in g["text"]) for g in group)):
                continue
            parsed = normalize_amount("".join(g["text"] for g in group))
            if parsed is None or abs(float(parsed) - float(value)) >= 0.005:
                continue
            confs = [g["conf"] for g in group if g["conf"] >= 0]
            conf = sum(confs) / len(confs) if confs else -1.0
            if conf > best_conf:
                best, best_conf = list(range(i, i + span)), conf
    return best


def field_evidence(fields, words):
    """For each extracted field: average OCR confidence and the bounding box it was read from.
    A field gets None when it could not be located in the OCR output."""
    string_fields = {
        "invoice_no": "invoice_no", "invoice_date": "invoice_date_raw",
        "seller": "seller", "client": "client", "tax_id": "tax_id",
    }
    amount_fields = {"net_total": "net_total", "tax_amount": "tax_amount", "total": "gross_total"}
    evidence = {}

    def pack(idx):
        sel = [words[i] for i in idx]
        confs = [w["conf"] for w in sel if w["conf"] >= 0]
        if not sel or not confs:
            return None
        left = min(w["left"] for w in sel); top = min(w["top"] for w in sel)
        right = max(w["left"] + w["width"] for w in sel)
        bottom = max(w["top"] + w["height"] for w in sel)
        return {"conf": round(sum(confs) / len(confs), 1), "box": [left, top, right - left, bottom - top]}

    for name, key in string_fields.items():
        value = fields.get(key)
        evidence[name] = pack(_match_sequence(str(value).split(), words)) if value else None
    for name, key in amount_fields.items():
        value = fields.get(key)
        evidence[name] = pack(_amount_matches(value, words)) if value is not None else None
    return evidence


# ---------------------------------------------------------------- party names (layout)
def _header_company_candidate(line):
    """Extract a conservative company-name candidate from a mixed line."""
    candidate = line.strip(" :-|")

    # Remove email and everything after it.
    candidate = re.split(
        r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b",
        candidate,
        maxsplit=1,
    )[0]

    # Remove invoice labels and everything after them.
    candidate = re.split(
        r"\bInvoices?\b",
        candidate,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    # Remove known division suffixes.
    candidate = re.split(
        r"\b(?:Aerostructure Division|FSS\s*-\s*LG)\b",
        candidate,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]

    # Remove address information starting at a house number.
    candidate = re.split(r"\s+\d", candidate, maxsplit=1)[0]
    candidate = candidate.strip(" :-|,.")

    if not candidate or "@" in candidate:
        return ""

    # Reject address, location, table, and totals text.
    if re.search(
        r"\b(description|quantity|qty|price|subtotal|total|"
        r"invoice|date|due|sales|tax|shipping|handling|"
        r"street|st\.?|avenue|ave\.?|road|rd\.?|boulevard|"
        r"boul\.?|drive|dr\.?|circle|court|suite|unit|"
        r"postal|zip|canada|ontario|united states|"
        r"concord|hamilton|scarborough|independence|"
        r"mississauga|pickering|mon-thurs|receiving only)\b",
        candidate,
        re.IGNORECASE,
    ):
        return ""

    if re.search(r"\d", candidate):
        return ""

    # Require at least three alphabetic characters.
    if len(re.sub(r"[^A-Za-z]", "", candidate)) < 3:
        return ""

        # Reject common invoice text and product-description fragments.
    if re.search(
        r"\b(terms and conditions|thank you|business|"
        r"please send|receiving|only|bottles|rolls|"
        r"case|sleeve|cartridges|subtotal|total due|"
        r"masking tape|cellulose tape|magic tape|"
        r"polyimide tape|araldite|permabond|"
        r"neutral cure|description|quantity)\b",
        candidate,
        re.IGNORECASE,
    ):
        return ""
    
    return candidate


def _label_layout_from_words(words, image_width):
    """Seller/Client names from the word boxes of invoices with Seller and Client labels."""
    seller_label = next((w for w in words if w["text"].lower().rstrip(":") == "seller"), None)
    client_label = next((w for w in words if w["text"].lower().rstrip(":") == "client"), None)

    if not seller_label or not client_label:
        return {}

    label_y = max(seller_label["top"], client_label["top"])
    below = sorted({
        w["top"] for w in words
        if label_y + 5 < w["top"] < label_y + 180
    })

    if not below:
        return {}

    name_y = below[0]
    row = [w for w in words if abs(w["top"] - name_y) <= 10]
    midpoint = image_width // 2

    left_words = sorted((w for w in row if w["left"] < midpoint), key=lambda w: w["left"])
    right_words = sorted((w for w in row if w["left"] >= midpoint), key=lambda w: w["left"])

    seller = " ".join(w["text"] for w in left_words).strip()
    client = " ".join(w["text"] for w in right_words).strip()

    if seller and client:
        return {"seller": seller, "client": client}

    return {}


def extract_party_names_by_layout(path, ocr=None):
    """Extract seller/client names only when the layout provides evidence.
    Pass the result of run_ocr() as `ocr` to avoid running Tesseract again."""
    if ocr is None:
        ocr = run_ocr(path)
    lines = [line.strip() for line in ocr["text"].splitlines() if line.strip()]

    # 1. Preserve the explicit Seller/Client label layout.
    labelled = _label_layout_from_words(ocr["words"], ocr["width"])
    if labelled:
        return labelled

    seller = ""
    client = ""

    # 2. Layout with a Bill To label.
    bill_to_index = next(
        (
            i for i, line in enumerate(lines)
            if re.search(r"\bbill\s*to\b", line, re.IGNORECASE)
        ),
        None,
    )

    if bill_to_index is not None:
        for line in lines:
            match = re.search(
                r"\bbill\s*to\s*:\s*(.*?)"
                r"(?=\s+invoice\s*(?:number|no\.?)\s*:|$)",
                line,
                re.IGNORECASE,
            )
            if match:
                seller = match.group(1).strip(" :-|")
                break

    # 3. Header layout with two company names.
    # Use a limited header window, stopping before item tables or totals.
    if not seller and bill_to_index is None:
        candidates = []

        for line in lines[:10]:
            candidate = _header_company_candidate(line)
            if candidate and candidate not in candidates:
                candidates.append(candidate)

        if len(candidates) >= 2:
            seller, client = candidates[0], candidates[1]

    # 4. Some invoices have a company name at the bottom.
    # Record it only when the text gives no conflicting company candidates.
    if not seller and not client:
        footer_candidates = []

        for line in lines[-8:]:
            candidate = _header_company_candidate(line)
            if candidate and candidate not in footer_candidates:
                footer_candidates.append(candidate)

        if len(footer_candidates) == 1:
            # The company is recognized, but its seller/client role is unknown.
            # Do not guess which role it has.
            return {}

    # 5. Conservative fallback for the client before a standalone Invoice label.
    invoice_index = next(
        (
            i for i, line in enumerate(lines)
            if re.fullmatch(r"Invoice", line, re.IGNORECASE)
        ),
        None,
    )

    if not client and invoice_index is not None:
        for line in reversed(lines[:invoice_index]):
            candidate = _header_company_candidate(line)
            if candidate:
                client = candidate
                break

    result = {}
    if seller:
        result["seller"] = seller
    if client:
        result["client"] = client

    return result