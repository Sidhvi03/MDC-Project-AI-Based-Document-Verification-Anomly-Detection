"""Create synthetic variants of real invoice images (labels come from HOW they are made).

duplicate variant  : same invoice, only scan-like changes (JPEG, resize, tilt, brightness, noise, blur)
modified variant   : same invoice, but amount / tax / date was really repainted on the image
recurring-vendor   : same seller, but a NEW invoice (new number, date and amounts) -> a hard "unique"
"""
import datetime
import random
import re

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont, ImageOps

from app.modules.extraction import extract_fields, normalize_amount, normalize_date
from app.modules.ocr import run_ocr

FONT_CANDIDATES = ["arial.ttf", "Arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
DUP_TRANSFORMS = ["jpeg", "resize", "rotate", "brightness", "contrast", "noise", "blur"]
MODIFIED_KINDS = {"M_total": 0.35, "M_tax": 0.15, "M_date": 0.20, "M_careful": 0.30}


class EditError(Exception):
    """The field to edit could not be located on the image."""


# ------------------------------------------------------------------ duplicate variants
def make_duplicate_variant(src, dst, rng):
    """Scan/compression style changes only; the invoice content stays exactly the same."""
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    kinds = rng.sample(DUP_TRANSFORMS, rng.choice([1, 2, 3]))
    params, quality = {}, 90
    for kind in kinds:
        if kind == "jpeg":
            quality = rng.randint(25, 70); params["jpeg_quality"] = quality
        elif kind == "resize":
            s = rng.uniform(0.6, 0.95)
            im = im.resize((int(im.width * s), int(im.height * s)), Image.Resampling.LANCZOS)
            params["scale"] = round(s, 2)
        elif kind == "rotate":
            a = rng.uniform(0.7, 4.0) * rng.choice([-1, 1])
            im = im.rotate(a, expand=True, fillcolor=(255, 255, 255), resample=Image.Resampling.BICUBIC)
            params["angle"] = round(a, 2)
        elif kind == "brightness":
            f = rng.uniform(0.8, 1.2); im = ImageEnhance.Brightness(im).enhance(f); params["brightness"] = round(f, 2)
        elif kind == "contrast":
            f = rng.uniform(0.85, 1.15); im = ImageEnhance.Contrast(im).enhance(f); params["contrast"] = round(f, 2)
        elif kind == "noise":
            sigma = rng.uniform(3, 12)
            arr = np.asarray(im).astype(float)
            arr += np.random.RandomState(rng.randint(0, 2**31 - 1)).normal(0, sigma, arr.shape)
            im = Image.fromarray(np.clip(arr, 0, 255).astype("uint8")); params["noise_sigma"] = round(sigma, 1)
        elif kind == "blur":
            r = rng.uniform(0.3, 1.0); im = im.filter(ImageFilter.GaussianBlur(r)); params["blur_radius"] = round(r, 2)
    im.save(dst, "JPEG", quality=quality)
    return {"type": "D_" + "+".join(kinds), "transforms": kinds, "params": params, "edits": []}


# ------------------------------------------------------------------ locating text on the page
def _union(words):
    left = min(w["left"] for w in words); top = min(w["top"] for w in words)
    right = max(w["left"] + w["width"] for w in words); bottom = max(w["top"] + w["height"] for w in words)
    return left, top, right, bottom


def find_amount_groups(words, value):
    """Every place where `value` is printed as an amount. A thousands space ('6' '204,19')
    makes an amount two or three words, so up to 3 neighbouring words are joined."""
    hits, i = [], 0
    while i < len(words):
        found = False
        for span in (3, 2, 1):
            group = words[i:i + span]
            if len(group) < span:
                continue
            if span > 1 and (group[0]["line"] != group[-1]["line"]
                             or not all(any(c.isdigit() for c in w["text"]) for w in group)):
                continue
            parsed = normalize_amount("".join(w["text"] for w in group))
            if parsed is not None and abs(float(parsed) - float(value)) < 0.005:
                hits.append(list(range(i, i + span))); i += span; found = True
                break
        if not found:
            i += 1
    return hits


def find_text_boxes(words, text):
    key = re.sub(r"[^a-z0-9]", "", str(text).casefold())
    return [[i] for i, w in enumerate(words) if key and re.sub(r"[^a-z0-9]", "", w["text"].casefold()) == key]


# ------------------------------------------------------------------ painting new text
def load_font(size):
    for name in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def format_like(old_texts, new_value):
    """Write `new_value` in the same style as the old amount ('$' prefix, comma decimals, thousands space)."""
    joined = "".join(old_texts)
    prefix = re.match(r"^[^\d]*", joined).group(0)
    text = f"{new_value:,.2f}"
    if re.search(r",\d{2}$", joined):
        text = text.replace(",", " ").replace(".", ",")
    return prefix + text


def paint_text(im, box, text, align="right", pad=3):
    """White-out the old text (background colour sampled next to it) and write `text`."""
    left, top, right, bottom = box
    arr = np.asarray(im)
    height, width = arr.shape[:2]
    strips = []
    for y0, y1 in ((max(top - 5, 0), max(top - 1, 0)), (min(bottom + 1, height), min(bottom + 5, height))):
        if y1 > y0:
            strips.append(arr[y0:y1, max(left, 0):min(right, width)].reshape(-1, 3))
    bg = tuple(int(v) for v in np.median(np.concatenate(strips), axis=0)) if strips else (255, 255, 255)
    region = arr[max(top, 0):bottom, max(left, 0):right].reshape(-1, 3)
    ink = tuple(int(v) for v in region[region.sum(axis=1).argmin()]) if len(region) else (0, 0, 0)

    box_h, box_w = max(bottom - top, 6), max(right - left, 6)
    size = max(8, int(box_h / 0.72))
    font = load_font(size)
    b = font.getbbox(text)
    size = max(8, int(size * box_h / max(b[3] - b[1], 1)))
    font = load_font(size)
    text_w = font.getlength(text)
    if text_w > box_w * 1.15:
        font = load_font(max(8, int(size * box_w * 1.15 / text_w)))
        text_w = font.getlength(text)
    b = font.getbbox(text)
    x = right - text_w if align == "right" else left
    draw = ImageDraw.Draw(im)
    draw.rectangle([min(left, x) - pad, top - pad, max(right, x + text_w) + pad, bottom + pad], fill=bg)
    draw.text((x, top - b[1]), text, fill=ink, font=font)


# ------------------------------------------------------------------ choosing the new values
def new_amount(old, rng):
    """Subtle (one digit), small (1-10 %) or large (10-100 %) change. Always different, always > 0."""
    mode = rng.choices(["digit", "small", "large"], weights=[0.4, 0.3, 0.3])[0]
    for _ in range(20):
        if mode == "digit":
            chars = list(f"{old:.2f}")
            idx = rng.choice([i for i, c in enumerate(chars) if c.isdigit()])
            chars[idx] = rng.choice([d for d in "0123456789" if d != chars[idx]])
            value = float("".join(chars))
        elif mode == "small":
            value = old * rng.uniform(1.01, 1.10) if rng.random() < 0.7 else old * rng.uniform(0.90, 0.99)
        else:
            value = old * rng.uniform(1.10, 2.0) if rng.random() < 0.7 else old * rng.uniform(0.5, 0.90)
        value = round(value, 2)
        if value > 0 and abs(value - old) >= 0.01:
            return value
    return round(old + 1.0, 2)


def shifted_date(iso_date, rng, low, high):
    d = datetime.date.fromisoformat(iso_date)
    days = rng.randint(low, high) * rng.choice([-1, 1])
    return d + datetime.timedelta(days=days)


def _edit_amounts(im, words, pairs):
    for old, new in pairs:
        groups = find_amount_groups(words, old)
        if not groups:
            raise EditError(f"amount {old} not found on the page")
        for g in groups:
            sel = [words[i] for i in g]
            paint_text(im, _union(sel), format_like([w["text"] for w in sel], new), align="right")


def _edit_date(im, words, raw_date, new_date):
    groups = find_text_boxes(words, raw_date)
    if not groups or not re.fullmatch(r"\d{2}/\d{2}/\d{4}", raw_date):
        raise EditError("invoice date not found in MM/DD/YYYY form")
    for g in groups:
        paint_text(im, _union([words[i] for i in g]), new_date.strftime("%m/%d/%Y"), align="left")


def _edit_number(im, words, old, new):
    groups = find_text_boxes(words, old)
    if not groups:
        raise EditError("invoice number not found")
    for g in groups:
        paint_text(im, _union([words[i] for i in g]), new, align="left")


# ------------------------------------------------------------------ modified / recurring-vendor
def make_edited_variant(src, dst, base_ocr, rng, kind):
    """kind: M_total | M_tax | M_date | M_careful | U_hard. Returns the metadata of what was changed."""
    fields = extract_fields(base_ocr["text"])
    words = base_ocr["words"]
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    edits = []

    def amount_edit(field, key, ratio=None):
        old = fields.get(key)
        if old is None:
            raise EditError(f"{field} not extracted from the base image")
        new = round(old * ratio, 2) if ratio else new_amount(old, rng)
        edits.append({"field": field, "old": old, "new": new, "ratio": new / old})
        return old, new

    if kind == "M_total":
        _edit_amounts(im, words, [amount_edit("total", "gross_total")])
    elif kind == "M_tax":
        _edit_amounts(im, words, [amount_edit("tax", "tax_amount")])
    elif kind == "M_date":
        raw = fields.get("invoice_date_raw") or ""
        iso = normalize_date(raw)
        if not iso:
            raise EditError("invoice date not extracted")
        new = shifted_date(iso, rng, 1, 90)
        edits.append({"field": "date", "old": iso, "new": new.isoformat()})
        _edit_date(im, words, raw, new)
    elif kind in ("M_careful", "U_hard"):
        ratio = rng.uniform(1.02, 1.5) if kind == "M_careful" else rng.choice([rng.uniform(0.4, 0.9), rng.uniform(1.15, 2.5)])
        pairs = [amount_edit("total", "gross_total", ratio), amount_edit("tax", "tax_amount", ratio)]
        if fields.get("net_total") is not None:
            pairs.append(amount_edit("net", "net_total", ratio))
        _edit_amounts(im, words, pairs)
        if kind == "U_hard":
            old_no, raw = fields.get("invoice_no") or "", fields.get("invoice_date_raw") or ""
            iso = normalize_date(raw)
            if not old_no or not iso:
                raise EditError("invoice number/date not extracted")
            new_no = "".join(rng.choice("0123456789") for _ in old_no)
            if new_no == old_no:
                new_no = str((int(old_no) + 7) % 10 ** len(old_no)).zfill(len(old_no))
            new_date = shifted_date(iso, rng, 20, 400)
            edits.append({"field": "invoice_no", "old": old_no, "new": new_no})
            edits.append({"field": "date", "old": iso, "new": new_date.isoformat()})
            _edit_number(im, words, old_no, new_no)
            _edit_date(im, words, raw, new_date)
    else:
        raise ValueError(kind)

    im.save(dst, "JPEG", quality=92)
    return {"type": kind, "edits": edits}


def verify_edit(meta, base_fields, new_fields):
    """Read the edited image back with the OCR: the label is only valid if the change is really visible
    and nothing else changed. Returns (ok, reason)."""
    for e in meta["edits"]:
        f = e["field"]
        if f in ("total", "tax"):
            got = new_fields.get("gross_total" if f == "total" else "tax_amount")
            if got is None or abs(got - e["new"]) >= 0.005:
                return False, f"{f} reads {got}, expected {e['new']}"
        elif f == "date":
            if normalize_date(new_fields.get("invoice_date_raw")) != e["new"]:
                return False, f"date reads {new_fields.get('invoice_date_raw')}, expected {e['new']}"
        elif f == "invoice_no":
            if (new_fields.get("invoice_no") or "") != e["new"]:
                return False, f"invoice number reads {new_fields.get('invoice_no')}, expected {e['new']}"
    if meta["type"].startswith("M_") and (new_fields.get("invoice_no") or "") != (base_fields.get("invoice_no") or ""):
        return False, "invoice number changed by mistake"
    return True, ""