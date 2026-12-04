"""Step 4: Invoice fingerprint and feature vector  f = [I, V, D, A, P].

I  invoice number, normalized            (exact-ish identity)
V  seller name, normalized + a character-trigram "embedding" for fuzzy matching
D  invoice date, YYYY-MM-DD
A  total amount, numeric
P  perceptual hash of the page image (256-bit pHash)

Three levels of "sameness" exist in this project:
  file hash   (SHA-256 of the bytes)        same FILE
  fingerprint id (hash of I|V|D|A)          same invoice CONTENT, even if the image differs
  pHash (P)                                 same-LOOKING page
"""
import hashlib
import math
import re
from collections import Counter

import numpy as np
from PIL import Image, ImageOps

HASH_SIZE = 16            # 16x16 = 256-bit pHash (64-bit hashes could not separate same-template invoices)
HIGHFREQ_FACTOR = 4

COMPANY_SUFFIXES = {
    "inc", "incorporated", "llc", "ltd", "limited", "corp", "corporation",
    "co", "company", "gmbh", "plc", "llp", "lp", "sa",
}


# ------------------------------------------------------------------ I : invoice number
def normalize_invoice_no(value):
    """Upper-case letters and digits only: 'inv-0012/A' -> 'INV0012A'."""
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


# ------------------------------------------------------------------ V : seller name
def normalize_seller(value):
    """Lower-case, no punctuation, no company-form words (Inc, LLC, Ltd ...)."""
    text = str(value or "").casefold().replace("&", " and ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    words = [w for w in text.split() if w not in COMPANY_SUFFIXES]
    return " ".join(words)


def name_vector(normalized, n=3):
    """Fuzzy 'embedding': counts of character trigrams. Names that differ by an OCR
    typo still share most trigrams, so their vectors stay close."""
    padded = f"  {normalized} "
    return Counter(padded[i:i + n] for i in range(len(padded) - n + 1)) if normalized else Counter()


def name_similarity(a, b):
    """Cosine similarity (0..1) between the trigram vectors of two normalized names."""
    va, vb = name_vector(a), name_vector(b)
    if not va or not vb:
        return 0.0
    dot = sum(va[k] * vb[k] for k in va.keys() & vb.keys())
    norm = math.sqrt(sum(x * x for x in va.values())) * math.sqrt(sum(x * x for x in vb.values()))
    return dot / norm if norm else 0.0


# ------------------------------------------------------------------ P : perceptual hash
def _dct_matrix(n):
    k = np.arange(n).reshape(-1, 1)
    i = np.arange(n).reshape(1, -1)
    return np.cos(np.pi * (2 * i + 1) * k / (2 * n))


def phash(path, hash_size=HASH_SIZE, factor=HIGHFREQ_FACTOR):
    """Perceptual hash: shrink the page, take the DCT (frequency view), keep the
    low frequencies (overall layout) and record which are above the median."""
    size = hash_size * factor
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("L").resize((size, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(im, dtype=np.float64)
    c = _dct_matrix(size)
    low = (c @ pixels @ c.T)[:hash_size, :hash_size].flatten()
    bits = low > np.median(low[1:])                 # [0] is the average brightness, skip it
    value = int("".join("1" if b else "0" for b in bits), 2)
    return format(value, f"0{hash_size * hash_size // 4}x")


def phash_similarity(h1, h2):
    """1.0 = identical hashes, 0.0 = completely different. None if a hash is missing."""
    if not h1 or not h2 or len(h1) != len(h2):
        return None
    distance = bin(int(h1, 16) ^ int(h2, 16)).count("1")
    return 1.0 - distance / (len(h1) * 4)


# ------------------------------------------------------------------ the fingerprint
def build_fingerprint(fields, image_path=None):
    """Return {"I","V","D","A","P","id"}. Missing parts stay empty/None; 'id' exists
    only when I, V, D and A are all known."""
    invoice_no = normalize_invoice_no(fields.get("invoice_no"))
    seller = normalize_seller(fields.get("seller"))
    date = str(fields.get("invoice_date") or "")
    amount = fields.get("total")
    amount = round(float(amount), 2) if amount not in (None, "") else None

    p = ""
    if image_path:
        try:
            p = phash(image_path)
        except Exception:
            p = ""

    fp_id = None
    if invoice_no and seller and date and amount is not None:
        fp_id = hashlib.sha256(f"{invoice_no}|{seller}|{date}|{amount:.2f}".encode()).hexdigest()
    tax = fields.get("tax_amount")
    tax = round(float(tax), 2) if tax not in (None, "") else None          # T: tax amount (6th feature of the model)
    return {"I": invoice_no, "V": seller, "D": date, "A": amount, "T": tax, "P": p, "id": fp_id}