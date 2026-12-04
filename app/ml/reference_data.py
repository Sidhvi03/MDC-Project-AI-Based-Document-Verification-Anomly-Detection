"""Load the labeled reference invoices (images + annotation CSVs + train/test split)."""
import csv
import json
import random

from app.config import PROCESSED_DIR, REFERENCE_ANNOTATIONS_DIR, REFERENCE_IMAGES_DIR
from app.modules.extraction import normalize_amount, normalize_date

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _to_float(value):
    """Annotation amounts come as '232.95', '819,06' or '70 577,35' (space = thousands)."""
    parsed = normalize_amount(str(value or ""))
    return float(parsed) if parsed is not None else None


def _image_index():
    return {p.name: p for p in sorted(REFERENCE_IMAGES_DIR.rglob("*")) if p.suffix.lower() in IMAGE_SUFFIXES}


def _split_from_processed():
    """file_name -> 'train'/'test' using the split made earlier (data/processed/train.csv, test.csv)."""
    split = {}
    for name in ("train", "test"):
        path = PROCESSED_DIR / f"{name}.csv"
        if path.exists():
            with open(path, encoding="utf-8-sig", newline="") as fh:
                for row in csv.DictReader(fh):
                    split[row["file_name"]] = name
    return split


def load_labeled_invoices(seed=42, test_share=0.2):
    """Every annotated invoice that has an image. Repeated annotation rows are skipped.
    Returns a list of dicts sorted by file name."""
    images = _image_index()
    rows, seen = [], set()
    for csv_path in sorted(REFERENCE_ANNOTATIONS_DIR.glob("*.csv")):
        with open(csv_path, encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                name = (row.get("File Name") or "").strip()
                if not name or name in seen or name not in images:
                    continue
                try:
                    truth = json.loads(row["Json Data"])
                except (KeyError, ValueError):
                    continue
                seen.add(name)
                inv = truth.get("invoice", {}) or {}
                sub = truth.get("subtotal", {}) or {}
                rows.append({
                    "file_name": name,
                    "path": images[name],
                    "invoice_number": str(inv.get("invoice_number") or "").strip(),
                    "invoice_date": normalize_date(inv.get("invoice_date")) or "",
                    "seller": str(inv.get("seller_name") or "").strip(),
                    "client": str(inv.get("client_name") or "").strip(),
                    "total": _to_float(sub.get("total")),
                    "tax": _to_float(sub.get("tax")),
                })
    rows.sort(key=lambda r: r["file_name"])

    known = _split_from_processed()
    rng = random.Random(seed)
    for r in rows:                                   # fallback if the earlier split file is missing
        r["split"] = known.get(r["file_name"]) or ("test" if rng.random() < test_share else "train")
    return rows


def apply_edits(base, meta):
    """Ground truth of a variant = its source invoice with the recorded edits applied."""
    out = {k: base[k] for k in ("invoice_number", "invoice_date", "seller", "client", "total", "tax")}
    for e in (meta or {}).get("edits", []):
        if e["field"] == "total" and out["total"] is not None:
            out["total"] = round(out["total"] * e["ratio"], 2)
        elif e["field"] == "tax" and out["tax"] is not None:
            out["tax"] = round(out["tax"] * e["ratio"], 2)
        elif e["field"] == "date":
            out["invoice_date"] = e["new"]
        elif e["field"] == "invoice_no":
            out["invoice_number"] = e["new"]
    return out



def failure_summary(records, top=5):
    """[(reason, how_many, example_task_id)] for the variants that could not be made, most common first."""
    counts, example = {}, {}
    for r in records:
        if r.get("status") != "ok":
            reason = (r.get("reason") or "unknown")[:160]
            counts[reason] = counts.get(reason, 0) + 1
            example.setdefault(reason, r.get("task_id"))
    return [(k, n, example[k]) for k, n in sorted(counts.items(), key=lambda kv: -kv[1])[:top]]