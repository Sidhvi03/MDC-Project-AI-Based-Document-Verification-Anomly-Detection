"""
Step 1 of model training: build a feature table from the Batch 1
annotations, split it 80/20, and list the images that have no label.

Run from the project root:
    python scripts/build_features_and_split.py

Outputs go to data/processed/ :
    features_all.csv      all 1413 labeled invoices (one row each)
    train.csv             80% -> used to fit the model
    test.csv              20% -> kept aside, never used for fitting
    unlabeled_images.txt  images that have no annotation row (the "unseen" set)
    split_summary.json    counts, so you can quote exact figures
"""
import csv
import json
import random
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "data" / "reference" / "images"
ANNOTATION_DIR = ROOT / "data" / "reference" / "annotations"
OUT_DIR = ROOT / "data" / "processed"
SEED = 42            # same seed -> same split every time
TEST_FRACTION = 0.20


def to_number(value):
    """Parse amounts in every format seen in Batch 1.

    '46.55'  '1,234.50'  '70 577,35'  '3 838.87'  '5 283,18'  ''
    -> float, or None (also None for '10%' style tax-rate labels).
    """
    text = str(value or "").strip().replace("\u00a0", " ")
    if not text or "%" in text:
        return None
    text = text.replace(" ", "")
    if "," in text and "." in text:
        # the later symbol is the decimal point: 1,234.50 or 1.234,50
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        head, _, tail = text.rpartition(",")
        # '5283,18' -> decimal comma; '1,234' -> thousands comma
        text = head.replace(",", "") + "." + tail if len(tail) <= 2 else text.replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def parse_date(value):
    for fmt in ("%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(value).strip(), fmt)
        except ValueError:
            continue
    return None


def load_annotations():
    """Keep the first row of every filename (one duplicate row exists)."""
    rows, seen, dup = [], set(), 0
    for csv_path in sorted(ANNOTATION_DIR.glob("*.csv")):
        with csv_path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                name = Path(str(row.get("File Name", "")).strip()).name
                if not name:
                    continue
                if name in seen:
                    dup += 1
                    continue
                seen.add(name)
                rows.append((name, row))
    return rows, dup


def build_features(name, row):
    data = json.loads(row["Json Data"])
    inv = data.get("invoice", {})
    sub = data.get("subtotal", {})
    items = data.get("items", []) or []

    total = to_number(sub.get("total"))
    tax = to_number(sub.get("tax"))          # a few labels are '10%' -> None
    prices = [to_number(i.get("total_price")) for i in items]
    prices = [p for p in prices if p is not None]
    qtys = [to_number(i.get("quantity")) for i in items]
    qtys = [q for q in qtys if q is not None]

    items_sum = round(sum(prices), 2) if prices else None
    date = parse_date(inv.get("invoice_date"))

    gap = None
    if total is not None and items_sum is not None:
        # In Batch 1 the total already includes tax, so for a consistent
        # invoice total ~= sum of item prices and this gap is ~0.
        gap = round(total - items_sum, 2)

    return {
        "file_name": name,
        "invoice_number": inv.get("invoice_number", ""),
        "seller": inv.get("seller_name", ""),
        "total": total,
        "tax": tax,
        "item_count": len(items),
        "items_sum": items_sum,
        "total_qty": round(sum(qtys), 2) if qtys else None,
        "tax_to_total_ratio": (round(tax / total, 4)
                               if tax is not None and total else None),
        "total_minus_items": gap,
        "month": date.month if date else None,
        "weekday": date.weekday() if date else None,
    }


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    annotated, dup_rows = load_annotations()
    features = [build_features(n, r) for n, r in annotated]
    fields = list(features[0].keys())

    # random 80/20 split (no labels exist, so it cannot be stratified)
    rng = random.Random(SEED)
    shuffled = features[:]
    rng.shuffle(shuffled)
    n_test = round(len(shuffled) * TEST_FRACTION)
    test, train = shuffled[:n_test], shuffled[n_test:]

    # images with no annotation row = the unseen set
    labeled_names = {n for n, _ in annotated}
    all_images = sorted(p for p in IMAGE_DIR.rglob("*")
                        if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    unlabeled = [p for p in all_images if p.name not in labeled_names]

    write_csv(OUT_DIR / "features_all.csv", features, fields)
    write_csv(OUT_DIR / "train.csv", train, fields)
    write_csv(OUT_DIR / "test.csv", test, fields)
    (OUT_DIR / "unlabeled_images.txt").write_text(
        "\n".join(str(p.relative_to(ROOT)) for p in unlabeled) + "\n",
        encoding="utf-8")

    def missing(col):
        return sum(1 for r in features if r[col] is None)

    summary = {
        "images_found": len(all_images),
        "annotation_rows_unique": len(annotated),
        "annotation_duplicate_rows_skipped": dup_rows,
        "labeled_invoices": len(features),
        "train_rows": len(train),
        "test_rows": len(test),
        "unlabeled_images_unseen_set": len(unlabeled),
        "random_seed": SEED,
        "missing_values_per_feature": {c: missing(c) for c in fields
                                       if c not in ("file_name", "invoice_number", "seller")},
    }
    (OUT_DIR / "split_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nFiles written to: {OUT_DIR}")


if __name__ == "__main__":
    main()