"""
Run the full pipeline on the Batch 1 images that have NO label (the "unseen" set).

Run from the project root, after build_features_and_split.py:
    python -m scripts.run_unseen_check            # all 76 images (~10-15 min)
    python -m scripts.run_unseen_check --limit 3  # quick test first

There is no ground truth for these images, so this is a SANITY CHECK, not an
accuracy test: we count how many fields were extracted and which statuses the
app gives. Output: results/unseen_results.csv and results/unseen_summary.json
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from app.modules.anomaly_detection import score_anomaly
from app.modules.decision_engine import decide
from app.modules.duplicate_detection import detect_duplicate
from app.modules.extraction import extract_fields
from app.modules.ocr import extract_party_names_by_layout, read_image_text
from app.modules.validation import validate_fields

ROOT = Path(__file__).resolve().parents[1]
LIST_FILE = ROOT / "data" / "processed" / "unlabeled_images.txt"
OUT_CSV = ROOT / "results" / "unseen_results.csv"
OUT_JSON = ROOT / "results" / "unseen_summary.json"
FIELDS = ["file", "invoice_no", "invoice_date", "seller", "client",
          "net_total", "tax_amount", "total", "status", "reasons"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="only first N images (0 = all)")
    args = parser.parse_args()

    names = [line.strip() for line in LIST_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        names = names[:args.limit]

    OUT_CSV.parent.mkdir(exist_ok=True)
    history, rows = [], []
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for i, rel in enumerate(names, 1):
            path = ROOT / rel
            try:
                fields = extract_fields(read_image_text(path))
                fields.update(extract_party_names_by_layout(path))
                validation = validate_fields(fields)
                duplicate = detect_duplicate(fields, history)
                anomaly = score_anomaly(fields)
                decision = decide(validation, duplicate, anomaly)
                history.append({"id": i, "invoice_no": fields.get("invoice_no"), "seller": fields.get("seller")})
                row = {k: fields.get(k) for k in FIELDS[1:9] if k != "status"}
                row.update({"file": Path(rel).name, "status": decision["status"],
                            "reasons": " | ".join(decision["reasons"])})
            except Exception as exc:                       # keep going if one image fails
                row = {"file": Path(rel).name, "status": "ERROR", "reasons": str(exc)[:200]}
            writer.writerow({k: row.get(k, "") for k in FIELDS})
            f.flush()
            rows.append(row)
            print(f"[{i}/{len(names)}] {row['file']}: {row['status']}")

    def filled(key):
        return sum(1 for r in rows if r.get(key) not in (None, ""))

    summary = {
        "images_processed": len(rows),
        "errors": sum(1 for r in rows if r["status"] == "ERROR"),
        "status_counts": dict(Counter(r["status"] for r in rows)),
        "fields_extracted": {k: filled(k) for k in
                             ["invoice_no", "invoice_date", "seller", "client", "net_total", "tax_amount", "total"]},
        "note": "No labels exist for these images; this is a sanity check, not an accuracy measurement.",
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2))
    print(f"\nSaved: {OUT_CSV}\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()