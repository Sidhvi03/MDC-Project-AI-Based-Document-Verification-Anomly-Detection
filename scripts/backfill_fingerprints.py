"""Compute the Step 4 fingerprint for invoices that were saved before Step 4 existed.

Run from the project root:   python scripts/backfill_fingerprints.py
It is safe to run many times: only records without a fingerprint are touched.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import UPLOAD_DIR
from app.database.database import connect, init_db, update_fingerprint
from app.modules.fingerprint import build_fingerprint
from app.modules.ingestion import to_working_image
from app.modules.preprocessing import preprocess_image


def main():
    init_db()
    with connect() as con:
        rows = [dict(r) for r in con.execute("SELECT * FROM invoices WHERE fingerprint IS NULL")]
    done = skipped = 0
    for r in rows:
        path = UPLOAD_DIR / r["file_name"]
        if not path.exists():
            print(f"skip #{r['id']}: file {r['file_name']} not found in data/uploads")
            skipped += 1
            continue
        try:
            kind = "pdf" if path.suffix.lower() == ".pdf" else "image"
            prep, _ = preprocess_image(to_working_image(path, kind))
        except Exception as exc:
            print(f"skip #{r['id']}: could not read image ({exc})")
            skipped += 1
            continue
        fields = {k: r[k] for k in ("invoice_no", "seller", "invoice_date", "total")}
        update_fingerprint(r["id"], build_fingerprint(fields, prep))
        done += 1
    print(f"Fingerprints added: {done}   skipped: {skipped}   (records without fingerprint found: {len(rows)})")


if __name__ == "__main__":
    main()