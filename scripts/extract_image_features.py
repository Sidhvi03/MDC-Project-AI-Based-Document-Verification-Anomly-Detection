"""Step 7a: run the real pipeline (preprocessing -> OCR -> fields -> fingerprint) on EVERY reference image.

Slow part of feature engineering, so it is parallel and resumable (Ctrl+C is safe, run it again to continue).
OCR results already computed by scripts/generate_variants.py are re-used from the OCR cache.

    python scripts/extract_image_features.py --workers 6
Smoke test:
    python scripts/extract_image_features.py --db data/reference_test.db --features-dir data/features_test --cache-dir data/synthetic_test/ocr_cache --workers 2
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import BASE_DIR, REFERENCE_DB_PATH, SYNTHETIC_DIR  # noqa: E402


def run_one(job):
    """Worker: one image -> one record (never raises)."""
    from app.ml.features import analyse_image
    try:
        record = analyse_image(job["path"], job["cache_dir"])
    except Exception as exc:
        record = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    record["sha256"] = job["sha256"]
    record["rel_path"] = job["rel_path"]
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(REFERENCE_DB_PATH.relative_to(BASE_DIR)))
    ap.add_argument("--features-dir", default="data/features")
    ap.add_argument("--cache-dir", default=str((SYNTHETIC_DIR / "ocr_cache").relative_to(BASE_DIR)))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()

    from contextlib import closing
    from app.ml.ocr_cache import init_worker, preflight
    from app.ml.reference_db import connect

    db_path = (BASE_DIR / args.db).resolve()
    if not db_path.exists():
        print(f"{db_path} not found. Run scripts/build_reference_dataset.py first."); sys.exit(1)
    with closing(connect(db_path)) as con:
        rows = [dict(r) for r in con.execute("SELECT id, rel_path, sha256 FROM reference_invoices ORDER BY id")]
    features_dir = (BASE_DIR / args.features_dir).resolve()
    features_dir.mkdir(parents=True, exist_ok=True)
    log_path = features_dir / "image_features.jsonl"
    cache_dir = (BASE_DIR / args.cache_dir).resolve()

    done = {}
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[rec["sha256"]] = rec
    jobs, seen = [], set()
    for r in rows:
        if r["sha256"] in seen:
            continue
        seen.add(r["sha256"])
        if r["sha256"] in done and (done[r["sha256"]]["ok"] or not args.retry_failed):
            continue
        path = BASE_DIR / r["rel_path"]
        jobs.append({"path": str(path), "cache_dir": str(cache_dir), "sha256": r["sha256"], "rel_path": r["rel_path"]})
    print(f"images in dataset: {len(seen)} | already processed: {len(seen) - len(jobs)} | to do: {len(jobs)}")
    if not jobs:
        print("Nothing to do."); return

    tesseract_path = preflight(jobs[0]["path"])
    started, finished, ok_count = time.time(), 0, 0
    with ProcessPoolExecutor(args.workers, initializer=init_worker, initargs=(tesseract_path,)) as pool, open(log_path, "a", encoding="utf-8") as log:
        for fut in as_completed([pool.submit(run_one, j) for j in jobs]):
            rec = fut.result()
            log.write(json.dumps(rec) + "\n"); log.flush()
            finished += 1; ok_count += rec["ok"]
            if not rec["ok"] and finished - ok_count <= 3:
                print(f"  failed {rec['rel_path']}: {rec['error']}")
            if finished % 100 == 0 or finished == len(jobs):
                rate = finished / (time.time() - started)
                print(f"  {finished}/{len(jobs)} done ({ok_count} ok) | {rate:.2f} images/s | ~{(len(jobs) - finished) / max(rate, 1e-9) / 60:.1f} min left")
    print(f"Finished. ok: {ok_count}, failed: {finished - ok_count}. Log: {log_path}")


if __name__ == "__main__":
    main()