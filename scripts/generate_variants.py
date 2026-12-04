"""Step 6a: create the synthetic image variants (slow, resumable).

Duplicate variants   (D)  scan-like copies of a real invoice
Modified variants    (M)  amount / tax / date repainted on the real invoice
Recurring-vendor     (UH) same seller, new invoice number / date / amounts  (hard "unique")

Every edited image is read back with the OCR; if the change is not really visible it is dropped,
so a label is never wrong because the repainting failed.

Run from the project root:
    python scripts/generate_variants.py --dup 2000 --mod 2000 --hard 500 --workers 6
Quick smoke test:
    python scripts/generate_variants.py --limit-bases 24 --dup 12 --mod 12 --hard 6 --workers 2 --out-dir data/synthetic_test
It can be stopped (Ctrl+C) and started again: finished tasks are skipped.
"""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import BASE_DIR, SYNTHETIC_DIR  # noqa: E402

SHARES = {"train": 0.8, "test": 0.2}


def _init_worker(tesseract_path=None):
    # Tesseract uses several threads by itself; with many worker processes that makes everything slower.
    os.environ["OMP_THREAD_LIMIT"] = "1"
    # A worker is a fresh process (on Windows it does not inherit what the main process found), so it is
    # told the exact Tesseract program to use instead of searching for it again.
    if tesseract_path:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = tesseract_path


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cached_ocr(path, cache_dir):
    """OCR result of an image, stored as JSON so that it is never computed twice."""
    from app.modules.ocr import run_ocr
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _sha256(path)[:16]
    cache_file = cache_dir / f"{key}.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):               # half-written by another worker: just compute it again
            pass
    result = run_ocr(path)
    try:                                            # write to a temp file first, then rename (safe with many workers, also on Windows)
        fd, tmp_name = tempfile.mkstemp(dir=cache_dir, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(result, fh)
        os.replace(tmp_name, cache_file)
    except OSError:
        pass
    return result


def tesseract_in_use():
    """Full path of the Tesseract program this project uses (None if it can only be found by name)."""
    import pytesseract
    import app.modules.ocr  # noqa: F401  (applies the TESSERACT_CMD setting)
    cmd = pytesseract.pytesseract.tesseract_cmd
    return shutil.which(cmd) or cmd


def preflight(sample_image):
    """Fail fast and clearly if the OCR cannot run (every edited variant needs it). Returns the Tesseract path."""
    from app.modules.ocr import run_ocr
    try:
        result = run_ocr(sample_image)
    except Exception as exc:
        print("\nSTOP: the OCR (Tesseract) could not run, so no edited variant can be created.")
        print(f"  {type(exc).__name__}: {exc}")
        print("  Fix: install Tesseract, or tell the project where it is, e.g. in PowerShell:")
        print('    $env:TESSERACT_CMD = "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"')
        sys.exit(1)
    path = tesseract_in_use()
    print(f"OCR check ok: {len(result['words'])} words read from {Path(sample_image).name}")
    print(f"  Tesseract used by the workers: {path}")
    return path


def run_task(task):
    """Runs in a worker process. Returns one result record."""
    from app.ml.image_variants import EditError, make_duplicate_variant, make_edited_variant, verify_edit
    from app.modules.extraction import extract_fields

    started = time.time()
    out_root = Path(task["out_dir"])
    folder = out_root / "images" / task["kind"]
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / f"{task['task_id']}_{Path(task['base_file']).stem}.jpg"
    record = {k: task[k] for k in ("task_id", "kind", "split", "base_file")}
    rng = random.Random(task["seed"])
    try:
        if task["kind"] == "D":
            meta = make_duplicate_variant(task["base_path"], dst, rng)
        else:
            cache = out_root / "ocr_cache"
            base_ocr = cached_ocr(Path(task["base_path"]), cache)
            meta = make_edited_variant(task["base_path"], dst, base_ocr, rng, task["sub"])
            new_ocr = cached_ocr(dst, cache)
            ok, why = verify_edit(meta, extract_fields(base_ocr["text"]), extract_fields(new_ocr["text"]))
            if not ok:
                dst.unlink(missing_ok=True)
                record.update(status="failed", reason="verify: " + why)
                return record
        record.update(status="ok", file=dst.relative_to(out_root).as_posix(), sha256=_sha256(dst), meta=meta)
    except EditError as exc:
        dst.unlink(missing_ok=True)
        record.update(status="failed", reason="edit: " + str(exc))
    except Exception as exc:                       # keep the whole run alive
        dst.unlink(missing_ok=True)
        import pytesseract
        cmd = pytesseract.pytesseract.tesseract_cmd
        record.update(status="failed",
                      reason=f"error: {exc!r} | worker tesseract_cmd={cmd!r} found={shutil.which(cmd)!r}")
    record["seconds"] = round(time.time() - started, 2)
    return record


def plan_tasks(bases, n_dup, n_mod, n_hard, oversample, seed, out_dir):
    from app.ml.image_variants import MODIFIED_KINDS
    rng = random.Random(seed)
    by_split = {s: [b for b in bases if b["split"] == s] for s in SHARES}
    tasks = []
    for kind, total in (("D", n_dup), ("M", n_mod), ("UH", n_hard)):
        for split, share in SHARES.items():
            pool = by_split[split][:]
            if not pool:
                continue
            rng.shuffle(pool)
            target = round(total * share)
            planned = target if kind == "D" else math.ceil(target * oversample)   # edits can fail verification
            for i in range(planned):
                base = pool[i % len(pool)]
                sub = {"D": None, "UH": "U_hard"}.get(kind) or rng.choices(
                    list(MODIFIED_KINDS), weights=list(MODIFIED_KINDS.values()))[0]
                tasks.append({
                    "task_id": f"{kind}-{split}-{i:05d}", "kind": kind, "sub": sub, "split": split,
                    "base_file": base["file_name"], "base_path": str(base["path"]),
                    "seed": rng.randint(0, 2**31 - 1), "out_dir": str(out_dir),
                })
    return tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dup", type=int, default=2000, help="duplicate variants to create (all splits)")
    ap.add_argument("--mod", type=int, default=2000, help="modified variants to create")
    ap.add_argument("--hard", type=int, default=500, help="recurring-vendor (hard unique) variants")
    ap.add_argument("--oversample", type=float, default=1.25, help="extra edited tasks to cover failed verifications")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--limit-bases", type=int, default=0, help="use only this many base invoices (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default=str(SYNTHETIC_DIR.relative_to(BASE_DIR)))
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()

    from app.ml.reference_data import load_labeled_invoices
    bases = load_labeled_invoices()
    if args.limit_bases:
        rng = random.Random(args.seed)
        rng.shuffle(bases)
        bases = sorted(bases[:args.limit_bases], key=lambda b: b["file_name"])
    out_dir = (BASE_DIR / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "variants.jsonl"
    (out_dir / "bases.json").write_text(json.dumps([b["file_name"] for b in bases]), encoding="utf-8")

    tesseract_path = preflight(bases[0]["path"]) if bases else None

    done = {}
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            done[rec["task_id"]] = rec
    tasks = plan_tasks(bases, args.dup, args.mod, args.hard, args.oversample, args.seed, out_dir)
    todo = [t for t in tasks if t["task_id"] not in done or (args.retry_failed and done[t["task_id"]]["status"] != "ok")]
    print(f"base invoices: {len(bases)} | planned tasks: {len(tasks)} | already done: {len(tasks) - len(todo)} | to do: {len(todo)}")
    if not todo:
        print("Nothing to do."); return

    started, finished, ok_count = time.time(), 0, 0
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(tesseract_path,)) as pool, open(log_path, "a", encoding="utf-8") as log:
        futures = [pool.submit(run_task, t) for t in todo]
        for fut in as_completed(futures):
            rec = fut.result()
            log.write(json.dumps(rec) + "\n"); log.flush()
            finished += 1; ok_count += rec["status"] == "ok"
            if rec["status"] != "ok" and finished - ok_count <= 3:          # show the first reasons right away
                print(f"  failed {rec['task_id']}: {rec.get('reason')}")
            if finished % 25 == 0 or finished == len(todo):
                rate = finished / (time.time() - started)
                print(f"  {finished}/{len(todo)} done ({ok_count} ok) | {rate:.2f} tasks/s | ~{(len(todo) - finished) / max(rate, 1e-9) / 60:.1f} min left")
    print(f"Finished. ok: {ok_count}, failed: {finished - ok_count}. Log: {log_path}")
    from app.ml.reference_data import failure_summary
    latest = {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line); latest[rec["task_id"]] = rec
    for reason, n, example in failure_summary(latest.values()):
        print(f"  {n:4d} x {reason}   (e.g. {example})")


if __name__ == "__main__":
    main()