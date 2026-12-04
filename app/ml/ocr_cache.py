"""OCR plumbing shared by the dataset scripts: cached OCR, Tesseract path for worker processes."""
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cached_ocr(path, cache_dir):
    """OCR result of an image, stored as JSON (key = hash of the image bytes) so it is never computed twice.
    Same cache format as scripts/generate_variants.py, so the OCR done there is re-used here."""
    from app.modules.ocr import run_ocr
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{sha256_file(path)[:16]}.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    result = run_ocr(path)
    try:
        fd, tmp_name = tempfile.mkstemp(dir=cache_dir, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(result, fh)
        os.replace(tmp_name, cache_file)
    except OSError:
        pass
    return result


def tesseract_in_use():
    import pytesseract
    import app.modules.ocr  # noqa: F401  (applies the TESSERACT_CMD setting)
    cmd = pytesseract.pytesseract.tesseract_cmd
    return shutil.which(cmd) or cmd


def preflight(sample_image):
    """Stop with a clear message if the OCR cannot run. Returns the Tesseract path for the workers."""
    from app.modules.ocr import run_ocr
    try:
        result = run_ocr(sample_image)
    except Exception as exc:
        print("\nSTOP: the OCR (Tesseract) could not run.")
        print(f"  {type(exc).__name__}: {exc}")
        print('  Fix, e.g. in PowerShell:  $env:TESSERACT_CMD = "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"')
        sys.exit(1)
    path = tesseract_in_use()
    print(f"OCR check ok: {len(result['words'])} words read from {Path(sample_image).name}")
    print(f"  Tesseract used by the workers: {path}")
    return path


def init_worker(tesseract_path=None):
    os.environ["OMP_THREAD_LIMIT"] = "1"        # one thread per Tesseract; the parallelism comes from the workers
    if tesseract_path:
        import pytesseract
        pytesseract.pytesseract.tesseract_cmd = tesseract_path