"""Step 1 of the pipeline: Document Ingestion.

validate_upload()  -> is this file really an image/PDF we can process?
to_working_image() -> convert PDF/TIFF/BMP into one PNG the rest of the pipeline can read.
The ORIGINAL uploaded file is never modified.
"""
import io
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from app.config import (
    ALLOWED_EXTENSIONS, CONVERTED_DIR, MAX_PDF_PAGES,
    MIN_IMAGE_SIDE, PDF_RENDER_DPI,
)

try:                      # PyMuPDF: new name first, old name as fallback
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None

IMAGE_FORMATS = {"JPEG", "PNG", "TIFF", "BMP"}


def _fail(msg):
    return {"ok": False, "error": msg, "kind": None, "pages": 0}


def validate_upload(filename, content):
    """Check extension AND real content (not just the file name)."""
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return _fail("Unsupported file type. Upload PDF, JPG, PNG, TIFF or BMP.")
    if not content:
        return _fail("The uploaded file is empty.")

    if ext == ".pdf":
        if not content.startswith(b"%PDF-"):
            return _fail("This file is named .pdf but is not a real PDF.")
        if fitz is None:
            return _fail("PDF support is not installed (pip install pymupdf).")
        try:
            with fitz.open(stream=content, filetype="pdf") as doc:
                if doc.needs_pass:
                    return _fail("Password-protected PDFs are not supported.")
                if doc.page_count < 1:
                    return _fail("The PDF has no pages.")
                if doc.page_count > MAX_PDF_PAGES:
                    return _fail(f"The PDF has {doc.page_count} pages; the limit is {MAX_PDF_PAGES}.")
                return {"ok": True, "error": "", "kind": "pdf", "pages": doc.page_count}
        except Exception:
            return _fail("The PDF is corrupted or unreadable.")

    try:
        with Image.open(io.BytesIO(content)) as im:
            fmt, size = im.format, im.size
            im.verify()                      # detects truncated / corrupt data
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError):
        return _fail("The file is not a valid image or is corrupted.")
    if fmt not in IMAGE_FORMATS:
        return _fail("Unsupported image format.")
    if min(size) < MIN_IMAGE_SIDE:
        return _fail(f"Image is too small ({size[0]}x{size[1]}px); OCR needs at least {MIN_IMAGE_SIDE}px per side.")
    return {"ok": True, "error": "", "kind": "image", "pages": 1}


def to_working_image(path, kind):
    """Return the path of an image the OCR can read.
    JPG/PNG are used as they are; PDF/TIFF/BMP become '<name>.png' in CONVERTED_DIR."""
    path = Path(path)
    if kind == "image" and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        return path
    out = CONVERTED_DIR / f"{path.stem}.png"
    if kind == "pdf":
        with fitz.open(path) as doc:
            zoom = PDF_RENDER_DPI / 72
            pix = doc[0].get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            pix.save(str(out))
    else:                                    # TIFF / BMP
        with Image.open(path) as im:
            im.seek(0)                       # first frame of multi-page TIFF
            im.convert("RGB").save(out, "PNG")
    return out