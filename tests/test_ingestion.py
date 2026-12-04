import io
import unittest
from PIL import Image
from app.modules.ingestion import validate_upload, to_working_image

try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None


def _img_bytes(fmt, size=(400, 500)):
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, fmt)
    return buf.getvalue()


class IngestionTests(unittest.TestCase):
    def test_valid_png(self):
        r = validate_upload("a.png", _img_bytes("PNG"))
        self.assertTrue(r["ok"]); self.assertEqual(r["kind"], "image")

    def test_valid_tiff(self):
        self.assertTrue(validate_upload("a.tif", _img_bytes("TIFF"))["ok"])

    def test_empty_file(self):
        self.assertFalse(validate_upload("a.png", b"")["ok"])

    def test_wrong_extension(self):
        self.assertFalse(validate_upload("a.exe", b"abc")["ok"])

    def test_fake_image(self):
        self.assertFalse(validate_upload("a.jpg", b"this is plain text")["ok"])

    def test_fake_pdf(self):
        r = validate_upload("a.pdf", b"not a pdf")
        self.assertFalse(r["ok"]); self.assertIn("not a real PDF", r["error"])

    def test_tiny_image_rejected(self):
        self.assertFalse(validate_upload("a.png", _img_bytes("PNG", (50, 50)))["ok"])

    def test_tiff_converted_to_png(self):
        from app.config import UPLOAD_DIR
        p = UPLOAD_DIR / "_test_conv.tif"
        p.write_bytes(_img_bytes("TIFF"))
        try:
            out = to_working_image(p, "image")
            self.assertEqual(out.suffix, ".png"); self.assertTrue(out.exists())
            out.unlink()
        finally:
            p.unlink()


@unittest.skipIf(fitz is None, "PyMuPDF not installed")
class PdfTests(unittest.TestCase):
    def _pdf(self, pages=1):
        doc = fitz.open()
        for i in range(pages):
            doc.new_page().insert_text((72, 72), f"Invoice no: 1234567{i}")
        data = doc.tobytes(); doc.close()
        return data

    def test_valid_pdf(self):
        r = validate_upload("a.pdf", self._pdf(2))
        self.assertTrue(r["ok"]); self.assertEqual(r["pages"], 2)

    def test_pdf_to_png(self):
        from app.config import UPLOAD_DIR
        p = UPLOAD_DIR / "_test.pdf"
        p.write_bytes(self._pdf())
        try:
            out = to_working_image(p, "pdf")
            self.assertTrue(out.exists()); self.assertEqual(out.suffix, ".png")
            out.unlink()
        finally:
            p.unlink()


if __name__ == "__main__":
    unittest.main()