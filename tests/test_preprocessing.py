import unittest
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from app.config import UPLOAD_DIR
from app.modules.preprocessing import assess_quality, estimate_skew, preprocess_image


def _page(angle=0.0):
    """White page with a table-like set of horizontal lines and some text."""
    im = Image.new("L", (900, 1200), 255)
    d = ImageDraw.Draw(im)
    for i in range(12):
        y = 150 + i * 70
        d.line([(80, y), (820, y)], fill=0, width=2)
        d.text((100, y + 20), f"Item {i} description  {i * 13}.00", fill=0)
    if angle:
        im = im.rotate(angle, expand=True, fillcolor=255, resample=Image.BICUBIC)
    return im


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.made = []

    def tearDown(self):
        for p in self.made:
            p.unlink(missing_ok=True)

    def _save(self, im, name):
        p = UPLOAD_DIR / name
        im.save(p); self.made.append(p)
        return p

    def test_skew_angle_is_estimated(self):
        # PIL rotates counter-clockwise for positive angles; Hough reports the opposite sign.
        angle, n = estimate_skew(np.array(_page(5)))
        self.assertAlmostEqual(abs(angle), 5, delta=0.6)
        self.assertGreaterEqual(n, 5)

    def test_straight_page_has_no_skew(self):
        angle, _ = estimate_skew(np.array(_page(0)))
        self.assertAlmostEqual(angle, 0, delta=0.3)

    def test_clean_page_passes_through_untouched(self):
        p = self._save(_page(0), "_t_clean.png")
        out, rep = preprocess_image(p)
        self.assertEqual(out, p); self.assertEqual(rep["applied"], [])

    def test_skewed_page_is_deskewed(self):
        p = self._save(_page(6), "_t_skew.png")
        out, rep = preprocess_image(p)
        self.assertIn("deskew", rep["applied"]); self.assertNotEqual(out, p)
        self.made.append(out)
        after, _ = estimate_skew(np.array(Image.open(out).convert("L")))
        self.assertAlmostEqual(after, 0, delta=0.6)

    def test_blurry_page_is_flagged(self):
        # Blur cannot be repaired reliably, so it is only reported (never "fixed").
        p = self._save(_page(0).filter(ImageFilter.GaussianBlur(8)), "_t_blur.png")
        out, rep = preprocess_image(p)
        self.assertIn("blurry", rep["problems"])
        self.assertNotIn("sharpen", rep["applied"])
        if out != p: self.made.append(out)

    def test_noisy_page_is_denoised(self):
        arr = np.array(_page(0)).astype(float)
        arr += np.random.RandomState(1).normal(0, 30, arr.shape)
        p = self._save(Image.fromarray(np.clip(arr, 0, 255).astype("uint8")), "_t_noise.png")
        out, rep = preprocess_image(p)
        self.assertIn("denoise", rep["applied"])
        if out != p: self.made.append(out)

    def test_unreadable_file_falls_back(self):
        p = UPLOAD_DIR / "_t_bad.png"; p.write_bytes(b"not an image"); self.made.append(p)
        with self.assertLogs("app.modules.preprocessing", level="ERROR"):
            out, rep = preprocess_image(p)
        self.assertEqual(out, p); self.assertIn("error", rep)


if __name__ == "__main__":
    unittest.main()