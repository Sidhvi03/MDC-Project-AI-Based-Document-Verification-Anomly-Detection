import unittest
from PIL import Image, ImageDraw, ImageFilter
from app.config import UPLOAD_DIR
from app.modules.fingerprint import (
    normalize_invoice_no, normalize_seller, name_similarity,
    phash, phash_similarity, build_fingerprint,
)


def _page(text="Invoice", shift=0):
    im = Image.new("L", (800, 1000), 255)
    d = ImageDraw.Draw(im)
    for i in range(14):
        d.rectangle([60 + shift, 120 + i * 55, 740, 135 + i * 55], fill=60 + (i % 3) * 40)
    d.text((60, 40), text, fill=0)
    return im


class NormalizationTests(unittest.TestCase):
    def test_invoice_no(self):
        self.assertEqual(normalize_invoice_no(" inv-0012/a "), "INV0012A")
        self.assertEqual(normalize_invoice_no(None), "")

    def test_seller_drops_punctuation_and_company_form(self):
        self.assertEqual(normalize_seller("Reyes, Holloway & Lee LLC"), "reyes holloway and lee")

    def test_similar_names_score_high_different_names_low(self):
        a = normalize_seller("Reyes, Holloway and Lee Castillo LLC")
        self.assertGreater(name_similarity(a, normalize_seller("Reyes, Holloway and Lee Castilo Ltd")), 0.9)
        self.assertLess(name_similarity(a, normalize_seller("Smith Johnson and Parker")), 0.3)

    def test_empty_names_have_zero_similarity(self):
        self.assertEqual(name_similarity("", "abc"), 0.0)


class PHashTests(unittest.TestCase):
    def setUp(self):
        self.files = []

    def tearDown(self):
        for f in self.files:
            f.unlink(missing_ok=True)

    def _save(self, im, name):
        p = UPLOAD_DIR / name
        im.save(p); self.files.append(p)
        return p

    def test_hash_is_256_bit_hex(self):
        h = phash(self._save(_page(), "_fp1.png"))
        self.assertEqual(len(h), 64); int(h, 16)

    def test_same_page_same_hash(self):
        a = phash(self._save(_page(), "_fp2.png")); b = phash(self._save(_page(), "_fp3.png"))
        self.assertEqual(phash_similarity(a, b), 1.0)

    def test_blurred_copy_stays_close(self):
        a = phash(self._save(_page(), "_fp4.png"))
        b = phash(self._save(_page().filter(ImageFilter.GaussianBlur(1)), "_fp5.png"))
        self.assertGreater(phash_similarity(a, b), 0.95)

    def test_missing_hash_gives_none(self):
        self.assertIsNone(phash_similarity("", "ab"))


class BuildFingerprintTests(unittest.TestCase):
    FIELDS = {"invoice_no": "12-34", "seller": "Acme Inc.", "invoice_date": "2021-03-12", "total": 99.5}

    def test_complete_fingerprint_has_id(self):
        fp = build_fingerprint(self.FIELDS)
        self.assertEqual((fp["I"], fp["V"], fp["D"], fp["A"]), ("1234", "acme", "2021-03-12", 99.5))
        self.assertEqual(len(fp["id"]), 64)

    def test_same_content_same_id_even_with_formatting_differences(self):
        other = dict(self.FIELDS, invoice_no="1234", seller="ACME, Inc")
        self.assertEqual(build_fingerprint(self.FIELDS)["id"], build_fingerprint(other)["id"])

    def test_changed_amount_changes_id(self):
        other = dict(self.FIELDS, total=199.5)
        self.assertNotEqual(build_fingerprint(self.FIELDS)["id"], build_fingerprint(other)["id"])

    def test_incomplete_fingerprint_has_no_id(self):
        self.assertIsNone(build_fingerprint(dict(self.FIELDS, invoice_date=""))["id"])

    def test_unreadable_image_does_not_crash(self):
        self.assertEqual(build_fingerprint(self.FIELDS, "does_not_exist.png")["P"], "")


if __name__ == "__main__":
    unittest.main()