import tempfile
import unittest
from pathlib import Path

from PIL import Image

from app.config import BASE_DIR, PREPROCESSED_DIR
from app.ml.features import (
    FEATURES, amount_similarity, analyse_image, date_similarity, jaro_winkler, pair_features,
)

FP = {"I": "1001", "V": "abc traders", "D": "2026-03-15", "A": 50000.0, "T": 5000.0, "P": "f" * 64}


class SimilarityTests(unittest.TestCase):
    def test_jaro_winkler_matches_the_textbook_values(self):
        self.assertAlmostEqual(jaro_winkler("MARTHA", "MARHTA"), 0.9611, places=4)
        self.assertAlmostEqual(jaro_winkler("DIXON", "DICKSONX"), 0.8133, places=4)
        self.assertAlmostEqual(jaro_winkler("DWAYNE", "DUANE"), 0.84, places=4)
        self.assertEqual(jaro_winkler("abc", "abc"), 1.0)
        self.assertEqual(jaro_winkler("", "abc"), 0.0)
        self.assertEqual(jaro_winkler("abc", "xyz"), 0.0)

    def test_date_similarity(self):
        self.assertEqual(date_similarity("2020-01-01", "2020-01-01"), 1.0)
        self.assertAlmostEqual(date_similarity("2020-01-01", "2020-01-02"), 1 - 1 / 365)
        self.assertEqual(date_similarity("2020-01-01", "2021-06-01"), 0.0)
        self.assertIsNone(date_similarity("", "2020-01-01"))

    def test_amount_similarity_matches_the_plan(self):
        self.assertAlmostEqual(amount_similarity(50000, 55000), 0.9091, places=4)     # the 50,000 vs 55,000 example
        self.assertEqual(amount_similarity(10, 10), 1.0)
        self.assertEqual(amount_similarity(10, 0), 0.0)
        self.assertIsNone(amount_similarity(None, 10))


class PairFeatureTests(unittest.TestCase):
    def test_identical_invoices(self):
        f = pair_features(FP, dict(FP))
        for k in (*FEATURES, "I_exact", "D_exact", "A_exact", "T", "T_exact"):
            self.assertAlmostEqual(f[k], 1.0)

    def test_changed_total_is_visible_in_A_only(self):
        f = pair_features(FP, dict(FP, A=55000.0))
        self.assertAlmostEqual(f["A"], 0.9091, places=4); self.assertEqual(f["A_exact"], 0.0)
        self.assertEqual((f["I"], f["D"], f["T"]), (1.0, 1.0, 1.0))

    def test_tax_only_change_is_invisible_to_the_five_features_but_not_to_T(self):
        f = pair_features(FP, dict(FP, T=5500.0))
        self.assertEqual([f[k] for k in "IVDA"], [1.0, 1.0, 1.0, 1.0])
        self.assertLess(f["T"], 1.0); self.assertEqual(f["T_exact"], 0.0)

    def test_changed_date_is_visible_in_D(self):
        f = pair_features(FP, dict(FP, D="2026-03-20"))
        self.assertLess(f["D"], 1.0); self.assertEqual(f["D_exact"], 0.0)

    def test_missing_values_give_none_not_zero(self):
        f = pair_features(FP, dict(FP, P="", I="", T=None))
        self.assertIsNone(f["P"]); self.assertIsNone(f["I"]); self.assertIsNone(f["T"])
        self.assertEqual(f["A"], 1.0)

    def test_all_features_stay_in_zero_one(self):
        other = {"I": "9999", "V": "zzz corp", "D": "2011-01-01", "A": 3.0, "T": 0.3, "P": "0" * 64}
        f = pair_features(FP, other)
        for k in (*FEATURES, "T"):
            self.assertTrue(0.0 <= f[k] <= 1.0, k)

    def test_features_do_not_depend_on_the_order_of_the_two_invoices(self):
        other = dict(FP, I="1009", A=52000.0, D="2026-04-01", P="f" * 48 + "0" * 16)
        a, b = pair_features(FP, other), pair_features(other, FP)
        for k in a:
            self.assertAlmostEqual(a[k], b[k])


SAMPLE = BASE_DIR / "data" / "reference" / "images" / "batch1_1" / "batch1-0001.jpg"


@unittest.skipUnless(SAMPLE.exists(), "reference image not available")
class AnalyseImageTests(unittest.TestCase):
    def test_pipeline_reads_a_real_invoice(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = analyse_image(SAMPLE, Path(tmp))
        self.assertTrue(rec["ok"])
        self.assertEqual(rec["fields"]["invoice_no"], "51109338")
        self.assertEqual(rec["fingerprint"]["D"], "2013-04-13")
        self.assertEqual(rec["fingerprint"]["T"], 564.02)
        self.assertEqual(len(rec["fingerprint"]["P"]), 64)

    def test_corrected_copy_is_removed_after_use(self):
        with tempfile.TemporaryDirectory() as tmp:
            tilted = Path(tmp) / "tilted_case.png"
            Image.open(SAMPLE).convert("RGB").rotate(5, expand=True, fillcolor=(255, 255, 255)).save(tilted)
            rec = analyse_image(tilted, Path(tmp) / "cache")
            self.assertIn("deskew", rec["applied"])
            self.assertFalse((PREPROCESSED_DIR / "tilted_case_prep.png").exists())


if __name__ == "__main__":
    unittest.main()