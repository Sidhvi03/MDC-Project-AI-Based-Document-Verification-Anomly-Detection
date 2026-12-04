import json
import unittest

from app.modules.duplicate_detection import (
    classify, detect_duplicate, feature_similarities, weighted_score,
)
from app.modules.fingerprint import build_fingerprint

BASE = {"invoice_no": "12590251", "seller": "Harrison Tucker and Chase LLC",
        "invoice_date": "2016-01-17", "total": 2237.95}
RECORD = dict(BASE, id=7, fingerprint=json.dumps(build_fingerprint(BASE)))


def run(**changes):
    fields = dict(BASE, **changes)
    return detect_duplicate(fields, [RECORD], build_fingerprint(fields))


class ScoreTests(unittest.TestCase):
    def test_all_four_exact_is_exactly_on_the_duplicate_threshold(self):
        # 0.30+0.25+0.15+0.20 = 0.90 must count as a duplicate despite float rounding.
        s = weighted_score({"I": 1.0, "V": 1.0, "D": 1.0, "A": 1.0, "P": 0.0})
        self.assertEqual(s, 0.9); self.assertEqual(classify(s), "duplicate")

    def test_class_boundaries(self):
        self.assertEqual(classify(0.8999), "modified")
        self.assertEqual(classify(0.70), "modified")
        self.assertEqual(classify(0.6999), "unique")
        self.assertEqual(classify(None), "not_checkable")

    def test_missing_features_are_scaled_up(self):
        self.assertEqual(weighted_score({"I": 1.0, "V": 1.0}), 1.0)

    def test_too_little_evidence_gives_no_score(self):
        self.assertIsNone(weighted_score({"D": 1.0, "A": 1.0, "P": 1.0}))   # only 0.45 of the weight

    def test_phash_is_corrected_for_chance(self):
        same = "f" * 64
        self.assertEqual(feature_similarities({"P": same}, {"P": same})["P"], 1.0)
        half = "f" * 32 + "0" * 32          # 50 % of bits agree = what random pages score
        self.assertEqual(feature_similarities({"P": same}, {"P": half})["P"], 0.0)


class ScenarioTests(unittest.TestCase):
    def test_identical_content_is_duplicate(self):
        r = run(); self.assertEqual((r["status"], r["label"]), ("DUPLICATE", "duplicate"))
        self.assertEqual(r["match_id"], 7); self.assertEqual(r["conflicting_fields"], [])

    def test_changed_amount_is_modified(self):
        r = run(total=2937.95)
        self.assertEqual(r["status"], "MODIFIED"); self.assertEqual(r["conflicting_fields"], ["Total amount"])

    def test_date_changed_by_one_day_is_not_a_duplicate(self):
        self.assertEqual(run(invoice_date="2016-01-18")["status"], "MODIFIED")

    def test_ocr_typo_in_seller_still_duplicate(self):
        self.assertEqual(run(seller="Harrison Tuker and Chase LLC")["status"], "DUPLICATE")

    def test_changed_seller_is_modified(self):
        self.assertEqual(run(seller="Walton Brothers")["status"], "MODIFIED")

    def test_invoice_number_off_by_one_digit_is_flagged_as_conflict(self):
        r = run(invoice_no="12590257")
        self.assertEqual(r["status"], "DUPLICATE"); self.assertIn("Invoice number", r["conflicting_fields"])

    def test_completely_different_invoice_is_unique(self):
        r = run(invoice_no="36033621", seller="Walton", invoice_date="2017-04-18", total=243.71)
        self.assertEqual(r["status"], "NO_MATCH"); self.assertIsNone(r["match_id"])

    def test_recurring_vendor_new_invoice_is_unique(self):
        r = run(invoice_no="55512345", invoice_date="2016-03-02", total=1200.0)
        self.assertEqual(r["status"], "NO_MATCH")

    def test_not_checkable_when_new_invoice_has_too_little(self):
        fields = {"invoice_no": "", "seller": "", "invoice_date": "2016-01-17", "total": 5.0}
        r = detect_duplicate(fields, [RECORD], build_fingerprint(fields))
        self.assertEqual(r["status"], "NOT_CHECKABLE")

    def test_empty_history_is_unique(self):
        self.assertEqual(detect_duplicate(BASE, [])["status"], "NO_MATCH")

    def test_record_without_stored_fingerprint_is_rebuilt(self):
        old = dict(BASE, id=3)            # saved before Step 4: no fingerprint column value
        self.assertEqual(detect_duplicate(BASE, [old])["status"], "DUPLICATE")

    def test_best_of_several_records_is_chosen(self):
        other = dict(BASE, id=1, invoice_no="99999999", seller="Other Co", total=5.0,
                     fingerprint=json.dumps(build_fingerprint(dict(BASE, invoice_no="99999999", seller="Other Co", total=5.0))))
        r = detect_duplicate(BASE, [other, RECORD], build_fingerprint(BASE))
        self.assertEqual(r["match_id"], 7); self.assertEqual(r["top_matches"][0]["id"], 7)

    def test_explanation_contributions_add_up_to_the_score(self):
        r = run(total=2937.95)
        total = sum(c["contribution"] for c in r["components"].values() if c["used"])
        self.assertAlmostEqual(total, r["score"], places=2)

    def test_result_is_json_serialisable(self):
        json.dumps(run(total=2937.95))


if __name__ == "__main__":
    unittest.main()