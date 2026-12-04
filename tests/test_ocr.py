import unittest
from app.modules.ocr import _match_sequence, _label_layout_from_words, _amount_matches, field_evidence


def W(text, left, top, conf=90, width=60, height=20, line=(1, 1, 1)):
    return {"text": text, "conf": conf, "left": left, "top": top,
            "width": width, "height": height, "line": line}


class FieldEvidenceTests(unittest.TestCase):
    def test_sequence_match_finds_multiword_name(self):
        words = [W("Seller:", 0, 0), W("Smith", 0, 30), W("and", 70, 30), W("Sons", 110, 30)]
        self.assertEqual(_match_sequence(["Smith", "and", "Sons"], words), [1, 2, 3])

    def test_sequence_match_ignores_punctuation_and_case(self):
        words = [W("No:", 0, 0), W("123-45", 50, 0)]
        self.assertEqual(_match_sequence(["12345"], words), [1])

    def test_missing_value_gives_none(self):
        words = [W("hello", 0, 0)]
        self.assertEqual(_match_sequence(["absent"], words), [])
        ev = field_evidence({"invoice_no": "999", "seller": "", "total": None}, words)
        self.assertIsNone(ev["invoice_no"]); self.assertIsNone(ev["seller"]); self.assertIsNone(ev["total"])

    def test_confidence_is_average_and_box_is_union(self):
        words = [W("Smith", 10, 100, conf=80), W("Sons", 80, 102, conf=60, width=50, height=18)]
        ev = field_evidence({"seller": "Smith Sons"}, words)
        self.assertEqual(ev["seller"]["conf"], 70.0)
        self.assertEqual(ev["seller"]["box"], [10, 100, 120, 20])

    def test_amount_is_matched_with_comma_decimal(self):
        words = [W("Total", 0, 0), W("$", 50, 0, conf=40), W("819,06", 70, 0, conf=95)]
        ev = field_evidence({"gross_total": 819.06}, words)
        self.assertEqual(ev["total"]["conf"], 95.0)

    def test_amount_split_by_thousands_space(self):
        # Invoices print 6 204,19 and Tesseract reads it as two words.
        words = [W("Total", 0, 0), W("$", 50, 0, conf=40), W("6", 90, 0, conf=95), W("204,19", 120, 0, conf=93)]
        self.assertEqual(_amount_matches(6204.19, words), [2, 3])
        self.assertEqual(field_evidence({"gross_total": 6204.19}, words)["total"]["conf"], 94.0)

    def test_amount_printed_twice_uses_best_reading(self):
        words = [W("17,10", 0, 0, conf=96), W("x", 60, 0), W("17,10", 120, 0, conf=29)]
        self.assertEqual(_amount_matches(17.10, words), [0])

    def test_amount_not_found(self):
        self.assertEqual(_amount_matches(5.0, [W("hello", 0, 0)]), [])

    def test_unreadable_words_with_negative_conf_are_ignored(self):
        words = [W("abc", 0, 0, conf=-1)]
        self.assertIsNone(field_evidence({"invoice_no": "abc"}, words)["invoice_no"])


class LabelLayoutTests(unittest.TestCase):
    def test_seller_and_client_split_by_page_midpoint(self):
        words = [W("Seller:", 50, 100), W("Client:", 650, 100),
                 W("Smith", 50, 140), W("Ltd", 130, 142),
                 W("Jones", 650, 141), W("LLC", 730, 140)]
        self.assertEqual(_label_layout_from_words(words, 1000),
                         {"seller": "Smith Ltd", "client": "Jones LLC"})

    def test_no_labels_gives_empty(self):
        self.assertEqual(_label_layout_from_words([W("hello", 0, 0)], 1000), {})


if __name__ == "__main__":
    unittest.main()