
import unittest
from unittest.mock import Mock, patch

from app.ml.inference import MlEngine
from app.modules.duplicate_detection import detect_duplicate
from app.modules.decision_engine import decide


class InconclusiveDecisionTests(unittest.TestCase):

    def setUp(self):

        self.model = Mock()

        self.engine = MlEngine(
            self.model,
            ["I", "V", "D", "A", "P", "T"],
        )

        self.fp = {
            "I": "372771",
            "V": "example company",
            "D": "2023-08-01",
            "A": None,
            "P": None,
            "T": None,
        }

    def test_ml_first_invoice_no_fake_confidence(self):

        result = self.engine.analyse(
            {}, self.fp, []
        )

        self.assertEqual(
            result["status"], "NO_MATCH"
        )

        self.assertIsNone(result["confidence"])
        self.assertIsNone(result["decision"])
        self.assertEqual(result["compared"], 0)

        self.model.predict_proba.assert_not_called()

    @patch("app.ml.inference.record_fingerprint")
    @patch("app.ml.inference.pair_features")
    def test_ml_no_eligible_comparisons(
        self, mock_features, mock_record_fp
    ):

        mock_record_fp.return_value = self.fp

        mock_features.return_value = {
            "I": 1.0,
            "V": 1.0,
            "D": 1.0,
            "A": None,
            "P": None,
            "T": None,
        }

        result = self.engine.analyse(
            {}, self.fp, [{"id": 1}]
        )

        self.assertEqual(
            result["status"], "NOT_CHECKABLE"
        )

        self.assertEqual(result["compared"], 0)
        self.assertEqual(result["skipped"], 1)
        self.assertIsNone(result["confidence"])

        self.model.predict_proba.assert_not_called()

    def test_rules_first_invoice(self):

        result = detect_duplicate(
            {}, [], self.fp
        )

        self.assertEqual(
            result["status"], "NO_MATCH"
        )

        self.assertIsNone(result["score"])

    def test_rules_no_eligible_comparisons(self):

        history = [
            {
                "id": 1,
                "fingerprint": {
                    "I": None,
                    "V": None,
                    "D": None,
                    "A": None,
                    "P": None,
                },
            }
        ]

        result = detect_duplicate(
            {}, history, self.fp
        )

        self.assertEqual(
            result["status"], "NOT_CHECKABLE"
        )

        self.assertEqual(result["compared"], 0)
        self.assertIsNone(result["score"])

    def test_inconclusive_requires_review(self):

        result = decide(
            {"issues": []},
            {
                "status": "NOT_CHECKABLE",
                "reason": "Insufficient evidence.",
            },
            {"status": "NOT_SCORED"},
        )

        self.assertEqual(
            result["status"], "NEEDS REVIEW"
        )

        self.assertIn(
            "Insufficient evidence.",
            result["reasons"],
        )

    def test_duplicate_remains_suspicious(self):

        result = decide(
            {"issues": []},
            {"status": "DUPLICATE"},
            {"status": "NOT_SCORED"},
        )

        self.assertEqual(
            result["status"], "SUSPICIOUS"
        )

    def test_unique_clean_invoice_remains_valid(self):

        result = decide(
            {"issues": []},
            {"status": "NO_MATCH"},
            {"status": "NOT_SCORED"},
        )

        self.assertEqual(
            result["status"], "VALID"
        )


if __name__ == "__main__":
    unittest.main()
