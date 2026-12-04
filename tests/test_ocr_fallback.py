import unittest
from unittest.mock import patch

from app.modules.ocr_fallback import (
    recover_invoice_number,
)


class OCRFallbackTests(unittest.TestCase):

    @patch("app.modules.ocr_fallback.run_ocr")
    def test_existing_number_preserved(self, mock_ocr):

        fields = {"invoice_no": "51109338"}

        result, evidence = recover_invoice_number(
            "test.jpg", fields, {}
        )

        self.assertEqual(result, fields)
        mock_ocr.assert_not_called()

    @patch("app.modules.ocr_fallback.field_evidence")
    @patch("app.modules.ocr_fallback.run_ocr")
    def test_missing_number_recovered(
        self, mock_ocr, mock_evidence
    ):

        mock_ocr.return_value = {
            "text": "INVOICE 372771",
            "words": [],
        }

        mock_evidence.return_value = {
            "invoice_no": {
                "conf": 95.0,
                "box": [10, 10, 100, 20],
            }
        }

        fields = {
            "invoice_no": "",
            "seller": "Example Company",
            "gross_total": None,
            "ocr_text": "Original OCR",
        }

        result, evidence = recover_invoice_number(
            "test.jpg", fields, {}
        )

        self.assertEqual(
            result["invoice_no"], "372771"
        )

        self.assertEqual(
            result["seller"], "Example Company"
        )

        self.assertIsNone(result["gross_total"])

        self.assertEqual(
            evidence["invoice_no"]["conf"], 95.0
        )

        self.assertEqual(fields["invoice_no"], "")

        mock_ocr.assert_called_once_with(
            "test.jpg", psm=3
        )

    @patch("app.modules.ocr_fallback.run_ocr")
    def test_no_candidate(self, mock_ocr):

        mock_ocr.return_value = {
            "text": "Incomplete document",
            "words": [],
        }

        fields = {"invoice_no": ""}

        result, evidence = recover_invoice_number(
            "test.jpg", fields, {}
        )

        self.assertEqual(result, fields)

    @patch("app.modules.ocr_fallback.field_evidence")
    @patch("app.modules.ocr_fallback.run_ocr")
    def test_low_confidence_rejected(
        self, mock_ocr, mock_evidence
    ):

        mock_ocr.return_value = {
            "text": "INVOICE 372771",
            "words": [],
        }

        mock_evidence.return_value = {
            "invoice_no": {
                "conf": 40.0,
                "box": [10, 10, 100, 20],
            }
        }

        fields = {"invoice_no": ""}

        result, evidence = recover_invoice_number(
            "test.jpg", fields, {}
        )

        self.assertEqual(result, fields)

    @patch("app.modules.ocr_fallback.run_ocr")
    def test_fallback_error_preserves_fields(
        self, mock_ocr
    ):

        mock_ocr.side_effect = RuntimeError(
            "Simulated OCR failure"
        )

        fields = {"invoice_no": ""}

        with self.assertLogs(
            "app.modules.ocr_fallback",
            level="ERROR",
        ):

            result, evidence = recover_invoice_number(
                "test.jpg", fields, {}
            )

        self.assertEqual(result, fields)


if __name__ == "__main__":
    unittest.main()