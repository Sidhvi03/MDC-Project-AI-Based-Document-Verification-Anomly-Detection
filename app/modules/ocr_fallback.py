"""Selective OCR recovery for missing invoice numbers."""

import logging

from app.modules.extraction import extract_fields
from app.modules.ocr import run_ocr, field_evidence


logger = logging.getLogger(__name__)


def recover_invoice_number(path, fields, evidence):
    """
    Recover a missing invoice number using PSM 3.

    Existing extracted fields are preserved.
    OCR evidence is taken from the fallback pass.
    """

    if fields.get("invoice_no"):
        return fields, evidence

    try:
        fallback = run_ocr(path, psm=3)

        candidate_fields = extract_fields(
            fallback["text"]
        )

        candidate = candidate_fields.get("invoice_no")

        if not candidate:
            return fields, evidence

        candidate_evidence = field_evidence(
            candidate_fields,
            fallback["words"],
        ).get("invoice_no")

        if not candidate_evidence:
            return fields, evidence

        if candidate_evidence["conf"] < 80.0:
            return fields, evidence

        updated_fields = dict(fields)
        updated_evidence = dict(evidence)

        updated_fields["invoice_no"] = candidate

        updated_fields["ocr_text"] = (
            fields.get("ocr_text", "")
            + "\n\n--- FALLBACK OCR (PSM 3) ---\n"
            + fallback["text"]
        )

        updated_evidence["invoice_no"] = (
            candidate_evidence
        )

        logger.info(
            "Missing invoice number recovered using PSM 3"
        )

        return updated_fields, updated_evidence

    except Exception:
        logger.exception(
            "Optional OCR fallback failed; "
            "preserving primary extraction"
        )

        return fields, evidence