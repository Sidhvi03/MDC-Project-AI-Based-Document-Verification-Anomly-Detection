
"""Integration tests for Step 14 dashboard and audit features."""

import csv
import io
import json
import unittest

from copy import deepcopy
from unittest.mock import patch

from app.main import app


def make_record(
    record_id,
    filename,
    invoice_no,
    seller,
    status,
    duplicate_status,
    compared=1,
    skipped=0,
):
    return {
        "id": record_id,
        "file_name": filename,
        "invoice_no": invoice_no,
        "seller": seller,
        "total": 1500.00,
        "total_raw": "1500.00",
        "fp_id": "abcdef123456",
        "status": status,
        "duplicate_status": duplicate_status,
        "duplicate_detail": json.dumps({
            "compared": compared,
            "skipped": skipped,
        }),
        "reasons": json.dumps(
            [] if status == "VALID"
            else ["Manual review required"]
        ),
        "created_at": "2026-12-04 10:00:00",
    }


def make_event(
    event_id,
    action,
    filename,
    status,
    decision=None,
    score=None,
    details=None,
):
    return {
        "id": event_id,
        "created_at": "2026-12-04 10:00:00",
        "action": action,
        "file_name": filename,
        "record_id": event_id,
        "decision": decision,
        "score": score,
        "status": status,
        "details": json.dumps(details or {}),
    }


class DashboardAuditTests(unittest.TestCase):

    def setUp(self):

        self.old_testing = app.config["TESTING"]
        app.config["TESTING"] = True

        self.addCleanup(
            app.config.__setitem__,
            "TESTING",
            self.old_testing,
        )

        self.client = app.test_client()

        # Simulate an authenticated test session.
        # No real credentials are needed.
        with self.client.session_transaction() as session:
            session["authenticated"] = True
            session["username"] = "test_admin"

        # Isolated invoice fixtures.
        self.records = [

            make_record(
                101,
                "fixture_first.png",
                "INV-1001",
                "Alpha Supplies",
                "VALID",
                "NO_MATCH",
                compared=0,
                skipped=0,
            ),

            make_record(
                102,
                "fixture_unique.png",
                "INV-1002",
                "Beta Traders",
                "VALID",
                "NO_MATCH",
            ),

            make_record(
                103,
                "fixture_duplicate.png",
                "INV-1001",
                "Alpha Supplies",
                "SUSPICIOUS",
                "DUPLICATE",
            ),

            make_record(
                104,
                "fixture_incomplete.png",
                "INV-1003",
                "Gamma Devices",
                "NEEDS REVIEW",
                "NOT_CHECKABLE",
                compared=0,
                skipped=3,
            ),
        ]

        # Isolated audit fixtures.
        self.events = [

            make_event(
                101,
                "processed",
                "fixture_first.png",
                "VALID",
                details={
                    "duplicate_status": "NO_MATCH",
                    "compared": 0,
                    "skipped": 0,
                },
            ),

            make_event(
                102,
                "processed",
                "fixture_incomplete.png",
                "NEEDS REVIEW",
                details={
                    "duplicate_status": "NOT_CHECKABLE",
                    "compared": 0,
                    "skipped": 3,
                },
            ),

            make_event(
                103,
                "exact_file_duplicate",
                "fixture_duplicate.png",
                "VALID",
                decision="D",
                score=1.0,
            ),

            make_event(
                104,
                "rejected",
                "=1+1",
                "REJECTED",
                details={
                    "reason": "Invalid file",
                },
            ),
        ]

        # Replace database reads with isolated fixtures.
        # Deep copies prevent mutations between requests.
        records_patch = patch(
            "app.main.get_all",
            side_effect=lambda: deepcopy(self.records),
        )

        audit_patch = patch(
            "app.main.get_audit_logs",
            side_effect=lambda *args, **kwargs:
                deepcopy(self.events),
        )

        records_patch.start()
        audit_patch.start()

        self.addCleanup(records_patch.stop)
        self.addCleanup(audit_patch.stop)

    def get_page(self, url, query=None):

        response = self.client.get(
            url,
            query_string=query or {},
        )

        self.assertEqual(response.status_code, 200)

        return response.get_data(as_text=True)

    def get_csv(self, query=None):

        response = self.client.get(
            "/audit.csv",
            query_string=query or {},
        )

        self.assertEqual(response.status_code, 200)

        self.assertIn(
            "text/csv",
            response.content_type,
        )

        self.assertIn(
            "attachment",
            response.headers.get(
                "Content-Disposition", ""
            ),
        )

        return list(
            csv.DictReader(
                io.StringIO(
                    response.get_data(as_text=True)
                )
            )
        )

    # =====================================
    # DASHBOARD TESTS
    # =====================================

    def test_dashboard_statistics(self):

        page = self.get_page("/")

        self.assertIn(
            "Showing 4 of 4 stored invoices",
            page,
        )

        self.assertIn(
            "Valid: 2",
            page,
        )

        self.assertIn(
            "Needs review: 1",
            page,
        )

        self.assertIn(
            "Flagged: 1",
            page,
        )

        self.assertIn(
            "First Invoice",
            page,
        )

        self.assertIn(
            "Unique Invoice",
            page,
        )

        self.assertIn(
            "Duplicate Check Inconclusive",
            page,
        )

    def test_case_insensitive_search(self):

        page = self.get_page(
            "/",
            {"q": "inv-1001"},
        )

        self.assertIn("fixture_first.png", page)
        self.assertIn("fixture_duplicate.png", page)

        self.assertNotIn("fixture_unique.png", page)
        self.assertNotIn("fixture_incomplete.png", page)

        self.assertIn(
            "Showing 2 of 4 stored invoices",
            page,
        )

    def test_status_filter(self):

        page = self.get_page(
            "/",
            {"status": "NEEDS REVIEW"},
        )

        self.assertIn("fixture_incomplete.png", page)

        self.assertNotIn("fixture_first.png", page)
        self.assertNotIn("fixture_unique.png", page)
        self.assertNotIn("fixture_duplicate.png", page)

        self.assertIn(
            "Showing 1 of 4 stored invoices",
            page,
        )

    def test_decision_filter(self):

        cases = [
            ("first_invoice", "fixture_first.png"),
            ("unique", "fixture_unique.png"),
            ("duplicate", "fixture_duplicate.png"),
            ("not_checkable", "fixture_incomplete.png"),
        ]

        for decision, expected in cases:

            with self.subTest(decision=decision):

                page = self.get_page(
                    "/",
                    {"decision": decision},
                )

                self.assertIn(expected, page)

                self.assertIn(
                    "Showing 1 of 4 stored invoices",
                    page,
                )

                for record in self.records:

                    filename = record["file_name"]

                    if filename != expected:
                        self.assertNotIn(filename, page)

    def test_combined_search_and_filters(self):

        page = self.get_page(
            "/",
            {
                "q": "alpha supplies",
                "status": "SUSPICIOUS",
                "decision": "duplicate",
            },
        )

        self.assertIn("fixture_duplicate.png", page)

        self.assertNotIn("fixture_first.png", page)
        self.assertNotIn("fixture_unique.png", page)
        self.assertNotIn("fixture_incomplete.png", page)

        self.assertIn(
            "Showing 1 of 4 stored invoices",
            page,
        )

    def test_no_matching_records(self):

        page = self.get_page(
            "/",
            {"q": "nonexistent-invoice-999"},
        )

        self.assertIn(
            "Showing 0 of 4 stored invoices",
            page,
        )

        self.assertIn(
            "No invoices match the current filters",
            page,
        )

        for record in self.records:
            self.assertNotIn(
                record["file_name"],
                page,
            )

    # =====================================
    # AUDIT TESTS
    # =====================================

    def test_audit_action_filter(self):

        page = self.get_page(
            "/audit",
            {"action": "processed"},
        )

        self.assertIn("fixture_first.png", page)
        self.assertIn("fixture_incomplete.png", page)

        self.assertNotIn("fixture_duplicate.png", page)

        self.assertIn(
            "Showing 2 of 4 recent events",
            page,
        )

        self.assertIn("First invoice", page)
        self.assertIn("Inconclusive", page)

    def test_audit_status_filter(self):

        page = self.get_page(
            "/audit",
            {"status": "NEEDS REVIEW"},
        )

        self.assertIn("fixture_incomplete.png", page)

        self.assertNotIn("fixture_first.png", page)
        self.assertNotIn("fixture_duplicate.png", page)

        self.assertIn(
            "Showing 1 of 4 recent events",
            page,
        )

    # =====================================
    # CSV EXPORT TESTS
    # =====================================

    def test_filtered_csv_export(self):

        rows = self.get_csv(
            {"action": "processed"}
        )

        self.assertEqual(len(rows), 2)

        self.assertTrue(
            all(
                row["action"] == "processed"
                for row in rows
            )
        )

        self.assertEqual(
            {row["file"] for row in rows},
            {
                "fixture_first.png",
                "fixture_incomplete.png",
            },
        )

        # Combined CSV filters.
        rows = self.get_csv({
            "action": "processed",
            "status": "NEEDS REVIEW",
            "q": "incomplete",
        })

        self.assertEqual(len(rows), 1)

        self.assertEqual(
            rows[0]["file"],
            "fixture_incomplete.png",
        )

    def test_csv_formula_injection_protection(self):

        dangerous_values = [
            "=1+1",
            "+1+1",
            "-1+1",
            "@SUM(1,1)",
            "  =1+1",
            "\t=1+1",
            "\r=1+1",
            "\n=1+1",
        ]

        for value in dangerous_values:

            with self.subTest(value=repr(value)):

                self.events[-1]["file_name"] = value

                rows = self.get_csv(
                    {"action": "rejected"}
                )

                self.assertEqual(len(rows), 1)

                self.assertEqual(
                    rows[0]["file"],
                    "'" + value,
                )


if __name__ == "__main__":
    unittest.main()
