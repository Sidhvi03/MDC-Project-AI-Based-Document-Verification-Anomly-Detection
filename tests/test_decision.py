import unittest

from app.modules.decision_engine import decide

NO_ANOMALY = {"status": "NOT_SCORED"}


class DecisionTests(unittest.TestCase):
    def test_duplicate_and_modified_are_both_suspicious(self):
        for status in ("DUPLICATE", "MODIFIED"):
            r = decide({"issues": []}, {"status": status, "reason": f"{status} reason"}, NO_ANOMALY)
            self.assertEqual(r["status"], "SUSPICIOUS"); self.assertEqual(r["reasons"][0], f"{status} reason")

    def test_unique_without_issues_is_valid(self):
        self.assertEqual(decide({"issues": []}, {"status": "NO_MATCH"}, NO_ANOMALY)["status"], "VALID")

    def test_unique_with_a_validation_issue_needs_review(self):
        r = decide({"issues": ["Total missing"]}, {"status": "NO_MATCH"}, NO_ANOMALY)
        self.assertEqual((r["status"], r["reasons"]), ("NEEDS REVIEW", ["Total missing"]))

    def test_inconclusive_duplicate_check_requires_review(self):
        result = decide(
            {"issues": []},
            {"status": "NOT_CHECKABLE"},
            NO_ANOMALY,
        )

        self.assertEqual(
            result["status"],
            "NEEDS REVIEW",
        )

        self.assertTrue(result["reasons"])
    def test_old_possible_duplicate_still_needs_review(self):
        self.assertEqual(decide({"issues": []}, {"status": "POSSIBLE_DUPLICATE", "reason": "x"}, NO_ANOMALY)["status"], "NEEDS REVIEW")


if __name__ == "__main__":
    unittest.main()