import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from app.ml.comparison import RandomForestModel
from app.ml.inference import MlEngine, record_fingerprint
from app.modules.fingerprint import build_fingerprint
from app.ml.training import FEATURE_SETS

SIX = FEATURE_SETS["6"]
HASH = "a" * 64
OTHER_HASH = "5" * 32 + "a" * 32


def toy_pair_features(n=450, seed=0):
    """Rule-based pair features: U = different invoices, D = same, M = one of amount / date / tax changed."""
    rng = np.random.RandomState(seed)
    rows = []
    for i in range(n):
        label = "UDM"[i % 3]
        if label == "U":
            f = dict(I=rng.uniform(.3, .7), V=rng.uniform(0, .4), D=rng.uniform(0, .3), A=rng.uniform(0, .6), P=rng.uniform(.3, .7), T=rng.uniform(0, .6))
        elif label == "D":
            f = dict(I=1.0, V=rng.uniform(.85, 1), D=1.0, A=1.0, P=rng.uniform(.8, 1), T=1.0)
        else:
            f = dict(I=1.0, V=rng.uniform(.85, 1), D=1.0, A=1.0, P=rng.uniform(.8, 1), T=1.0)
            changed = ["A", "D", "T"][i // 3 % 3]
            f[changed] = rng.uniform(.5, .95)
        rows.append({**f, "label": label})
    return pd.DataFrame(rows)


def engine():
    model = RandomForestModel(SIX, {"n_estimators": 60, "max_depth": 6}).fit(toy_pair_features())
    return MlEngine(model, SIX, {"id": "T1", "name": "Toy forest", "features": SIX})


def invoice(no="12590251", seller="Harrison Tucker and Chase LLC", date="2016-01-17", total=2237.95, tax=203.45, page=HASH):
    fields = {"invoice_no": no, "seller": seller, "invoice_date": date, "total": total, "tax_amount": tax}
    fp = build_fingerprint(fields); fp["P"] = page
    return fields, fp


def record(rid, fields, fp):
    return {"id": rid, "invoice_no": fields["invoice_no"], "seller": fields["seller"], "invoice_date": fields["invoice_date"],
            "total": fields["total"], "fingerprint": json.dumps(fp), "ocr_text": ""}


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = engine()
        cls.f0, cls.fp0 = invoice()
        cls.history = [record(1, *invoice("99990001", "Walton Brothers", "2012-05-01", 90.0, 8.0, OTHER_HASH)), record(7, cls.f0, cls.fp0)]

    def test_same_invoice_is_a_duplicate_and_the_right_record_is_matched(self):
        r = self.eng.analyse(*invoice(), self.history)
        self.assertEqual((r["status"], r["decision"], r["match_id"]), ("DUPLICATE", "D", 7))
        self.assertGreater(r["confidence"], 0.8)
        self.assertTrue(all(row["status"] == "match" for row in r["comparison"]))
        self.assertEqual(r["conflicting_fields"], [])

    def test_changed_total_is_modified_and_named_in_the_explanation(self):
        r = self.eng.analyse(*invoice(total=2937.95), self.history)
        self.assertEqual((r["status"], r["decision"], r["match_id"]), ("MODIFIED", "M", 7))
        self.assertEqual(r["conflicting_fields"], ["Total amount"])
        self.assertIn("Total amount", r["reason"])

    def test_tax_only_change_is_modified(self):
        r = self.eng.analyse(*invoice(tax=250.0), self.history)
        self.assertEqual(r["decision"], "M"); self.assertEqual(r["conflicting_fields"], ["Tax amount"])

    def test_changed_date_is_modified(self):
        r = self.eng.analyse(*invoice(date="2016-02-20"), self.history)
        self.assertEqual(r["decision"], "M"); self.assertIn("Invoice date", r["conflicting_fields"])

    def test_unrelated_invoice_is_unique(self):
        r = self.eng.analyse(*invoice("11112222", "Parker and Sons", "2019-09-09", 5000.0, 450.0, "0" * 64), self.history)
        self.assertEqual((r["status"], r["decision"], r["match_id"]), ("NO_MATCH", "U", None))
        self.assertIsNotNone(r["best_id"])

    def test_probabilities_add_up_and_confidence_is_the_chosen_class(self):
        r = self.eng.analyse(*invoice(total=2937.95), self.history)
        self.assertAlmostEqual(sum(r["probabilities"].values()), 1.0, places=3)
        self.assertEqual(r["confidence"], r["probabilities"][r["decision"]])

    def test_first_invoice_has_nothing_to_compare_with(self):
        r = self.eng.analyse(*invoice(), [])
        self.assertEqual(
            (r["status"], r["decision"]),
            ("NO_MATCH", None)
        )

        self.assertIsNone(r["confidence"])
        self.assertIsNone(r["score"])
        self.assertEqual(r["compared"], 0)

    def test_too_few_fields_cannot_be_checked(self):
        fields, fp = invoice(no="", seller="", date="2016-01-17", total=10.0)
        self.assertEqual(self.eng.analyse(fields, fp, self.history)["status"], "NOT_CHECKABLE")

    def test_result_can_be_stored_as_json(self):
        json.dumps(self.eng.analyse(*invoice(total=2937.95), self.history))

    def test_old_record_without_tax_gets_it_from_its_stored_ocr_text(self):
        text = "Invoice no: 123456\nDate of issue: 03/12/2020\nSUMMARY\nVAT [%] Net worth VAT Gross worth\n10% 1 000,00 100,00 1 100,00\nTotal $ 1 000,00 $ 100,00 $ 1 100,00\n"
        old = {"id": 3, "invoice_no": "123456", "seller": "A", "invoice_date": "2020-03-12", "total": 1100.0, "ocr_text": text,
               "fingerprint": json.dumps({"I": "123456", "V": "a", "D": "2020-03-12", "A": 1100.0, "P": HASH, "id": None})}
        self.assertEqual(record_fingerprint(old)["T"], 100.0)

    def test_a_model_without_probabilities_still_works(self):
        class Stub:
            def predict(self, frame):
                return ["D"] * len(frame)
        r = MlEngine(Stub(), SIX).analyse(*invoice(), self.history)
        self.assertEqual((r["decision"], r["confidence"]), ("D", 1.0))


class LoadTests(unittest.TestCase):
    def test_missing_files_give_none_and_saved_model_is_loaded(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(MlEngine.load(tmp))
            eng = engine()
            joblib.dump(eng.model, Path(tmp) / "selected_model.joblib")
            (Path(tmp) / "selected_model.json").write_text(json.dumps({"id": "T1", "name": "Toy", "features": SIX}), encoding="utf-8")
            loaded = MlEngine.load(tmp)
            f, fp = invoice()
            hist = [record(7, f, fp)]
            self.assertEqual(loaded.analyse(f, fp, hist)["decision"], eng.analyse(f, fp, hist)["decision"])

class IncompleteRecordTests(unittest.TestCase):
    """An earlier invoice whose fields could not be read must never be used as a 'match' (found in the first browser test)."""
    @classmethod
    def setUpClass(cls):
        cls.eng = engine()

    @staticmethod
    def incomplete(rid, **fp):
        base = {"I": "", "V": "", "D": "", "A": None, "T": None, "P": OTHER_HASH, "id": None}
        base.update(fp)
        return {"id": rid, "invoice_no": base["I"], "seller": "", "invoice_date": "", "total": base["A"], "ocr_text": "",
                "fingerprint": json.dumps(base)}

    def test_a_new_invoice_is_not_called_modified_because_of_an_unreadable_record(self):
        new = invoice("51109338", "Andrews, Kirby and Valdez", "2013-04-13", 6204.19, 564.02, "0" * 64)
        for fp in ({"A": 646.0}, {"I": "82246"}):                    # like batch2-0868 and batch2-0579
            r = self.eng.analyse(*new, [self.incomplete(3, **fp)])
            self.assertEqual(
                (r["status"], r["decision"], r["match_id"]),
                ("NOT_CHECKABLE", None, None)
            )

            self.assertIsNone(r["confidence"])
            self.assertEqual(r["compared"], 0)
            self.assertEqual((r["compared"], r["skipped"]), (0, 1))
            self.assertIn("insufficient comparable fields", r["reason"])

    def test_unreadable_records_are_skipped_but_a_complete_record_still_matches(self):
        f, fp = invoice()
        r = self.eng.analyse(f, fp, [self.incomplete(3, A=646.0), record(7, f, fp), self.incomplete(9, I="82246")])
        self.assertEqual((r["status"], r["match_id"], r["compared"], r["skipped"]), ("DUPLICATE", 7, 1, 2))
        self.assertEqual([m["id"] for m in r["top_matches"]], [7])

    def test_a_record_missing_only_the_tax_is_still_compared(self):
        f, fp = invoice()
        old = record(7, f, dict(fp, T=None))
        r = self.eng.analyse(f, fp, [old])
        self.assertEqual((r["compared"], r["skipped"]), (1, 0))

    def test_complete_records_report_that_nothing_was_skipped(self):
        f, fp = invoice()
        r = self.eng.analyse(f, fp, [record(7, f, fp)])
        self.assertEqual((r["compared"], r["skipped"]), (1, 0))

if __name__ == "__main__":
    unittest.main()