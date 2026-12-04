import random
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from app.ml.image_variants import (
    find_amount_groups, format_like, make_duplicate_variant, new_amount, paint_text,
)
from app.ml.pairs import build_pairs, run_quality_checks
from app.ml.reference_data import _to_float, apply_edits, failure_summary
from app.ml.reference_db import connect, write_dataset


def W(text, left, top=10, line=1):
    return {"text": text, "left": left, "top": top, "width": 50, "height": 20, "line": line}


class AmountTests(unittest.TestCase):
    def test_annotation_amount_formats(self):
        self.assertEqual(_to_float("232.95"), 232.95)
        self.assertEqual(_to_float("819,06"), 819.06)
        self.assertEqual(_to_float("70 577,35"), 70577.35)
        self.assertEqual(_to_float("3 838.87"), 3838.87)
        self.assertIsNone(_to_float(""))

    def test_new_amount_is_always_different_and_positive(self):
        rng = random.Random(1)
        for old in (0.99, 5.0, 232.95, 70577.35):
            for _ in range(200):
                new = new_amount(old, rng)
                self.assertGreater(new, 0); self.assertNotEqual(new, old)

    def test_format_keeps_the_style_of_the_page(self):
        self.assertEqual(format_like(["$", "6", "204,19"][1:], 7204.19), "7 204,19")
        self.assertEqual(format_like(["$5", "138,35"], 6138.35), "$6 138,35")
        self.assertEqual(format_like(["232.95"], 1000.5), "1,000.50")

    def test_amount_split_by_thousands_space_is_found_everywhere(self):
        words = [W("6", 0), W("204,19", 60), W("x", 120), W("6", 200, line=2), W("204,19", 260, line=2)]
        self.assertEqual(find_amount_groups(words, 6204.19), [[0, 1], [3, 4]])
        self.assertEqual(find_amount_groups(words, 1.0), [])


class VariantTests(unittest.TestCase):
    def test_duplicate_variant_changes_the_file_but_keeps_it_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "a.png", Path(tmp) / "b.jpg"
            Image.new("RGB", (600, 800), "white").save(src)
            meta = make_duplicate_variant(src, dst, random.Random(3))
            self.assertTrue(dst.exists()); self.assertNotEqual(src.read_bytes(), dst.read_bytes())
            self.assertEqual(meta["edits"], []); self.assertTrue(meta["type"].startswith("D_"))
            Image.open(dst).verify()

    def test_painting_replaces_the_old_text(self):
        im = Image.new("RGB", (400, 120), "white")
        ImageDraw.Draw(im).text((40, 40), "1 234,56", fill="black")
        before = np.asarray(im).copy()
        paint_text(im, (30, 35, 120, 60), "9 999,99", align="right")
        self.assertFalse(np.array_equal(before, np.asarray(im)))
        corner = np.asarray(im)[10:20, 300:390]            # untouched area stays white
        self.assertTrue((corner == 255).all())


class PairTests(unittest.TestCase):
    @staticmethod
    def _invoices(n=60):
        inv, rng = [], random.Random(0)
        for i in range(1, n + 1):
            inv.append({"id": i, "kind": "original", "split": "train" if i <= int(n * 0.8) else "test", "source_id": None,
                        "variant_kind": None, "variant_type": None, "invoice_number": str(1000 + i),
                        "invoice_date": "2020-01-02", "total": 10.0 + i})
        nxt = n + 1
        for src in inv[:n]:
            for kind in ("D", "M", "UH"):
                inv.append({"id": nxt, "kind": "variant", "split": src["split"], "source_id": src["id"], "variant_kind": kind,
                            "variant_type": {"D": "D_jpeg", "M": "M_total", "UH": "U_hard"}[kind],
                            "invoice_number": "1", "invoice_date": "2020-01-02", "total": 5.0}); nxt += 1
        return inv

    def test_pairs_are_balanced_unique_and_labeled_by_construction(self):
        inv = self._invoices()
        pairs, info = build_pairs(inv, per_class=20, seed=1)
        labels = [p["label"] for p in pairs]
        self.assertEqual({k: labels.count(k) for k in "UDM"}, {"U": 20, "D": 20, "M": 20})
        by_id = {i["id"]: i for i in inv}
        for p in pairs:
            a, b = by_id[p["a_id"]], by_id[p["b_id"]]
            if p["label"] in ("D", "M"):
                self.assertEqual(b["source_id"], a["id"])                       # same invoice by construction
                self.assertEqual(b["variant_kind"], p["label"])
            elif p["pair_type"] == "U_random":
                self.assertEqual((a["kind"], b["kind"]), ("original", "original")); self.assertNotEqual(a["id"], b["id"])
        self.assertEqual(sum(1 for p in pairs if p["pair_type"] == "U_hard"), round(20 * 0.25))

    def test_no_leakage_between_train_and_test(self):
        inv = self._invoices(); pairs, _ = build_pairs(inv, per_class=20, seed=1)
        by_id = {i["id"]: i for i in inv}
        for p in pairs:
            self.assertEqual(by_id[p["a_id"]]["split"], p["split"]); self.assertEqual(by_id[p["b_id"]]["split"], p["split"])
        self.assertTrue(all(c["passed"] for c in run_quality_checks(inv, pairs)))

    def test_split_follows_the_80_20_rule(self):
        pairs, _ = build_pairs(self._invoices(), per_class=20, seed=1)
        self.assertEqual(sum(p["split"] == "train" for p in pairs), 48); self.assertEqual(sum(p["split"] == "test" for p in pairs), 12)

    def test_build_is_repeatable(self):
        inv = self._invoices()
        self.assertEqual(build_pairs(inv, 20, seed=5)[0], build_pairs(inv, 20, seed=5)[0])

    def test_quality_checks_catch_problems(self):
        inv = self._invoices(); pairs, _ = build_pairs(inv, per_class=20, seed=1)
        bad = [dict(i) for i in inv]; bad[0]["invoice_number"] = ""; bad[1]["invoice_date"] = "02/30/2020"; bad[2]["total"] = 0
        failed = {c["name"] for c in run_quality_checks(bad, pairs) if not c["passed"]}
        self.assertEqual(failed, {"No missing invoice numbers", "Valid date format (YYYY-MM-DD)", "Amount is numeric and > 0"})
        leaky = [dict(p) for p in pairs]; leaky[0]["split"] = "test" if leaky[0]["split"] == "train" else "train"
        self.assertIn("No train/test leakage (pairs and source groups stay in one split)",
                      {c["name"] for c in run_quality_checks(inv, leaky) if not c["passed"]})
        self.assertIn("No duplicate pair records", {c["name"] for c in run_quality_checks(inv, pairs + pairs[:1]) if not c["passed"]})


class GroundTruthTests(unittest.TestCase):
    BASE = {"invoice_number": "123", "invoice_date": "2020-01-02", "seller": "A", "client": "B", "total": 100.0, "tax": 10.0}

    def test_edits_are_applied_to_the_ground_truth(self):
        meta = {"edits": [{"field": "total", "ratio": 1.1}, {"field": "tax", "ratio": 1.1}, {"field": "date", "new": "2020-02-01"}]}
        out = apply_edits(self.BASE, meta)
        self.assertEqual((out["total"], out["tax"], out["invoice_date"]), (110.0, 11.0, "2020-02-01"))
        self.assertEqual(out["invoice_number"], "123")

    def test_scan_copy_keeps_everything(self):
        self.assertEqual(apply_edits(self.BASE, {"edits": []}), self.BASE)

class FailureSummaryTests(unittest.TestCase):
    def test_summary_counts_reasons_most_common_first(self):
        records = [{"status": "ok", "task_id": "a"},
                   {"status": "failed", "task_id": "b", "reason": "edit: x"},
                   {"status": "failed", "task_id": "c", "reason": "verify: y"},
                   {"status": "failed", "task_id": "d", "reason": "edit: x"}]
        self.assertEqual(failure_summary(records), [("edit: x", 2, "b"), ("verify: y", 1, "c")])

    def test_no_failures_gives_empty_summary(self):
        self.assertEqual(failure_summary([{"status": "ok", "task_id": "a"}]), [])

class DatabaseTests(unittest.TestCase):
    def test_tables_roundtrip_and_constraints(self):
        inv = PairTests._invoices(20)
        for i in inv:
            i.update({"file_name": "x.jpg", "rel_path": "x.jpg", "sha256": "0", "seller": "S", "client": "C", "tax": 1.0, "edits": None})
        pairs, info = build_pairs(inv, per_class=4, seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = write_dataset(inv, pairs, {"version": "1"}, Path(tmp) / "r.db")
            write_dataset(inv, pairs, {"version": "1"}, path)                  # rebuilding is safe
            with closing(connect(path)) as con:        # a Windows file cannot be deleted while it is open
                self.assertEqual(con.execute("select count(*) from reference_invoices").fetchone()[0], len(inv))
                self.assertEqual(con.execute("select count(*) from invoice_pairs").fetchone()[0], len(pairs))
                self.assertEqual(con.execute("select value from dataset_info where key='version'").fetchone()[0], '"1"')
                with self.assertRaises(Exception):
                    con.execute("insert into invoice_pairs(a_id,b_id,label,split,group_id) values (1,2,'X','train',1)")

if __name__ == "__main__":
    unittest.main()