import tempfile
import unittest

import numpy as np
import pandas as pd

from app.ml.comparison import (
    PLAN_WEIGHTS, HybridModel, RandomForestModel, TunedWeightedSimilarity, WeightedSimilarity, _macro_f1_grid,
    bootstrap_ci, cross_validated_predictions, run_comparison, ws_labels, ws_score,
)
from app.ml.training import FEATURE_SETS, LABELS

RF = {"n_estimators": 20, "max_depth": 4}


def toy_pairs(n=450, seed=0, tax_edit_only=False):
    """Three pairs (U, D, M) per source invoice; the first 80 % of the invoices are 'train'."""
    rng = np.random.RandomState(seed)
    rows = []
    for i in range(n):
        label, group = LABELS[i % 3], i // 3
        if label == "U":
            f = dict(I=rng.uniform(.3, .7), V=rng.uniform(0, .4), D=rng.uniform(0, .3), A=rng.uniform(0, .6), P=rng.uniform(.3, .7), T=rng.uniform(0, .6)); t = "U_random"
        elif label == "D":
            f = dict(I=1.0, V=rng.uniform(.85, 1), D=1.0, A=1.0, P=rng.uniform(.8, 1), T=1.0); t = "D_jpeg"
        elif tax_edit_only:
            f = dict(I=1.0, V=rng.uniform(.85, 1), D=1.0, A=1.0, P=rng.uniform(.8, 1), T=rng.uniform(.6, .9)); t = "M_tax"
        else:
            f = dict(I=1.0, V=1.0, D=1.0, A=rng.uniform(.7, .97), P=rng.uniform(.9, 1), T=1.0); t = "M_total"
        rows.append({**f, "D_exact": float(f["D"] == 1.0), "A_exact": float(f["A"] == 1.0), "label": label,
                     "split": "train" if group < int(n / 3 * 0.8) else "test", "pair_type": t,
                     "pair_type_group": "D (scan copy)" if t.startswith("D_") else t, "group_id": group, "pair_id": i + 1})
    return pd.DataFrame(rows)


def one(**k):
    return pd.DataFrame([{"I": 1.0, "V": 1.0, "D": 1.0, "A": 1.0, "P": 0.0, "D_exact": 1.0, "A_exact": 1.0, **k}])


class WeightedScoreTests(unittest.TestCase):
    def test_four_exact_features_sit_exactly_on_the_duplicate_line(self):
        s = ws_score(one(), PLAN_WEIGHTS)
        self.assertEqual(s[0], 0.9); self.assertEqual(ws_labels(s, 0.9, 0.7)[0], "D")

    def test_missing_feature_is_left_out_and_weights_rescaled(self):
        self.assertAlmostEqual(ws_score(one(D=np.nan), PLAN_WEIGHTS)[0], 0.75 / 0.85, places=5)
        self.assertTrue(np.isnan(ws_score(pd.DataFrame([dict.fromkeys(PLAN_WEIGHTS, np.nan)]), PLAN_WEIGHTS)[0]))

    def test_the_plan_formula_calls_the_50000_vs_55000_example_a_duplicate_but_the_exact_version_does_not(self):
        pair = one(A=0.909, P=0.99, A_exact=0.0)
        self.assertEqual(WeightedSimilarity("plan").predict(pair)[0], "D")        # S = 0.98
        self.assertEqual(WeightedSimilarity("step5").predict(pair)[0], "M")       # S = 0.80

    def test_unique_pair_is_unique(self):
        pair = one(I=0.5, V=0.1, D=0.0, A=0.3, P=0.4, D_exact=0.0, A_exact=0.0)
        self.assertEqual(WeightedSimilarity("plan").predict(pair)[0], "U")


class TunedAndHybridTests(unittest.TestCase):
    def test_threshold_search_finds_a_perfect_split(self):
        scores = np.array([0.1, 0.2, 0.5, 0.55, 0.95, 0.99])
        y = np.array(["U", "U", "M", "M", "D", "D"])
        f, a, b = _macro_f1_grid(scores, y, np.array([0.3, 0.7]))
        self.assertEqual((f, a, b), (1.0, 1, 2))

    def test_tuned_weights_sum_to_one_and_thresholds_are_ordered(self):
        df = toy_pairs(); train, test = df[df.split == "train"], df[df.split == "test"]
        m = TunedWeightedSimilarity(FEATURE_SETS["5"], n_candidates=200).fit(train)
        self.assertAlmostEqual(sum(m.weights.values()), 1.0); self.assertLess(m.t_mod, m.t_dup)
        self.assertGreater((m.predict(test) == test["label"]).mean(), 0.8)

    def test_hybrid_learns_the_toy_problem(self):
        df = toy_pairs(); train, test = df[df.split == "train"], df[df.split == "test"]
        m = HybridModel(FEATURE_SETS["5"], RF).fit(train)
        self.assertGreater((m.predict(test) == test["label"]).mean(), 0.9)


class EvaluationTests(unittest.TestCase):
    def test_out_of_fold_predictions_cover_every_train_pair(self):
        train = toy_pairs()[lambda d: d.split == "train"].reset_index(drop=True)
        pred = cross_validated_predictions(lambda: RandomForestModel(FEATURE_SETS["5"], RF), train)
        self.assertEqual(len(pred), len(train)); self.assertTrue(all(p in LABELS for p in pred))

    def test_bootstrap_interval(self):
        y = np.array(list("UDM") * 20); groups = np.repeat(np.arange(20), 3)
        self.assertEqual(bootstrap_ci(y, y, groups, 50)["accuracy"], [1.0, 1.0])
        bad = y.copy(); bad[::7] = "U"
        ci = bootstrap_ci(y, bad, groups, 200)["accuracy"]
        self.assertLessEqual(ci[0], (y == bad).mean()); self.assertGreaterEqual(ci[1], (y == bad).mean())

    def test_full_comparison_on_toy_data_with_a_tax_only_edit(self):
        df = toy_pairs(tax_edit_only=True)
        result, fitted = run_comparison(df, {"5": RF, "6": RF}, bootstrap=30)
        by_id = {r["id"]: r for r in result["models"]}
        self.assertEqual(set(by_id), {"M1", "M1b", "M1c", "M2", "M3", "M1d", "M2t", "M3t"})
        self.assertGreater(by_id["M2t"]["test_accuracy"], by_id["M2"]["test_accuracy"] + 0.1)      # tax feature matters
        self.assertEqual(len(result["ablation"]), 8)
        self.assertIn(result["selected"]["id"], by_id); self.assertIn(result["selected"]["id"], fitted)
        self.assertIn("T", result["selected"]["features"])                                          # the model that can see tax is chosen
        abl = {a["variant"]: a for a in result["ablation"]}
        self.assertGreater(abl["all six features"]["M_tax"], 0.9)
        self.assertLess(abl["without T"]["M_tax"], 0.8)             # without the tax feature a tax-only edit looks like a duplicate


if __name__ == "__main__":
    unittest.main()