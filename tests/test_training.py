import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from app.ml.training import (
    FEATURE_SETS, LABELS, accuracy_by_pair_type, load_dataset, load_model, make_pipeline, run_training,
)


def toy_pairs(n=300, seed=0, tax_edit_only=False):
    """Rule-based toy pairs: 3 pairs (U, D, M) per source invoice. The first 80 % of the invoices are 'train'."""
    rng = np.random.RandomState(seed)
    rows = []
    for i in range(n):
        label, group = LABELS[i % 3], i // 3
        if label == "U":
            f = dict(I=rng.uniform(.3, .7), V=rng.uniform(0, .4), D=rng.uniform(0, .3), A=rng.uniform(0, .6), P=rng.uniform(.3, .7), T=rng.uniform(0, .6))
            ptype = "U_random"
        elif label == "D":
            f = dict(I=1.0, V=rng.uniform(.85, 1), D=1.0, A=1.0, P=rng.uniform(.8, 1), T=1.0)
            ptype = "D_jpeg"
        elif tax_edit_only:                       # only the tax changed: I, V, D, A, P look exactly like a duplicate
            f = dict(I=1.0, V=rng.uniform(.85, 1), D=1.0, A=1.0, P=rng.uniform(.8, 1), T=rng.uniform(.6, .9))
            ptype = "M_tax"
        else:
            f = dict(I=1.0, V=1.0, D=1.0, A=rng.uniform(.7, .97), P=rng.uniform(.9, 1), T=1.0)
            ptype = "M_total"
        rows.append({**f, "label": label, "split": "train" if group < int(n / 3 * 0.8) else "test",
                     "pair_type": ptype, "pair_type_group": "D (scan copy)" if ptype.startswith("D_") else ptype,
                     "group_id": group, "pair_id": i + 1})
    return pd.DataFrame(rows)


class PipelineTests(unittest.TestCase):
    def test_missing_values_are_imputed(self):
        df = toy_pairs()
        X = df[FEATURE_SETS["5"]].copy()
        X.iloc[0, 0] = np.nan
        model = make_pipeline(n_estimators=20, max_depth=4).fit(X, df["label"])
        row = pd.DataFrame([[np.nan, 1.0, 1.0, 1.0, 0.9]], columns=FEATURE_SETS["5"])
        self.assertIn(model.predict(row)[0], LABELS)
        self.assertAlmostEqual(float(model.predict_proba(row).sum()), 1.0)

    def test_group_folds_never_split_a_source_invoice(self):
        df = toy_pairs()
        for tr, va in GroupKFold(5).split(df, df["label"], df["group_id"]):
            self.assertFalse(set(df.iloc[tr]["group_id"]) & set(df.iloc[va]["group_id"]))


class DatabaseTests(unittest.TestCase):
    def test_load_dataset_joins_the_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.db"
            con = sqlite3.connect(path)
            con.executescript("""
                CREATE TABLE invoice_pairs (pair_id INTEGER PRIMARY KEY, group_id INTEGER);
                CREATE TABLE invoice_pairs_features (pair_id INTEGER, I REAL, V REAL, D REAL, A REAL, P REAL, T REAL,
                                                     label TEXT, split TEXT, pair_type TEXT, n_missing INTEGER);
                INSERT INTO invoice_pairs VALUES (1, 10), (2, 11);
                INSERT INTO invoice_pairs_features VALUES (1, 1,1,1,1,.9,1, 'D','train','D_jpeg+blur',0), (2, .5,.1,.1,.3,.5,.3, 'U','test','U_random',0);
            """)
            con.commit(); con.close()
            df = load_dataset(path)
        self.assertEqual(sorted(df["group_id"]), [10, 11])
        self.assertEqual(set(df["pair_type_group"]), {"D (scan copy)", "U_random"})


class TrainingTests(unittest.TestCase):
    def test_training_saves_a_model_that_reloads_and_predicts_the_same(self):
        df = toy_pairs()
        with tempfile.TemporaryDirectory() as tmp:
            report = run_training(df, "5", "tiny", 1, Path(tmp) / "m", Path(tmp) / "r", plots=False)
            model, config = load_model(Path(tmp) / "m" / "rf_5f")
            test = df[df["split"] == "test"]
            self.assertEqual(list(model.predict(test[config["features"]])), list(make_pipeline_predict(report, df)))
            self.assertEqual(config["features"], FEATURE_SETS["5"])
            for name in ("best_params.json", "feature_config.json", "training_log.csv", "metrics.json", "rf_invoice_model.joblib"):
                self.assertTrue((Path(tmp) / "m" / "rf_5f" / name).exists(), name)
        self.assertGreater(report["test"]["accuracy"], 0.9)
        self.assertEqual(report["train_pairs"] + report["test_pairs"], len(df))
        self.assertEqual(report["train_groups"], 80)

    def test_test_pairs_never_share_a_source_invoice_with_train_pairs(self):
        df = toy_pairs()
        self.assertFalse(set(df[df.split == "train"].group_id) & set(df[df.split == "test"].group_id))

    def test_five_features_cannot_see_a_tax_only_change_but_six_can(self):
        df = toy_pairs(n=450, tax_edit_only=True)
        with tempfile.TemporaryDirectory() as tmp:
            r5 = run_training(df, "5", "tiny", 1, Path(tmp) / "m", Path(tmp) / "r", plots=False)
            r6 = run_training(df, "6", "tiny", 1, Path(tmp) / "m", Path(tmp) / "r", plots=False)
        self.assertLess(r5["test"]["accuracy"], 0.8)                 # D and M look identical: about a coin flip on those two classes
        self.assertGreater(r6["test"]["accuracy"], 0.95)
        self.assertGreater(r6["test_accuracy_by_pair_type"]["M_tax"]["accuracy"], 0.9)

    def test_accuracy_by_pair_type(self):
        part = pd.DataFrame({"label": ["D", "D", "M"], "pair_type_group": ["D (scan copy)", "D (scan copy)", "M_tax"]})
        out = accuracy_by_pair_type(part, ["D", "U", "M"])
        self.assertEqual(out["D (scan copy)"], {"accuracy": 0.5, "correct": 1, "pairs": 2})
        self.assertEqual(out["M_tax"]["accuracy"], 1.0)


def make_pipeline_predict(report, df):
    """Re-train with the saved best parameters and predict the test pairs (same seed -> same forest)."""
    train, test = df[df.split == "train"], df[df.split == "test"]
    model = make_pipeline(**report["best_params"]).fit(train[FEATURE_SETS["5"]], train["label"])
    return model.predict(test[FEATURE_SETS["5"]])


if __name__ == "__main__":
    unittest.main()