"""Step 8: train the Random Forest that decides Unique / Duplicate / Modified for a pair of invoices.

The model sees only the similarity features of a pair (I, V, D, A, P; optionally T), never the invoices
themselves. Rules that keep the result honest:
  * the 1,200 test pairs are never used for tuning (tuning = 5-fold cross-validation INSIDE the train pairs)
  * the folds are grouped by source invoice, so an invoice and its copies never sit in train and validation together
  * a fixed random seed, so the result can be repeated
"""
import datetime
import json
from contextlib import closing
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline

from app.ml.reference_db import connect

LABELS = ["U", "D", "M"]
FEATURE_SETS = {
    "5": ["I", "V", "D", "A", "P"],            # the five features of the project plan
    "6": ["I", "V", "D", "A", "P", "T"],       # + tax similarity (a tax-only edit is invisible to the five)
}
GRIDS = {
    "tiny": {"rf__n_estimators": [20], "rf__max_depth": [4, None]},                      # for the unit tests only
    "small": {"rf__n_estimators": [100, 300], "rf__max_depth": [8, 16, None],
              "rf__min_samples_split": [2, 5], "rf__min_samples_leaf": [1, 2],
              "rf__max_features": ["sqrt", None], "rf__class_weight": [None, "balanced"]},   # 96 combinations
    "sir": {"rf__n_estimators": [100, 200, 300, 500], "rf__max_depth": [8, 12, 16, 20, None],
            "rf__min_samples_split": [2, 5, 10], "rf__min_samples_leaf": [1, 2, 4],
            "rf__max_features": ["sqrt", "log2", None], "rf__class_weight": [None, "balanced"]},  # 1,080 combinations
}


def load_dataset(db_path):
    """All labeled pairs with their features (one row per pair)."""
    with closing(connect(db_path)) as con:
        rows = con.execute(
            "SELECT f.*, p.group_id FROM invoice_pairs_features f JOIN invoice_pairs p ON p.pair_id = f.pair_id").fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    df["pair_type_group"] = df["pair_type"].map(lambda t: "D (scan copy)" if str(t).startswith("D_") else t)
    return df


def make_pipeline(seed=42, **rf_params):
    """Median imputation (a value the OCR could not read) + Random Forest."""
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("rf", RandomForestClassifier(random_state=seed, **rf_params)),
    ])


def evaluate(model, X, y):
    pred = model.predict(X)
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=LABELS, average="macro", zero_division=0)
    pc, rc, fc, sc = precision_recall_fscore_support(y, pred, labels=LABELS, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)), "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f),
        "per_class": {l: {"precision": float(pc[i]), "recall": float(rc[i]), "f1": float(fc[i]), "support": int(sc[i])} for i, l in enumerate(LABELS)},
        "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist(),     # rows = actual, columns = predicted
    }, pred


def accuracy_by_pair_type(df_part, pred):
    d = df_part.assign(correct=(df_part["label"].to_numpy() == np.asarray(pred)))
    g = d.groupby("pair_type_group")["correct"].agg(["mean", "sum", "count"])
    return {k: {"accuracy": float(r["mean"]), "correct": int(r["sum"]), "pairs": int(r["count"])} for k, r in g.iterrows()}


def save_artifacts(out_dir, model, features, best_params, cv_table, report):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "rf_invoice_model.joblib")
    (out_dir / "best_params.json").write_text(json.dumps(best_params, indent=2), encoding="utf-8")
    (out_dir / "feature_config.json").write_text(json.dumps({
        "features": features, "labels": LABELS, "missing_values": "median imputation inside the saved pipeline",
        "trained_on_pairs": report["train_pairs"], "tested_on_pairs": report["test_pairs"],
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"), "scikit_learn": sklearn.__version__}, indent=2), encoding="utf-8")
    cv_table.to_csv(out_dir / "training_log.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def load_model(out_dir):
    out_dir = Path(out_dir)
    model = joblib.load(out_dir / "rf_invoice_model.joblib")
    config = json.loads((out_dir / "feature_config.json").read_text(encoding="utf-8"))
    return model, config


def _plots(report, features, importance, results_dir, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = np.array(report["test"]["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(LABELS); ax.set_yticks(range(3)); ax.set_yticklabels(LABELS)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Test set ({cm.sum()} pairs), accuracy {report['test']['accuracy']:.3f}")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout(); fig.savefig(Path(results_dir) / f"rf_{tag}_confusion_matrix.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    order = np.argsort(importance["permutation_mean"])
    ax.barh([features[i] for i in order], np.array(importance["permutation_mean"])[order],
            xerr=np.array(importance["permutation_std"])[order], color="#2d6cdf")
    ax.set_xlabel("F1 lost when the feature is shuffled (test set)"); ax.set_title("Which features does the forest use?")
    fig.tight_layout(); fig.savefig(Path(results_dir) / f"rf_{tag}_feature_importance.png", dpi=150); plt.close(fig)


def run_training(df, feature_set="5", grid="small", n_jobs=1, out_dir="model_artifacts", results_dir="results", seed=42, folds=5, plots=True):
    """Tune on the train pairs (grouped cross-validation), evaluate once on the test pairs, save everything."""
    features = FEATURE_SETS[feature_set]
    tag = f"{feature_set}f"
    train, test = df[df["split"] == "train"].reset_index(drop=True), df[df["split"] == "test"].reset_index(drop=True)
    Xtr, ytr, Xte, yte = train[features], train["label"], test[features], test["label"]

    search = GridSearchCV(
        make_pipeline(seed), GRIDS[grid], cv=GroupKFold(n_splits=folds),
        scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"}, refit="f1_macro", n_jobs=n_jobs, return_train_score=False)
    search.fit(Xtr, ytr, groups=train["group_id"])
    model = search.best_estimator_                       # already refitted on ALL train pairs
    best = {k.replace("rf__", ""): v for k, v in search.best_params_.items()}
    i = search.best_index_

    train_metrics, _ = evaluate(model, Xtr, ytr)
    test_metrics, pred = evaluate(model, Xte, yte)
    perm = permutation_importance(model, Xte, yte, n_repeats=10, random_state=seed, scoring="f1_macro")
    importance = {"gini": dict(zip(features, map(float, model.named_steps["rf"].feature_importances_))),
                  "permutation_mean": list(map(float, perm.importances_mean)), "permutation_std": list(map(float, perm.importances_std))}
    report = {
        "feature_set": feature_set, "features": features, "grid": grid, "grid_size": int(len(search.cv_results_["params"])), "cv_folds": folds,
        "train_pairs": int(len(train)), "test_pairs": int(len(test)), "train_groups": int(train["group_id"].nunique()),
        "best_params": best,
        "cv": {"f1_macro_mean": float(search.cv_results_["mean_test_f1_macro"][i]), "f1_macro_std": float(search.cv_results_["std_test_f1_macro"][i]),
               "accuracy_mean": float(search.cv_results_["mean_test_accuracy"][i]), "accuracy_std": float(search.cv_results_["std_test_accuracy"][i])},
        "train": train_metrics, "test": test_metrics, "test_accuracy_by_pair_type": accuracy_by_pair_type(test, pred),
        "importance": importance,
    }
    cv_table = pd.DataFrame(search.cv_results_).sort_values("rank_test_f1_macro")
    cv_table = cv_table[["rank_test_f1_macro", "mean_test_f1_macro", "std_test_f1_macro", "mean_test_accuracy", "std_test_accuracy", "params"]]
    save_artifacts(Path(out_dir) / f"rf_{tag}", model, features, best, cv_table, report)

    wrong = test.assign(predicted=pred)
    wrong = wrong[wrong["label"] != wrong["predicted"]]
    results_dir = Path(results_dir); results_dir.mkdir(exist_ok=True)
    wrong[["pair_id", "label", "predicted", "pair_type", *features]].to_csv(results_dir / f"rf_{tag}_misclassified.csv", index=False)
    if plots:
        _plots(report, features, importance, results_dir, tag)
    return report