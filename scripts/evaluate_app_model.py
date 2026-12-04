"""
Evaluate the anomaly model that the APP actually uses (total, tax, tax ratio).

Run from the project root, after build_features_and_split.py:
    python -m scripts.evaluate_app_model

The model is fitted on train.csv only, then tested on test.csv plus
synthetic anomalies (tampered copies of normal test invoices).
Output: results/app_model_evaluation.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from app.modules.anomaly_detection import BAND_MARGIN, CONTAMINATION, _features

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "results" / "app_model_evaluation.json"

REPEATS = 10
PER_TYPE = 15
TYPES = ["total_inflated", "total_reduced", "tax_wrong", "magnitude_spike"]


def tamper(total, tax, kind, rng):
    if kind == "total_inflated":
        return total * rng.uniform(3, 10), tax
    if kind == "total_reduced":
        return total * rng.uniform(0.2, 0.7), tax
    if kind == "tax_wrong":
        return total, total * rng.uniform(0.2, 0.4)
    k = rng.uniform(30, 100)                      # magnitude_spike
    return total * k, tax * k


def scores(y, pred):
    tp = int(((y == 1) & pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return p, r, f1, fpr


def clean_pairs(df):
    df = df.dropna(subset=["total", "tax"])
    df = df[(df["total"] > 0) & (df["tax"] > 0)]
    return list(zip(df["total"].astype(float), df["tax"].astype(float)))


def main():
    train = clean_pairs(pd.read_csv(DATA / "train.csv"))
    test = clean_pairs(pd.read_csv(DATA / "test.csv"))
    print(f"train invoices: {len(train)} | test invoices: {len(test)}")

    X = np.array([_features(t, x) for t, x in train])
    lo = float(X[:, 2].min() - BAND_MARGIN)
    hi = float(X[:, 2].max() + BAND_MARGIN)
    forest = IsolationForest(n_estimators=300, contamination=CONTAMINATION,
                             random_state=42).fit(X)
    old_forest = IsolationForest(n_estimators=200, contamination="auto",
                                 random_state=42).fit(np.log1p([[t] for t, _ in train]))

    def old_model(pairs):
        return old_forest.predict(np.log1p([[t] for t, _ in pairs])) == -1

    def rule(pairs):
        ratio = np.array([x / t for t, x in pairs])
        return (ratio < lo) | (ratio > hi)

    def iforest(pairs):
        return forest.predict(np.array([_features(t, x) for t, x in pairs])) == -1

    methods = {
        "A. Old app model (IForest on log total only)": old_model,
        "B. Tax-ratio rule only": rule,
        "C. IForest on total, tax, tax ratio": iforest,
        "D. App model = rule + IForest": lambda p: rule(p) | iforest(p),
    }
    res = {m: {"p": [], "r": [], "f1": [], "fpr": [], "type": {t: [] for t in TYPES}}
           for m in methods}

    for seed in range(REPEATS):
        rng = np.random.default_rng(seed)
        synth, kinds = [], []
        for kind in TYPES:
            for i in rng.choice(len(test), PER_TYPE, replace=False):
                synth.append(tamper(test[i][0], test[i][1], kind, rng))
                kinds.append(kind)
        kinds = np.array(kinds)
        pairs = test + synth
        y = np.r_[np.zeros(len(test), int), np.ones(len(synth), int)]
        for name, fn in methods.items():
            pred = np.asarray(fn(pairs))
            p, r, f1, fpr = scores(y, pred)
            s = res[name]
            s["p"].append(p); s["r"].append(r); s["f1"].append(f1); s["fpr"].append(fpr)
            sp = pred[len(test):]
            for t in TYPES:
                s["type"][t].append(float(sp[kinds == t].mean()))

    report = {
        "note": "Unsupervised model; test anomalies are SYNTHETIC tampered copies of normal test invoices.",
        "train_invoices": len(train), "test_normal_invoices": len(test),
        "synthetic_anomalies_per_draw": PER_TYPE * len(TYPES),
        "draws": REPEATS, "anomaly_types": TYPES,
        "tax_ratio_band": [round(lo, 4), round(hi, 4)],
        "results": {m: {"precision": round(float(np.mean(s["p"])), 3),
                        "recall": round(float(np.mean(s["r"])), 3),
                        "f1": round(float(np.mean(s["f1"])), 3),
                        "false_alarm_rate": round(float(np.mean(s["fpr"])), 3),
                        "recall_by_type": {t: round(float(np.mean(v)), 2) for t, v in s["type"].items()}}
                    for m, s in res.items()},
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n{'Method':48s} {'Prec':>6s} {'Recall':>7s} {'F1':>6s} {'FalseAlarm':>11s}")
    for m, s in report["results"].items():
        print(f"{m:48s} {s['precision']:6.3f} {s['recall']:7.3f} {s['f1']:6.3f} {s['false_alarm_rate']:11.3f}")
    print("\nRecall by anomaly type:")
    print(f"{'Method':48s} " + " ".join(f"{t[:12]:>12s}" for t in TYPES))
    for m, s in report["results"].items():
        print(f"{m:48s} " + " ".join(f"{s['recall_by_type'][t]:12.2f}" for t in TYPES))
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()