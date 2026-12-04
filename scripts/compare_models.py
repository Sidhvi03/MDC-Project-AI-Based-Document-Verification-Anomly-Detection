"""Step 9: compare Weighted Similarity, Random Forest and Hybrid on the same held-out test pairs, and pick one.

    python scripts/compare_models.py
Needs the Step 7 feature table and the Step 8 models (their best parameters are re-used).
Writes to results/: evaluation_report.csv, model_comparison.json, per_type_accuracy.csv, ablation.csv, cm_plots.png
and to model_artifacts/: selected_model.joblib + selected_model.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import BASE_DIR, REFERENCE_DB_PATH  # noqa: E402

DEFAULT_PARAMS = {"n_estimators": 300, "max_depth": 8, "max_features": "sqrt", "min_samples_leaf": 1, "min_samples_split": 2}


def load_rf_params(artifacts):
    params = {}
    for fs in ("5", "6"):
        path = artifacts / f"rf_{fs}f" / "best_params.json"
        if path.exists():
            params[fs] = json.loads(path.read_text(encoding="utf-8"))
        else:
            print(f"(no {path.relative_to(BASE_DIR)}: using default forest settings for the {fs}-feature models; run scripts/train_random_forest.py first)")
            params[fs] = dict(DEFAULT_PARAMS)
    return params


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(REFERENCE_DB_PATH.relative_to(BASE_DIR)))
    ap.add_argument("--artifacts", default="model_artifacts")
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()

    import joblib
    import pandas as pd
    from app.ml.comparison import run_comparison
    from app.ml.training import FEATURE_SETS, LABELS, load_dataset

    db_path = (BASE_DIR / args.db).resolve()
    artifacts = BASE_DIR / args.artifacts
    if not db_path.exists():
        print("Dataset not found. Run the Step 6 and Step 7 scripts first."); sys.exit(1)
    df = load_dataset(db_path)
    print(f"pairs: {len(df)} (train {int((df.split == 'train').sum())} / test {int((df.split == 'test').sum())})")
    started = time.time()
    result, fitted = run_comparison(df, load_rf_params(artifacts), bootstrap=args.bootstrap)
    print(f"comparison took {(time.time() - started) / 60:.1f} min\n")

    rows = result["models"]
    out = BASE_DIR / "results"; out.mkdir(exist_ok=True)
    report = pd.DataFrame([{
        "id": r["id"], "model": r["name"], "features": r["features"], "cv_f1_macro": round(r["cv_f1_macro"], 4), "cv_accuracy": round(r["cv_accuracy"], 4),
        "test_accuracy": round(r["test_accuracy"], 4), "accuracy_ci_low": round(r["ci95"]["accuracy"][0], 4), "accuracy_ci_high": round(r["ci95"]["accuracy"][1], 4),
        "test_precision_macro": round(r["test_precision_macro"], 4), "test_recall_macro": round(r["test_recall_macro"], 4), "test_f1_macro": round(r["test_f1_macro"], 4)} for r in rows])
    report.to_csv(out / "evaluation_report.csv", index=False)
    types = sorted({t for r in rows for t in r["by_pair_type"]})
    per_type = pd.DataFrame({r["id"]: {t: r["by_pair_type"].get(t, {}).get("accuracy") for t in types} for r in rows}).round(3)
    per_type.to_csv(out / "per_type_accuracy.csv")
    abl = pd.DataFrame(result["ablation"]).drop(columns="features").round(4)
    abl.to_csv(out / "ablation.csv", index=False)
    (out / "model_comparison.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")

    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        fig, axes = plt.subplots(2, 4, figsize=(15, 7.2))
        for ax, r in zip(axes.ravel(), rows):
            cm = np.array(r["confusion_matrix"]); ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(3)); ax.set_xticklabels(LABELS); ax.set_yticks(range(3)); ax.set_yticklabels(LABELS)
            ax.set_title(f"{r['id']}  acc {r['test_accuracy']:.3f}", fontsize=10); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            for i in range(3):
                for j in range(3):
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=8)
        fig.suptitle("Confusion matrices on the test pairs"); fig.tight_layout(); fig.savefig(out / "cm_plots.png", dpi=140); plt.close(fig)
    except Exception as exc:
        print(f"(chart skipped: {exc})")

    print("MODEL COMPARISON  (cross-validation on the train pairs | final numbers on the unseen test pairs)")
    print(f"{'id':4s} {'features':8s} {'CV F1':>7s} {'test acc':>9s} {'95% interval':>15s} {'prec':>6s} {'recall':>7s} {'F1':>6s}   model")
    for r in rows:
        lo, hi = r["ci95"]["accuracy"]
        print(f"{r['id']:4s} {r['features'] + ' feat':8s} {r['cv_f1_macro']:7.3f} {r['test_accuracy']:9.3f} {f'[{lo:.3f}-{hi:.3f}]':>15s} {r['test_precision_macro']:6.3f} {r['test_recall_macro']:7.3f} {r['test_f1_macro']:6.3f}   {r['name']}")
    print("\nTEST ACCURACY BY PAIR TYPE"); print(per_type.to_string())
    print("\nABLATION (Random Forest with the six features, one feature taken away)"); print(abl.to_string(index=False))
    sel = result["selected"]
    print(f"\nSELECTED: {sel['id']}  {sel['name']}\n  features: {sel['features']}\n  why: {sel['reason']}")
    artifacts.mkdir(exist_ok=True)
    joblib.dump(fitted[sel["id"]], artifacts / "selected_model.joblib")
    (artifacts / "selected_model.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    print(f"\nSaved the selected model to {args.artifacts}/selected_model.joblib")


if __name__ == "__main__":
    main()