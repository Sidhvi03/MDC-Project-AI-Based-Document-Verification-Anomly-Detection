"""Step 8: train and tune the Random Forest on the labeled pairs, then test it once on the held-out pairs.

    python scripts/train_random_forest.py                      # the five features of the plan + the 6-feature version
    python scripts/train_random_forest.py --features 5 --grid sir   # the full grid of the plan (slow)
Files written:  model_artifacts/rf_5f/ and rf_6f/ (model, best_params.json, feature_config.json, training_log.csv, metrics.json)
                results/rf_*_confusion_matrix.png, rf_*_feature_importance.png, rf_*_misclassified.csv
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import BASE_DIR, REFERENCE_DB_PATH  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(REFERENCE_DB_PATH.relative_to(BASE_DIR)))
    ap.add_argument("--features", choices=["5", "6", "all"], default="all")
    ap.add_argument("--grid", choices=["small", "sir", "tiny"], default="small")
    ap.add_argument("--n-jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out-dir", default="model_artifacts")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from app.ml.training import FEATURE_SETS, GRIDS, LABELS, load_dataset, run_training
    db_path = (BASE_DIR / args.db).resolve()
    if not db_path.exists():
        print("Dataset not found. Run the Step 6 and Step 7 scripts first."); sys.exit(1)
    df = load_dataset(db_path)
    if df.empty:
        print("No feature rows. Run scripts/build_pair_features.py first."); sys.exit(1)
    print(f"pairs: {len(df)}  (train {int((df.split == 'train').sum())} / test {int((df.split == 'test').sum())})   labels: {df.label.value_counts().to_dict()}")

    for fs in (["5", "6"] if args.features == "all" else [args.features]):
        size = 1
        for v in GRIDS[args.grid].values():
            size *= len(v)
        print(f"\n=== Random Forest with {len(FEATURE_SETS[fs])} features {FEATURE_SETS[fs]} | grid '{args.grid}' = {size} combinations x 5 folds")
        started = time.time()
        r = run_training(df, fs, args.grid, args.n_jobs, BASE_DIR / args.out_dir, BASE_DIR / "results", args.seed)
        print(f"  tuning + training took {(time.time() - started) / 60:.1f} min on {r['train_pairs']} train pairs ({r['train_groups']} source invoices)")
        print(f"  best parameters : {r['best_params']}")
        print(f"  5-fold CV (train only): F1 {r['cv']['f1_macro_mean']:.3f} +/- {r['cv']['f1_macro_std']:.3f} | accuracy {r['cv']['accuracy_mean']:.3f} +/- {r['cv']['accuracy_std']:.3f}")
        t, tr = r["test"], r["train"]
        print(f"  TEST ({r['test_pairs']} unseen pairs): accuracy {t['accuracy']:.3f} | precision(macro) {t['precision_macro']:.3f} | recall(macro) {t['recall_macro']:.3f} | F1(macro) {t['f1_macro']:.3f}")
        print(f"  (on the TRAIN pairs accuracy is {tr['accuracy']:.3f}; a big gap to the test accuracy would mean overfitting)")
        print("  per class on test:  " + "   ".join(f"{l}: P {t['per_class'][l]['precision']:.3f} R {t['per_class'][l]['recall']:.3f} F1 {t['per_class'][l]['f1']:.3f}" for l in LABELS))
        cm = t["confusion_matrix"]
        print("  confusion matrix (rows = actual, columns = predicted)\n            Pred U  Pred D  Pred M")
        for l, row in zip(LABELS, cm):
            print(f"    Actual {l}  {row[0]:6d}  {row[1]:6d}  {row[2]:6d}")
        print("  test accuracy by pair type:")
        for k, v in sorted(r["test_accuracy_by_pair_type"].items()):
            print(f"    {k:15s} {v['correct']:4d}/{v['pairs']:<4d} = {v['accuracy']:.3f}")
        imp = r["importance"]
        print("  feature importance on test (F1 lost when shuffled):  " + "  ".join(f"{f}={m:.3f}" for f, m in zip(r["features"], imp["permutation_mean"])))
    print(f"\nSaved under {args.out_dir}/ and results/")


if __name__ == "__main__":
    main()