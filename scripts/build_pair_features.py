"""Step 7b: build the pairwise feature table (fast) and the feature statistics.

Reads the reference dataset (SQLite) + data/features/image_features.jsonl and writes two tables into the
same database:  invoice_features (what was read from each image)  and  invoice_pairs_features (I, V, D, A, P + label).

    python scripts/build_pair_features.py
Smoke test:
    python scripts/build_pair_features.py --db data/reference_test.db --features-dir data/features_test
"""
import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import BASE_DIR, REFERENCE_DB_PATH  # noqa: E402
from app.ml.features import EXTRA_FEATURES, FEATURES, pair_features  # noqa: E402
from app.ml.reference_db import connect  # noqa: E402
from app.modules.fingerprint import normalize_seller  # noqa: E402

SCHEMA = """
DROP TABLE IF EXISTS invoice_pairs_features;
DROP TABLE IF EXISTS invoice_features;
CREATE TABLE invoice_features (
    reference_id INTEGER PRIMARY KEY REFERENCES reference_invoices(id),
    sha256 TEXT, ok INTEGER, quality_problems TEXT, corrections TEXT, ocr_mean_conf REAL,
    invoice_no TEXT, invoice_date TEXT, seller TEXT, total REAL, net_total REAL, tax_amount REAL,
    conf_invoice_no REAL, conf_invoice_date REAL, conf_seller REAL, conf_total REAL,
    fp_I TEXT, fp_V TEXT, fp_D TEXT, fp_A REAL, fp_P TEXT, fp_id TEXT
);
CREATE TABLE invoice_pairs_features (
    pair_id INTEGER PRIMARY KEY REFERENCES invoice_pairs(pair_id),
    I REAL, V REAL, D REAL, A REAL, P REAL,
    I_exact REAL, D_exact REAL, A_exact REAL, T REAL, T_exact REAL,
    n_missing INTEGER NOT NULL,
    label TEXT NOT NULL CHECK (label IN ('U','D','M')),
    split TEXT NOT NULL, pair_type TEXT
);
"""


def extraction_accuracy(originals, records):
    """How well does the OCR pipeline read the ORIGINAL invoices, compared with the annotation?"""
    n = {"invoice_no": 0, "invoice_date": 0, "seller": 0, "total": 0}
    hit = dict.fromkeys(n, 0)
    for inv in originals:
        rec = records.get(inv["sha256"])
        if not rec or not rec["ok"]:
            continue
        f = rec["fields"]
        for key in n:
            n[key] += 1
        hit["invoice_no"] += (f.get("invoice_no") or "") == inv["invoice_number"]
        hit["invoice_date"] += (f.get("invoice_date") or "") == inv["invoice_date"]
        hit["seller"] += normalize_seller(f.get("seller")) == normalize_seller(inv["seller"])
        # the annotation's total is sometimes the net and sometimes the gross amount, so either one counts
        truth = inv["total"]
        hit["total"] += any(f.get(k) is not None and abs(f[k] - truth) < 0.005 for k in ("total", "net_total"))
    return {k: {"correct": hit[k], "of": n[k], "percent": round(100 * hit[k] / n[k], 2) if n[k] else None} for k in n}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=str(REFERENCE_DB_PATH.relative_to(BASE_DIR)))
    ap.add_argument("--features-dir", default="data/features")
    args = ap.parse_args()
    import pandas as pd

    db_path = (BASE_DIR / args.db).resolve()
    log_path = (BASE_DIR / args.features_dir).resolve() / "image_features.jsonl"
    if not db_path.exists() or not log_path.exists():
        print("Run scripts/build_reference_dataset.py and scripts/extract_image_features.py first."); sys.exit(1)

    records = {}
    for line in log_path.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line); records[rec["sha256"]] = rec
    with closing(connect(db_path)) as con:
        invoices = {r["id"]: dict(r) for r in con.execute("SELECT * FROM reference_invoices")}
        pairs = [dict(r) for r in con.execute("SELECT * FROM invoice_pairs ORDER BY pair_id")]

    rows, skipped = [], 0
    for p in pairs:
        ra, rb = records.get(invoices[p["a_id"]]["sha256"]), records.get(invoices[p["b_id"]]["sha256"])
        if not ra or not rb or not ra["ok"] or not rb["ok"]:
            skipped += 1
            continue
        feats = pair_features(ra["fingerprint"], rb["fingerprint"])
        rows.append({"pair_id": p["pair_id"], **feats, "n_missing": sum(feats[k] is None for k in FEATURES),
                     "label": p["label"], "split": p["split"], "pair_type": p["pair_type"]})

    feature_rows = []
    for inv_id, inv in invoices.items():
        rec = records.get(inv["sha256"])
        if not rec:
            continue
        fp, f, c = rec.get("fingerprint") or {}, rec.get("fields") or {}, rec.get("confidence") or {}
        feature_rows.append((inv_id, inv["sha256"], int(rec["ok"]), json.dumps(rec.get("quality_problems", [])), json.dumps(rec.get("applied", [])),
                             rec.get("ocr_mean_conf"), f.get("invoice_no"), f.get("invoice_date"), f.get("seller"), f.get("total"),
                             f.get("net_total"), f.get("tax_amount"), c.get("invoice_no"), c.get("invoice_date"), c.get("seller"), c.get("total"),
                             fp.get("I"), fp.get("V"), fp.get("D"), fp.get("A"), fp.get("P"), fp.get("id")))
    with closing(connect(db_path)) as con, con:
        con.executescript(SCHEMA)
        con.executemany("INSERT INTO invoice_features VALUES (" + ",".join("?" * 22) + ")", feature_rows)
        cols = ["pair_id", *FEATURES, *EXTRA_FEATURES, "n_missing", "label", "split", "pair_type"]
        con.executemany(f"INSERT INTO invoice_pairs_features ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                        [tuple(r[c] for c in cols) for r in rows])

    df = pd.DataFrame(rows)
    df["pair_type_group"] = df["pair_type"].map(lambda t: "D (scan copy)" if t.startswith("D_") else t)
    out = BASE_DIR / "results"; out.mkdir(exist_ok=True)
    stats = df[list(FEATURES)].agg(["mean", "std", "min", "max"]).T.round(3)
    per_class = df.groupby("label")[[*FEATURES, "T"]].mean().round(3).reindex(["U", "D", "M"])
    per_type = df.groupby("pair_type_group")[[*FEATURES, "T"]].mean().round(3)
    stats.to_csv(out / "feature_statistics.csv"); per_class.to_csv(out / "feature_mean_per_class.csv")
    originals = [i for i in invoices.values() if i["kind"] == "original"]
    accuracy = extraction_accuracy(originals, records)

    checks = []
    in_range = all(df[k].dropna().between(0, 1).all() for k in (*FEATURES, "T"))
    checks.append(("All features are within [0, 1]", in_range, ""))
    checks.append(("Every pair has a feature row", skipped == 0, f"{skipped} pairs skipped (image not processed or failed)"))
    miss = int((df["n_missing"] > 0).sum())
    checks.append(("Pairs with a missing feature are rare (< 2%)", miss <= 0.02 * len(df), f"{miss} of {len(df)} pairs"))
    counts = df["label"].value_counts()
    checks.append(("Classes still balanced", (counts.max() - counts.min()) <= 0.03 * len(df), {k: int(v) for k, v in counts.items()}))
    checks.append(("Train/test split kept", set(df["split"]) <= {"train", "test"}, {k: int(v) for k, v in df["split"].value_counts().items()}))

    summary = {"pairs": len(df), "skipped_pairs": skipped, "pairs_with_missing_feature": miss, "feature_statistics": stats.to_dict("index"),
               "mean_per_class": per_class.to_dict("index"), "mean_per_pair_type": per_type.to_dict("index"), "extraction_accuracy_on_originals": accuracy,
               "checks": [{"name": n, "passed": bool(ok), "detail": str(d)} for n, ok, d in checks]}
    (out / "feature_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        corr = df[list(FEATURES)].corr()
        fig, ax = plt.subplots(figsize=(5, 4.4))
        im = ax.imshow(corr.values, cmap="Blues", vmin=-1, vmax=1)
        ax.set_xticks(range(5)); ax.set_xticklabels(FEATURES); ax.set_yticks(range(5)); ax.set_yticklabels(FEATURES)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8)
        fig.colorbar(im); ax.set_title("Feature correlation"); fig.tight_layout(); fig.savefig(out / "feature_correlation.png", dpi=150); plt.close(fig)
        fig, axes = plt.subplots(1, 5, figsize=(14, 3.4))
        for ax, k in zip(axes, FEATURES):
            ax.boxplot([df.loc[df.label == lab, k].dropna() for lab in "UDM"], tick_labels=["U", "D", "M"]); ax.set_title(k); ax.set_ylim(-0.05, 1.05)
        fig.suptitle("Feature values per class (U unique, D duplicate, M modified)"); fig.tight_layout(); fig.savefig(out / "feature_by_class.png", dpi=150); plt.close(fig)
    except Exception as exc:
        print(f"(charts skipped: {exc})")

    print(f"\nPAIR FEATURES  ->  {db_path}   ({len(df)} pairs)")
    print("\nFeature statistics (all pairs)"); print(stats.to_string())
    print("\nMean of each feature per class (T = tax similarity, an extra feature)"); print(per_class.to_string())
    print("\nMean per pair type: which features can tell the type apart?"); print(per_type.to_string())
    print("\nHow well the OCR pipeline reads the ORIGINAL invoices (vs. annotation)")
    for k, v in accuracy.items():
        print(f"  {k:13s} {v['correct']}/{v['of']}  ({v['percent']}%)")
    print("\nCHECKS")
    for n, ok, d in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {n}  {d}")
    if not all(ok for _, ok, _ in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()