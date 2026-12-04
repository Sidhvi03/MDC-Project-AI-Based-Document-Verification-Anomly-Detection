"""Step 6b: build the reference dataset (SQLite) from the annotations + the generated variants.

Fast and repeatable (needs no OCR). Run after scripts/generate_variants.py:
    python scripts/build_reference_dataset.py --per-class 2000
Smoke test:
    python scripts/build_reference_dataset.py --per-class 12 --synthetic-dir data/synthetic_test --db data/reference_test.db
"""
import argparse
import datetime
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import BASE_DIR, REFERENCE_DB_PATH, SYNTHETIC_DIR  # noqa: E402
from app.ml.pairs import build_pairs, run_quality_checks  # noqa: E402
from app.ml.reference_data import apply_edits, failure_summary, load_labeled_invoices  # noqa: E402
from app.ml.reference_db import write_dataset  # noqa: E402


def _rel(path):
    try:
        return Path(path).resolve().relative_to(BASE_DIR).as_posix()
    except ValueError:
        return str(path)


def _file_sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=2000, help="pairs per class (U, D, M each)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--synthetic-dir", default=str(SYNTHETIC_DIR.relative_to(BASE_DIR)))
    ap.add_argument("--db", default=str(REFERENCE_DB_PATH.relative_to(BASE_DIR)))
    args = ap.parse_args()
    syn_dir, db_path = (BASE_DIR / args.synthetic_dir).resolve(), (BASE_DIR / args.db).resolve()

    # 1) originals ------------------------------------------------------------------
    originals = load_labeled_invoices()
    log_path = syn_dir / "variants.jsonl"
    latest = {}                                     # a retried task appears twice in the log: the last line wins
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line); latest[rec["task_id"]] = rec
    records = list(latest.values())
    bases_file = syn_dir / "bases.json"
    if bases_file.exists():                         # the generator may have used only a subset (smoke test)
        wanted = set(json.loads(bases_file.read_text(encoding="utf-8")))
        originals = [o for o in originals if o["file_name"] in wanted]
    invoices, by_file = [], {}
    for n, o in enumerate(originals, start=1):
        row = {"id": n, "kind": "original", "file_name": o["file_name"], "rel_path": _rel(o["path"]),
               "sha256": _file_sha(o["path"]), "split": o["split"], "source_id": None, "variant_kind": None,
               "variant_type": None, "edits": None, **{k: o[k] for k in ("invoice_number", "invoice_date", "seller", "client", "total", "tax")}}
        invoices.append(row); by_file[o["file_name"]] = row

    # 2) variants -------------------------------------------------------------------
    ok = sorted((r for r in records if r["status"] == "ok" and r["base_file"] in by_file), key=lambda r: r["task_id"])
    next_id = len(invoices) + 1
    for r in ok:
        base = by_file[r["base_file"]]
        truth = apply_edits(base, r["meta"])
        invoices.append({"id": next_id, "kind": "variant", "file_name": Path(r["file"]).name, "rel_path": _rel(syn_dir / r["file"]),
                         "sha256": r["sha256"], "split": base["split"], "source_id": base["id"], "variant_kind": r["kind"],
                         "variant_type": r["meta"]["type"], "edits": r["meta"].get("edits", []), **truth})
        next_id += 1
    failed = Counter((r["kind"], r["reason"].split(":")[0]) for r in records if r["status"] != "ok")

    # 3) pairs ----------------------------------------------------------------------
    pairs, split_info = build_pairs(invoices, args.per_class, seed=args.seed)
    if not pairs:
        print("\nNo pairs could be built, so nothing was written.")
        for s_name, d in split_info.items():
            print(f"  [{s_name}] usable variants: {d['available']}  (every class needs some)")
        for reason, n, example in failure_summary(records):
            print(f"  {n:4d} x {reason}   (e.g. {example})")
        print("Run scripts/generate_variants.py first, and look at the reasons above if variants failed.")
        sys.exit(1)

    # 4) checks + summary -----------------------------------------------------------
    checks = run_quality_checks(invoices, pairs, files_exist=lambda i: (BASE_DIR / i["rel_path"]).exists() or Path(i["rel_path"]).exists())
    labels = Counter(p["label"] for p in pairs)
    pair_types = Counter()
    for p in pairs:
        if p["label"] == "D":
            pair_types.update("D_" + t for t in p["pair_type"][2:].split("+"))      # which scan changes were used
        else:
            pair_types[p["pair_type"]] += 1
    orig = [i for i in invoices if i["kind"] == "original"]
    dates = sorted(i["invoice_date"] for i in orig if i["invoice_date"])
    info = {
        "version": "1.0", "created_at": datetime.datetime.now().isoformat(timespec="seconds"), "seed": args.seed,
        "source": "Batch 1 labeled invoice images (data/reference) + synthetic variants (data/synthetic)",
        "labeling": "by construction: D = scan-like copy, M = repainted amount/tax/date, U = different invoice",
        "originals": len(orig), "variants": len(invoices) - len(orig), "pairs": len(pairs),
        "pairs_per_label": dict(labels), "pairs_per_split": dict(Counter(p["split"] for p in pairs)),
        "pair_types": dict(pair_types), "per_split_details": split_info, "vendors": len({i["seller"] for i in orig}),
        "date_range": [dates[0], dates[-1]] if dates else [], "dropped_variants": {f"{k}:{r}": n for (k, r), n in failed.items()},
        "quality_checks": checks,
    }
    write_dataset(invoices, pairs, info, db_path)
    out = BASE_DIR / "results"; out.mkdir(exist_ok=True)
    (out / "dataset_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = {"U": "Unique", "D": "Duplicate", "M": "Modified"}
        plt.figure(figsize=(4.5, 4.5))
        plt.pie([labels[k] for k in "UDM"], labels=[f"{names[k]} ({labels[k]})" for k in "UDM"], autopct="%1.1f%%",
                colors=["#2e9e5b", "#e0524d", "#f2b632"], startangle=90)
        plt.title(f"{len(pairs)} labeled pairs"); plt.tight_layout(); plt.savefig(out / "class_distribution.png", dpi=150); plt.close()
    except Exception as exc:                        # the chart is a nice-to-have, never a reason to fail the build
        print(f"(pie chart skipped: {exc})")

    # 5) print ----------------------------------------------------------------------
    print(f"\nDATASET SUMMARY  ->  {db_path}")
    print(f"  Reference invoices: {len(orig)} original + {len(invoices) - len(orig)} variants")
    print(f"  Pairs: {len(pairs)}   {dict(labels)}   per split: {info['pairs_per_split']}")
    print(f"  Vendors: {info['vendors']}   Date range: {info['date_range']}")
    for s, d in split_info.items():
        print(f"  [{s}] per class {d['per_class']} (target {d['target_per_class']}); hard-unique {d['hard_unique']}; available variants {d['available']}")
    print("  Pair types:", dict(pair_types))
    if failed:
        print("  Dropped variants (verification/edit failed):", dict(failed))
    print("\nQUALITY CHECKS")
    for c in checks:
        print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['name']}  {c['detail']}")
    if not all(c["passed"] for c in checks):
        sys.exit(1)


if __name__ == "__main__":
    main()