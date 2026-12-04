"""Build the labeled invoice pairs and check the dataset.

Labels come from HOW a pair is made, never from a similarity score:
  D  (original, scan-like copy of it)                      same invoice, nothing changed
  M  (original, copy with amount / tax / date repainted)   same invoice, details changed
  U  (original, recurring-vendor copy)  or  (two different originals)   different invoices

Leakage rule: invoices are split into train / test FIRST (by original invoice), pairs are made
afterwards and only inside one split. A variant always stays with the split of its source.
"""
import datetime
import random
import re

LABELS = ("U", "D", "M")
SHARES = {"train": 0.8, "test": 0.2}


def build_pairs(invoices, per_class, seed=42, hard_share=0.25):
    """invoices: dicts with id, kind ('original'|'variant'), split, source_id, variant_kind ('D'|'M'|'UH'|None),
    variant_type. Returns (pairs, info). Classes are balanced: every class gets the same number of pairs."""
    rng = random.Random(seed)
    pairs, info, seen = [], {}, set()

    def add(a, b, label, pair_type, split, group):
        key = (min(a, b), max(a, b))
        if key in seen:
            return False
        seen.add(key)
        pairs.append({"a_id": a, "b_id": b, "label": label, "pair_type": pair_type, "split": split, "group_id": group})
        return True

    train_target = round(per_class * SHARES["train"])
    targets = {"train": train_target, "test": per_class - train_target}
    for split in ("train", "test"):
        originals = [i["id"] for i in invoices if i["kind"] == "original" and i["split"] == split]
        pool = {k: sorted((i for i in invoices if i["kind"] == "variant" and i["split"] == split and i["variant_kind"] == k),
                          key=lambda i: i["id"]) for k in ("D", "M", "UH")}
        n = min(targets[split], len(pool["D"]), len(pool["M"]))
        n_hard = min(len(pool["UH"]), round(n * hard_share))
        n_random = n - n_hard
        for v in pool["D"][:n]:
            add(v["source_id"], v["id"], "D", v["variant_type"], split, v["source_id"])
        for v in pool["M"][:n]:
            add(v["source_id"], v["id"], "M", v["variant_type"], split, v["source_id"])
        for v in pool["UH"][:n_hard]:
            add(v["source_id"], v["id"], "U", "U_hard", split, v["source_id"])
        made, attempts = 0, 0
        while made < n_random and attempts < n_random * 50 and len(originals) > 1:
            attempts += 1
            a, b = rng.sample(originals, 2)
            if add(a, b, "U", "U_random", split, min(a, b)):
                made += 1
        info[split] = {"target_per_class": targets[split], "per_class": n, "hard_unique": n_hard,
                       "random_unique": made, "originals": len(originals),
                       "available": {k: len(v) for k, v in pool.items()}}
    return pairs, info


def run_quality_checks(invoices, pairs, files_exist=None):
    """The data-quality checks of the dataset summary. Returns a list of {name, passed, detail}."""
    checks = []

    def check(name, passed, detail=""):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    missing_no = [i["id"] for i in invoices if not str(i.get("invoice_number") or "").strip()]
    check("No missing invoice numbers", not missing_no, f"{len(missing_no)} missing")

    def valid_date(text):
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(text or "")):
            return False
        try:
            datetime.date.fromisoformat(text); return True
        except ValueError:
            return False
    bad_dates = [i["id"] for i in invoices if not valid_date(i.get("invoice_date"))]
    check("Valid date format (YYYY-MM-DD)", not bad_dates, f"{len(bad_dates)} invalid")

    bad_amount = [i["id"] for i in invoices if not isinstance(i.get("total"), (int, float)) or i["total"] <= 0]
    check("Amount is numeric and > 0", not bad_amount, f"{len(bad_amount)} invalid")

    counts = {k: sum(1 for p in pairs if p["label"] == k) for k in LABELS}
    total = sum(counts.values()) or 1
    shares = {k: counts[k] / total for k in LABELS}
    check("Balanced class distribution (about 33% each)", all(abs(s - 1 / 3) <= 0.03 for s in shares.values()),
          ", ".join(f"{k}={counts[k]} ({shares[k]:.1%})" for k in LABELS))

    keys = [(min(p["a_id"], p["b_id"]), max(p["a_id"], p["b_id"])) for p in pairs]
    check("No duplicate pair records", len(keys) == len(set(keys)), f"{len(keys) - len(set(keys))} repeated")
    check("All pairs have valid labels (U/D/M)", all(p["label"] in LABELS for p in pairs))

    by_id = {i["id"]: i for i in invoices}
    leaks = [p for p in pairs if by_id[p["a_id"]]["split"] != p["split"] or by_id[p["b_id"]]["split"] != p["split"]]
    group_split = {}
    for i in invoices:
        group_split.setdefault(i["source_id"] or i["id"], set()).add(i["split"])
    mixed_groups = [g for g, s in group_split.items() if len(s) > 1]
    check("No train/test leakage (pairs and source groups stay in one split)", not leaks and not mixed_groups,
          f"{len(leaks)} pairs cross splits, {len(mixed_groups)} groups in both splits")

    if files_exist is not None:
        missing = [i["id"] for i in invoices if not files_exist(i)]
        check("All image files exist", not missing, f"{len(missing)} missing")
    return checks