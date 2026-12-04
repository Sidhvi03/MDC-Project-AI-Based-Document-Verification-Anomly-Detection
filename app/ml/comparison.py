"""Step 9: compare Weighted Similarity, Random Forest and a Hybrid on the SAME held-out test pairs.

Candidates (all see only the similarity features of a pair):
  WeightedSimilarity("plan")   S = 0.30 I + 0.25 V + 0.15 D + 0.20 A + 0.10 P ; S >= 0.90 duplicate, 0.70 <= S < 0.90 modified
  WeightedSimilarity("step5")  the same formula with exact-match date and amount (what the web app of Step 5 uses)
  TunedWeightedSimilarity      weights and thresholds learned from the TRAIN pairs
  RandomForestModel            the forest of Step 8
  HybridModel                  Random Forest probabilities + the plan's S score -> a small logistic-regression meta-classifier

Fair rules: a model is chosen by cross-validation INSIDE the train pairs, never by the test pairs; the test pairs
are used once, for the final numbers. Folds are grouped by source invoice.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold

from app.ml.training import FEATURE_SETS, LABELS, make_pipeline

PLAN_WEIGHTS = {"I": 0.30, "V": 0.25, "D": 0.15, "A": 0.20, "P": 0.10}
PLAN_THRESHOLDS = (0.90, 0.70)           # duplicate, modified


# ------------------------------------------------------------------ the weighted score
def ws_score(df, weights, columns=None):
    """S = sum(w * feature) / sum(w) over the features that exist for the pair (missing ones are left out)."""
    columns = columns or {k: k for k in weights}
    X = np.column_stack([df[columns[k]].to_numpy(dtype=float) for k in weights])
    w = np.array([weights[k] for k in weights], dtype=float)
    present = ~np.isnan(X)
    total = (present * w).sum(axis=1)
    s = np.where(present, X, 0.0) @ w
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(total > 0, s / total, np.nan)
    return np.round(out, 6)                # 0.30+0.25+0.15+0.20 is 0.9000000000000001 in floating point


def ws_labels(scores, t_dup, t_mod):
    s = np.nan_to_num(np.asarray(scores, dtype=float), nan=0.0)
    return np.where(s >= t_dup, "D", np.where(s >= t_mod, "M", "U"))


class WeightedSimilarity:
    """The fixed formula of the project plan ('plan') or its exact-match version ('step5')."""

    def __init__(self, variant="plan"):
        self.variant = variant
        self.columns = {"I": "I", "V": "V", "D": "D", "A": "A", "P": "P"}
        if variant == "step5":
            self.columns.update({"D": "D_exact", "A": "A_exact"})

    def fit(self, df):
        return self

    def score(self, df):
        return ws_score(df, PLAN_WEIGHTS, self.columns)

    def predict(self, df):
        return ws_labels(self.score(df), *PLAN_THRESHOLDS)


def _macro_f1_grid(scores, y, edges):
    """Best macro-F1 over every pair of thresholds (a < b) taken from `edges`: U below a, M from a to b, D from b up.
    Fully vectorised: per-bin class counts + cumulative sums give the confusion matrix of all (a, b) at once.
    Returns (best_f1, a, b) with a, b = number of edges used as the lower / upper threshold."""
    bins = np.digitize(scores, edges)                       # 0 .. len(edges)
    counts = np.zeros((3, len(edges) + 1))
    for ci, label in enumerate(("U", "M", "D")):
        counts[ci] = np.bincount(bins[y == label], minlength=len(edges) + 1)
    cs = np.concatenate([np.zeros((3, 1)), np.cumsum(counts, axis=1)], axis=1)        # cs[c, k] = rows of class c in bins < k
    total = cs[:, -1]
    a, b = np.triu_indices(len(edges) + 1, k=1)
    keep = a >= 1
    a, b = a[keep], b[keep]
    if len(a) == 0:
        return (-1.0, 1, 2)
    tp = np.stack([cs[0, a], cs[1, b] - cs[1, a], total[2] - cs[2, b]])               # correct U, M, D for every (a, b)
    pred = np.stack([cs[:, a].sum(0), (cs[:, b] - cs[:, a]).sum(0), (total[:, None] - cs[:, b]).sum(0)])
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = np.divide(tp, total[:, None], out=np.zeros_like(tp), where=total[:, None] > 0)
    f = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0).mean(axis=0)
    k = int(np.argmax(f))
    return (float(f[k]), int(a[k]), int(b[k]))


class TunedWeightedSimilarity:
    """Same kind of formula, but the weights and the two thresholds are searched on the train pairs."""

    def __init__(self, features, n_candidates=1500, seed=42):
        self.features, self.n_candidates, self.seed = list(features), n_candidates, seed

    def fit(self, df):
        rng = np.random.RandomState(self.seed)
        y = df["label"].to_numpy()
        plan = np.array([PLAN_WEIGHTS.get(f, 0.0) for f in self.features])
        candidates = [plan / plan.sum()] + list(rng.dirichlet(np.ones(len(self.features)), self.n_candidates))
        best = (-1.0, None, None, None)
        for w in candidates:
            weights = dict(zip(self.features, w))
            s = ws_score(df, weights)
            s_ok = np.nan_to_num(s, nan=0.0)
            edges = np.unique(np.quantile(s_ok, np.linspace(0.01, 0.99, 60)))
            if len(edges) < 2:
                continue
            f, a, b = _macro_f1_grid(s_ok, y, edges)
            if f > best[0]:
                best = (f, weights, edges[b - 1], edges[a - 1])
        _, self.weights, self.t_dup, self.t_mod = best
        return self

    def score(self, df):
        return ws_score(df, self.weights)

    def predict(self, df):
        return ws_labels(self.score(df), self.t_dup, self.t_mod)


# ------------------------------------------------------------------ forest and hybrid
class RandomForestModel:
    def __init__(self, features, params, seed=42):
        self.features, self.params, self.seed = list(features), dict(params), seed

    def fit(self, df):
        self.model = make_pipeline(self.seed, **self.params).fit(df[self.features], df["label"])
        return self

    def predict(self, df):
        return self.model.predict(df[self.features])

    def predict_proba(self, df):
        proba = self.model.predict_proba(df[self.features])
        order = [list(self.model.classes_).index(c) for c in LABELS]
        return proba[:, order]                                  # columns U, D, M


class HybridModel:
    """Random Forest probabilities + the plan's weighted score -> logistic regression.
    The meta-classifier is trained on OUT-OF-FOLD forest probabilities, so it never sees a forest's answers on its own train pairs."""

    def __init__(self, features, params, seed=42):
        self.features, self.params, self.seed = list(features), dict(params), seed

    def _meta_X(self, proba, df):
        s = np.nan_to_num(ws_score(df, PLAN_WEIGHTS), nan=0.0)
        return np.column_stack([proba, s])

    def fit(self, df):
        proba = np.zeros((len(df), 3))
        for tr, va in GroupKFold(5).split(df, df["label"], df["group_id"]):
            proba[va] = RandomForestModel(self.features, self.params, self.seed).fit(df.iloc[tr]).predict_proba(df.iloc[va])
        self.meta = LogisticRegression(max_iter=2000, C=10.0).fit(self._meta_X(proba, df), df["label"])
        self.forest = RandomForestModel(self.features, self.params, self.seed).fit(df)
        return self

    def predict(self, df):
        return self.meta.predict(self._meta_X(self.forest.predict_proba(df), df))


# ------------------------------------------------------------------ evaluation helpers
def cross_validated_predictions(factory, train_df, folds=5):
    """Out-of-fold predictions on the train pairs (grouped folds): honest validation without touching the test pairs."""
    pred = np.empty(len(train_df), dtype=object)
    for tr, va in GroupKFold(folds).split(train_df, train_df["label"], train_df["group_id"]):
        pred[va] = factory().fit(train_df.iloc[tr]).predict(train_df.iloc[va])
    return pred


def metrics(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=LABELS, average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y, pred)), "precision_macro": float(p), "recall_macro": float(r), "f1_macro": float(f),
            "confusion_matrix": confusion_matrix(y, pred, labels=LABELS).tolist()}


def bootstrap_ci(y, pred, groups, n=1000, seed=42):
    """95 % interval of accuracy and macro-F1 by resampling whole source invoices (pairs of one invoice are not independent)."""
    y, pred, groups = np.asarray(y), np.asarray(pred), np.asarray(groups)
    members = {g: np.flatnonzero(groups == g) for g in np.unique(groups)}
    keys = list(members)
    rng = np.random.RandomState(seed)
    acc, f1 = [], []
    for _ in range(n):
        idx = np.concatenate([members[k] for k in rng.choice(keys, len(keys))])
        acc.append(accuracy_score(y[idx], pred[idx]))
        f1.append(f1_score(y[idx], pred[idx], labels=LABELS, average="macro", zero_division=0))
    return {"accuracy": [float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))],
            "f1_macro": [float(np.percentile(f1, 2.5)), float(np.percentile(f1, 97.5))]}


def accuracy_by_type(df_part, pred):
    d = df_part.assign(correct=(df_part["label"].to_numpy() == np.asarray(pred)))
    g = d.groupby("pair_type_group")["correct"].agg(["mean", "sum", "count"])
    return {k: {"accuracy": float(r["mean"]), "correct": int(r["sum"]), "pairs": int(r["count"])} for k, r in g.iterrows()}


# ------------------------------------------------------------------ the whole comparison
def candidate_models(rf_params):
    five, six = FEATURE_SETS["5"], FEATURE_SETS["6"]
    return [
        ("M1",   "Weighted Similarity (project plan formula)", "5", lambda: WeightedSimilarity("plan")),
        ("M1b",  "Weighted Similarity (exact date/amount, as in the web app)", "5", lambda: WeightedSimilarity("step5")),
        ("M1c",  "Weighted Similarity tuned on train pairs", "5", lambda: TunedWeightedSimilarity(five)),
        ("M2",   "Random Forest", "5", lambda: RandomForestModel(five, rf_params["5"])),
        ("M3",   "Hybrid (Random Forest + WS score)", "5", lambda: HybridModel(five, rf_params["5"])),
        ("M1d",  "Weighted Similarity tuned on train pairs (+tax)", "6", lambda: TunedWeightedSimilarity(six)),
        ("M2t",  "Random Forest (+tax)", "6", lambda: RandomForestModel(six, rf_params["6"])),
        ("M3t",  "Hybrid (+tax)", "6", lambda: HybridModel(six, rf_params["6"])),
    ]


COMPLEXITY = {"M1": 0, "M1b": 0, "M1c": 1, "M1d": 1, "M2": 2, "M2t": 2, "M3": 3, "M3t": 3}


def run_comparison(df, rf_params, bootstrap=1000, tie=0.002):
    """Returns {"models": [...], "ablation": [...], "selected": {...}} and the fitted models (for saving)."""
    train, test = df[df["split"] == "train"].reset_index(drop=True), df[df["split"] == "test"].reset_index(drop=True)
    rows, fitted = [], {}
    for mid, name, fset, factory in candidate_models(rf_params):
        oof = cross_validated_predictions(factory, train)
        model = factory().fit(train)
        pred = model.predict(test)
        m = metrics(test["label"], pred)
        cv = metrics(train["label"], oof)
        rows.append({"id": mid, "name": name, "features": fset, "cv_f1_macro": cv["f1_macro"], "cv_accuracy": cv["accuracy"],
                     **{f"test_{k}": v for k, v in m.items() if k != "confusion_matrix"}, "confusion_matrix": m["confusion_matrix"],
                     "ci95": bootstrap_ci(test["label"], pred, test["group_id"], bootstrap), "by_pair_type": accuracy_by_type(test, pred)})
        fitted[mid] = model

    # ablation: the six-feature forest with one feature taken away (diagnostic only, not used for choosing)
    six = FEATURE_SETS["6"]
    ablation = []
    variants = [("all six features", six)] + [(f"without {f}", [x for x in six if x != f]) for f in six] + [("without V and P", [x for x in six if x not in ("V", "P")])]
    for label, feats in variants:
        pred = RandomForestModel(feats, rf_params["6"]).fit(train).predict(test)
        m = metrics(test["label"], pred)
        ablation.append({"variant": label, "features": feats, "accuracy": m["accuracy"], "f1_macro": m["f1_macro"],
                         "M_tax": accuracy_by_type(test, pred).get("M_tax", {}).get("accuracy")})

    # choose by cross-validation on the train pairs; within `tie` prefer the simpler model
    top = max(r["cv_f1_macro"] for r in rows)
    best = min((r for r in rows if r["cv_f1_macro"] >= top - tie), key=lambda r: (COMPLEXITY[r["id"]], -r["cv_f1_macro"]))
    selected = {"id": best["id"], "name": best["name"], "features": FEATURE_SETS[best["features"]],
                "reason": f"highest cross-validation macro-F1 on the train pairs ({best['cv_f1_macro']:.4f}); "
                          f"models within {tie} of the best were ranked by simplicity"}
    return {"models": rows, "ablation": ablation, "selected": selected}, fitted