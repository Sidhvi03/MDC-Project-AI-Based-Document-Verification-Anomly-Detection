
"""Step 5: Weighted multi-feature duplicate detection."""

from difflib import SequenceMatcher
import json

from app.modules.fingerprint import (
    build_fingerprint,
    name_similarity,
    phash_similarity,
)


WEIGHTS = {
    "I": 0.30,
    "V": 0.25,
    "D": 0.15,
    "A": 0.20,
    "P": 0.10,
}

DUPLICATE_MIN = 0.90
MODIFIED_MIN = 0.70
MIN_EVIDENCE = 0.50
MATCH_MIN = 0.90


FEATURE_NAMES = {
    "I": "Invoice number",
    "V": "Seller",
    "D": "Invoice date",
    "A": "Total amount",
    "P": "Page appearance",
}


def feature_similarities(new, old):
    """Calculate similarities for available features."""

    sims = {}

    if new.get("I") and old.get("I"):
        sims["I"] = (
            1.0
            if new["I"] == old["I"]
            else SequenceMatcher(
                None, new["I"], old["I"]
            ).ratio()
        )

    if new.get("V") and old.get("V"):
        sims["V"] = name_similarity(
            new["V"], old["V"]
        )

    if new.get("D") and old.get("D"):
        sims["D"] = (
            1.0 if new["D"] == old["D"] else 0.0
        )

    if (
        new.get("A") is not None
        and old.get("A") is not None
    ):
        sims["A"] = (
            1.0
            if abs(
                float(new["A"]) - float(old["A"])
            ) < 0.005
            else 0.0
        )

    p = phash_similarity(
        new.get("P"), old.get("P")
    )

    if p is not None:
        sims["P"] = max(
            0.0, (p - 0.5) / 0.5
        )

    return sims


def weighted_score(sims):
    """Return weighted similarity or None."""

    available = sum(
        WEIGHTS[k] for k in sims
    )

    if available < MIN_EVIDENCE:
        return None

    return round(
        sum(
            WEIGHTS[k] * v
            for k, v in sims.items()
        ) / available,
        6,
    )


def classify(score):

    if score is None:
        return "not_checkable"

    if score >= DUPLICATE_MIN:
        return "duplicate"

    if score >= MODIFIED_MIN:
        return "modified"

    return "unique"


def _record_fingerprint(record):
    """Load or reconstruct a stored fingerprint."""

    raw = record.get("fingerprint")

    if raw:
        try:
            return (
                json.loads(raw)
                if isinstance(raw, str)
                else raw
            )

        except ValueError:
            pass

    return build_fingerprint(record)


def _explain(new, old, sims, score):

    available = sum(
        WEIGHTS[k] for k in sims
    )

    components = {}

    for key in WEIGHTS:

        if key not in sims:

            components[key] = {
                "name": FEATURE_NAMES[key],
                "weight": WEIGHTS[key],
                "used": False,
                "new": new.get(key),
                "old": old.get(key),
            }

            continue

        sim = sims[key]

        components[key] = {
            "name": FEATURE_NAMES[key],
            "weight": WEIGHTS[key],
            "used": True,
            "new": (
                new.get(key)
                if key != "P"
                else None
            ),
            "old": (
                old.get(key)
                if key != "P"
                else None
            ),
            "similarity": round(sim, 3),
            "contribution": round(
                WEIGHTS[key] * sim / available,
                3,
            ),
        }

    matched = [
        FEATURE_NAMES[k]
        for k in "IVDA"
        if k in sims and sims[k] >= MATCH_MIN
    ]

    conflicting = [
        FEATURE_NAMES[k]
        for k in "IVDA"
        if k in sims and sims[k] < MATCH_MIN
    ]

    return components, matched, conflicting


def detect_duplicate(
    fields, records, fingerprint=None
):
    """Compare a new invoice against stored invoices."""

    new = fingerprint or build_fingerprint(fields)

    # Check whether the new invoice has enough evidence.
    available = sum(
        WEIGHTS[k]
        for k in WEIGHTS
        if new.get(k) not in (None, "")
    )

    if available < MIN_EVIDENCE:

        return {
            "status": "NOT_CHECKABLE",
            "label": "not_checkable",
            "score": None,
            "confidence": None,
            "reason": (
                "Too few fields could be extracted "
                "to compare with earlier invoices."
            ),
        }

    # Case 1: No earlier invoices exist.
    if not records:

        return {
            "status": "NO_MATCH",
            "label": "unique",
            "score": None,
            "confidence": None,
            "compared": 0,
            "skipped": 0,
            "reason": (
                "No earlier invoice to compare with: "
                "this is the first invoice."
            ),
        }

    # Calculate eligible comparison scores.
    scored = []

    for record in records:

        old = _record_fingerprint(record)

        sims = feature_similarities(new, old)

        score = weighted_score(sims)

        if score is not None:

            scored.append(
                (score, record, old, sims)
            )

    # Case 2: History exists but no comparison is possible.
    if not scored:

        return {
            "status": "NOT_CHECKABLE",
            "label": "not_checkable",
            "score": None,
            "confidence": None,
            "compared": 0,
            "skipped": len(records),
            "reason": (
                "Duplicate comparison is inconclusive: "
                "no earlier invoice has enough "
                "comparable fields."
            ),
        }

    # Case 3: At least one eligible comparison exists.
    scored.sort(
        key=lambda t: t[0],
        reverse=True,
    )

    score, record, old, sims = scored[0]

    label = classify(score)

    components, matched, conflicting = _explain(
        new, old, sims, score
    )

    top = [
        {"id": r.get("id"), "score": s}
        for s, r, _, _ in scored[:3]
    ]

    if label == "duplicate":

        status = "DUPLICATE"

        reason = (
            "Duplicate of an earlier invoice "
            f"(record #{record.get('id')}), "
            f"similarity {score:.2f}."
        )

    elif label == "modified":

        status = "MODIFIED"

        reason = (
            f"Looks like record #{record.get('id')} "
            "with changed details "
            f"(similarity {score:.2f})"
            + (
                f"; differs in: {', '.join(conflicting)}."
                if conflicting
                else "."
            )
        )

    else:

        status = "NO_MATCH"

        reason = (
            "No earlier invoice is similar enough "
            f"(best similarity {score:.2f})."
        )

    return {
        "status": status,
        "label": label,
        "score": score,
        "reason": reason,
        "match_id": (
            record.get("id")
            if label != "unique"
            else None
        ),
        "best_id": record.get("id"),
        "components": components,
        "matched_fields": matched,
        "conflicting_fields": conflicting,
        "top_matches": top,
    }
