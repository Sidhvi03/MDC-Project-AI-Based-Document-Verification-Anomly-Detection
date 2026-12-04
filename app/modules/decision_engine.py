
def decide(validation, duplicate, anomaly):
    """
    Combine verification signals.

    A flag is a review signal, not proof of fraud.
    An inconclusive duplicate check must not be
    treated as successful verification.
    """

    reasons = list(validation.get("issues", []))

    duplicate_status = duplicate.get("status")
    anomaly_status = anomaly.get("status")

    # Confirmed duplicate match
    if duplicate_status == "DUPLICATE":

        reasons.insert(
            0,
            duplicate.get(
                "reason",
                "Strong duplicate match found."
            ),
        )

        return {
            "status": "SUSPICIOUS",
            "reasons": reasons,
        }

    # Potential modification of an earlier invoice
    if duplicate_status == "MODIFIED":

        reasons.insert(
            0,
            duplicate.get(
                "reason",
                "Looks like an earlier invoice "
                "with changed details."
            ),
        )

        return {
            "status": "SUSPICIOUS",
            "reasons": reasons,
        }

    # Possible duplicate match
    if duplicate_status == "POSSIBLE_DUPLICATE":

        reasons.append(
            duplicate.get(
                "reason",
                "Possible duplicate match."
            )
        )

    # Insufficient evidence for duplicate comparison
    if duplicate_status == "NOT_CHECKABLE":

        reasons.append(
            duplicate.get(
                "reason",
                "Insufficient information for "
                "reliable duplicate comparison."
            )
        )

    # Optional anomaly detection signal
    if anomaly_status == "REVIEW_ANOMALY":

        reasons.append(
            anomaly.get(
                "reason",
                "Anomaly flag."
            )
        )

    # NOT_SCORED alone does not invalidate an invoice.

    if reasons:

        return {
            "status": (
                "SUSPICIOUS"
                if anomaly_status == "REVIEW_ANOMALY"
                else "NEEDS REVIEW"
            ),
            "reasons": reasons,
        }

    return {
        "status": "VALID",
        "reasons": [
            "No configured validation, duplicate, "
            "or anomaly rule raised a flag."
        ],
    }
