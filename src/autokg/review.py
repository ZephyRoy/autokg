from __future__ import annotations

from dataclasses import dataclass, field

from autokg.models import ReviewStatus, ValidatedTriplet

_SPECULATIVE_LABEL = "[Hypothesis / Assumption / Proposal]"
_TREATMENT_LABEL = "[Treatment / Exposure / Perturbation / Administration]"
_CAUSAL_LABELS = {
    "[Activation / Induction / Causation / Result]",
    "[Repression / Inhibition / Negative Regulation]",
    "[Treatment / Exposure / Perturbation / Administration]",
}
_DISEASE_OR_TREATMENT_CATEGORIES = {"Disease", "Treatment / Exposure / Perturbation"}


@dataclass
class ReviewDecision:
    triplet_id: str
    status: ReviewStatus
    flags: list[str] = field(default_factory=list)


def classify_review_status(validated: ValidatedTriplet) -> ReviewDecision:
    triplet = validated.triplet
    flags: list[str] = []
    if validated.repaired:
        flags.append("repaired_json")
    if validated.validation_errors:
        flags.append("validation_errors")
    if triplet.relationship_label == _SPECULATIVE_LABEL or any(
        word in triplet.relationship.lower()
        for word in ["may", "might", "could", "suggest", "hypothes", "likely"]
    ):
        flags.append("speculative_or_hedged")
    disease_or_treatment = (
        triplet.source_category in _DISEASE_OR_TREATMENT_CATEGORIES
        or triplet.target_category in _DISEASE_OR_TREATMENT_CATEGORIES
    )
    if disease_or_treatment and triplet.relationship_label in _CAUSAL_LABELS | {_TREATMENT_LABEL}:
        flags.append("disease_or_treatment_causality")
    status = ReviewStatus.NEEDS_REVIEW if flags else ReviewStatus.AUTO_ACCEPTED
    return ReviewDecision(triplet_id=validated.triplet_id, status=status, flags=flags)
