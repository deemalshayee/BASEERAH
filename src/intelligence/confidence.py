"""Confidence handling that keeps scores separate across models."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite
from typing import Mapping

from .results import (
    ConfidenceAssessment,
    ConfidenceStatus,
    Observation,
)

ConfidenceKey = tuple[str, str]
ConfidenceThresholds = Mapping[ConfidenceKey, float]


def assess_observation(
    observation: Observation,
    thresholds: ConfidenceThresholds,
) -> Observation:
    """Attach a threshold decision scoped to this exact capability and model.

    A missing threshold means the score remains visible but unassessed. The
    caller must only configure thresholds validated for the corresponding
    model; thresholds and raw scores are never compared across models.
    """
    score = observation.confidence
    key = (observation.source.capability_name, observation.source.model_name)
    threshold = thresholds.get(key)

    if threshold is not None and not isfinite(threshold):
        raise ValueError(f"Confidence threshold for {key!r} must be finite")

    if score is None:
        assessment = ConfidenceAssessment(
            ConfidenceStatus.UNASSESSED,
            threshold,
            "This observation has no confidence score.",
        )
    elif threshold is None:
        assessment = ConfidenceAssessment(
            ConfidenceStatus.UNASSESSED,
            None,
            "No threshold is configured for this capability and model; the raw score is preserved.",
        )
    elif score >= threshold:
        assessment = ConfidenceAssessment(
            ConfidenceStatus.ACCEPTED,
            threshold,
            "The score meets this model's configured threshold.",
        )
    else:
        assessment = ConfidenceAssessment(
            ConfidenceStatus.UNCERTAIN,
            threshold,
            "The score is below this model's configured threshold.",
        )

    return replace(observation, confidence_assessment=assessment)

