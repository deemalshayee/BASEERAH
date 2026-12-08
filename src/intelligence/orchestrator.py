"""Coordinate recognition capabilities without comparing their raw scores."""

from __future__ import annotations

from typing import Iterable

import numpy as np

from src.capabilities.base import RecognitionCapability
from .confidence import ConfidenceThresholds, assess_observation
from .results import (
    CapabilityOutput,
    CapabilityReport,
    CapabilityState,
    RecognitionRequest,
    RecognitionResponse,
)


# These are expected extension points, not claims that the capabilities exist.
PLANNED_CAPABILITIES = (
    "object_detection",
    "text_reading",
    "product_recognition",
    "currency_recognition",
    "environment_understanding",
    "cultural_recognition",
    "scene_understanding",
)


class RecognitionOrchestrator:
    """Run configured capabilities and explicitly report unavailable ones."""

    def __init__(
        self,
        capabilities: Iterable[RecognitionCapability],
        *,
        expected_capabilities: Iterable[str] = PLANNED_CAPABILITIES,
        confidence_thresholds: ConfidenceThresholds | None = None,
    ) -> None:
        registry: dict[str, RecognitionCapability] = {}
        for capability in capabilities:
            if capability.name in registry:
                raise ValueError(f"Duplicate capability registered: {capability.name}")
            registry[capability.name] = capability

        expected = list(dict.fromkeys((*expected_capabilities, *registry.keys())))
        self._capabilities = registry
        self._expected_capabilities = tuple(expected)
        self._confidence_thresholds = dict(confidence_thresholds or {})

    def recognize(
        self,
        image_reference: str,
        *,
        image: np.ndarray | None = None,
        language: str | None = None,
        question: str | None = None,
        requested_capabilities: Iterable[str] | None = None,
    ) -> RecognitionResponse:
        """Run selected capabilities and return their observations and states."""
        request = RecognitionRequest(
            image_reference=image_reference,
            image=image,
            language=language,
            question=question,
        )
        requested = (
            tuple(dict.fromkeys(requested_capabilities))
            if requested_capabilities is not None
            else self._expected_capabilities
        )

        observations = []
        reports = []
        annotated_image = None

        for name in requested:
            capability = self._capabilities.get(name)
            if capability is None:
                reports.append(
                    CapabilityReport(
                        capability_name=name,
                        state=CapabilityState.UNAVAILABLE,
                        message="Capability is not implemented or configured.",
                    )
                )
                continue

            try:
                output: CapabilityOutput = capability.recognize(request)
            except Exception as exc:
                reports.append(
                    CapabilityReport(
                        capability_name=name,
                        state=CapabilityState.FAILED,
                        source=capability.source,
                        message=f"Capability failed: {exc}",
                    )
                )
                continue

            if output.capability_name != name:
                reports.append(
                    CapabilityReport(
                        capability_name=name,
                        state=CapabilityState.FAILED,
                        source=output.source,
                        message=(
                            f"Capability returned mismatched name "
                            f"'{output.capability_name}'."
                        ),
                    )
                )
                continue

            reports.append(
                CapabilityReport(
                    capability_name=name,
                    state=output.state,
                    source=output.source,
                    message=output.message,
                )
            )
            if output.state is CapabilityState.SUCCEEDED:
                observations.extend(
                    assess_observation(item, self._confidence_thresholds)
                    for item in output.observations
                )
                if annotated_image is None and output.annotated_image is not None:
                    annotated_image = output.annotated_image

        return RecognitionResponse(
            image_reference=image_reference,
            observations=tuple(observations),
            capabilities=tuple(reports),
            annotated_image=annotated_image,
        )

