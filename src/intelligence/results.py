"""Common data contracts shared by Baseerah's recognition capabilities."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np

ImageReference = str | Path


class CapabilityState(str, Enum):
    """Execution state for a capability requested from the orchestrator."""

    SUCCEEDED = "succeeded"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


class ConfidenceStatus(str, Enum):
    """Interpretation of one model's score under its own configured policy."""

    ACCEPTED = "accepted"
    UNCERTAIN = "uncertain"
    UNASSESSED = "unassessed"


@dataclass(frozen=True)
class CapabilitySource:
    """Provenance for an observation; score semantics stay model-specific."""

    capability_name: str
    model_name: str
    model_source: str
    model_version: str | None = None
    device: str | None = None
    confidence_semantics: str | None = None

    def __post_init__(self) -> None:
        for field_name in ("capability_name", "model_name", "model_source"):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} must not be empty")


@dataclass(frozen=True)
class ConfidenceAssessment:
    """A model-local confidence decision, never a cross-model ranking."""

    status: ConfidenceStatus
    threshold: float | None
    explanation: str


@dataclass(frozen=True)
class RecognitionRequest:
    """One image and its original reference passed to capabilities."""

    image_reference: ImageReference
    image: np.ndarray | None = None
    language: str | None = None
    question: str | None = None


@dataclass(frozen=True)
class Observation:
    """A single detected object, text item, or future recognition result."""

    label_en: str
    source: CapabilitySource
    confidence: float | None = None
    label_ar: str | None = None
    description_en: str | None = None
    description_ar: str | None = None
    category: str | None = None
    bounding_box: tuple[int, int, int, int] | None = None
    image_reference: ImageReference | None = None
    confidence_assessment: ConfidenceAssessment | None = None

    def __post_init__(self) -> None:
        if not self.label_en.strip():
            raise ValueError("label_en must not be empty")
        if self.confidence is not None and not np.isfinite(self.confidence):
            raise ValueError("confidence must be finite when provided")
        if self.bounding_box is not None and len(self.bounding_box) != 4:
            raise ValueError("bounding_box must contain (x1, y1, x2, y2)")


@dataclass(frozen=True)
class CapabilityOutput:
    """Output from one capability, including its state and optional annotation."""

    capability_name: str
    state: CapabilityState
    source: CapabilitySource | None = None
    observations: tuple[Observation, ...] = ()
    message: str | None = None
    annotated_image: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not self.capability_name.strip():
            raise ValueError("capability_name must not be empty")
        if self.state is not CapabilityState.SUCCEEDED and self.observations:
            raise ValueError("Unavailable or failed capabilities cannot return observations")
        for observation in self.observations:
            if observation.source.capability_name != self.capability_name:
                raise ValueError("observation source must match its capability output")


@dataclass(frozen=True)
class CapabilityReport:
    """Public status for a requested capability, including unimplemented ones."""

    capability_name: str
    state: CapabilityState
    source: CapabilitySource | None = None
    message: str | None = None


@dataclass(frozen=True)
class RecognitionResponse:
    """Combined results while preserving each observation's source and score."""

    image_reference: ImageReference
    observations: tuple[Observation, ...]
    capabilities: tuple[CapabilityReport, ...]
    annotated_image: np.ndarray | None = None

