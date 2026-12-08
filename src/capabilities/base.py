"""Base interface for implemented and future recognition capabilities."""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.intelligence.results import CapabilityOutput, CapabilitySource, RecognitionRequest


class RecognitionCapability(ABC):
    """A pluggable component that turns one image request into observations."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable capability identifier used by the orchestrator."""

    @property
    @abstractmethod
    def source(self) -> CapabilitySource:
        """Model/source metadata to use in failure reports."""

    @abstractmethod
    def recognize(self, request: RecognitionRequest) -> CapabilityOutput:
        """Process a request or return an explicit unavailable/failed output."""

