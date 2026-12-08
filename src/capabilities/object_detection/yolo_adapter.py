"""Adapter that exposes the existing YOLO detector through the shared API."""

from __future__ import annotations

from pathlib import Path

import ultralytics

from src.capabilities.base import RecognitionCapability
from src.detection.yolo_detector import YoloObjectDetector
from src.intelligence.results import (
    CapabilityOutput,
    CapabilitySource,
    CapabilityState,
    Observation,
    RecognitionRequest,
)


class YoloDetectionCapability(RecognitionCapability):
    """Convert existing YOLO detections to shared observations without retraining."""

    def __init__(self, detector: YoloObjectDetector | None = None) -> None:
        self.detector = detector if detector is not None else YoloObjectDetector()

    @property
    def name(self) -> str:
        return "object_detection"

    @property
    def source(self) -> CapabilitySource:
        model_path = Path(self.detector.model_path)
        device = "cuda:0" if self.detector.device == 0 else str(self.detector.device)
        return CapabilitySource(
            capability_name=self.name,
            model_name=model_path.stem,
            model_source=str(model_path),
            model_version=ultralytics.__version__,
            device=device,
            confidence_semantics="Ultralytics detection confidence (raw 0-1 score)",
        )

    def recognize(self, request: RecognitionRequest) -> CapabilityOutput:
        result = self.detector.detect(request.image_reference)
        source = self.source
        observations = tuple(
            Observation(
                label_en=detection.name,
                category="object",
                confidence=detection.confidence,
                bounding_box=detection.box,
                source=source,
                image_reference=request.image_reference,
            )
            for detection in result.detections
        )
        return CapabilityOutput(
            capability_name=self.name,
            state=CapabilityState.SUCCEEDED,
            source=source,
            observations=observations,
            annotated_image=result.annotated_image,
        )

