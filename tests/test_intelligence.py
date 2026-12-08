from pathlib import Path
import unittest

import numpy as np

from src.capabilities.object_detection.yolo_adapter import YoloDetectionCapability
from src.detection.yolo_detector import Detection, DetectionResult
from src.intelligence.confidence import assess_observation
from src.intelligence.orchestrator import RecognitionOrchestrator
from src.intelligence.results import (
    CapabilitySource,
    CapabilityState,
    ConfidenceStatus,
    Observation,
    RecognitionRequest,
)


class FakeDetector:
    model_path = Path("models/fake-yolo26n.pt")
    device = 0

    def __init__(self, detections):
        self._detections = detections
        self.calls = []

    def detect(self, image_reference):
        self.calls.append(image_reference)
        return DetectionResult(
            detections=tuple(self._detections),
            annotated_image=np.zeros((8, 12, 3), dtype=np.uint8),
        )


class IntelligenceTests(unittest.TestCase):
    def test_observation_preserves_bilingual_labels_source_and_geometry(self):
        source = CapabilitySource("test", "test-model", "local:test", confidence_semantics="logit")
        observation = Observation(
            label_en="door",
            label_ar="باب",
            description_en="An open door.",
            description_ar="باب مفتوح.",
            confidence=2.75,
            bounding_box=(1, 2, 30, 40),
            image_reference="room.png",
            source=source,
        )

        self.assertEqual(observation.label_ar, "باب")
        self.assertEqual(observation.description_ar, "باب مفتوح.")
        self.assertEqual(observation.confidence, 2.75)  # Raw non-probability scores are allowed.
        self.assertEqual(observation.bounding_box, (1, 2, 30, 40))
        self.assertEqual(observation.image_reference, "room.png")
        self.assertIs(observation.source, source)

    def test_yolo_adapter_preserves_detector_output_and_metadata(self):
        detector = FakeDetector([Detection("bus", 0.881, (0, 10, 80, 90))])
        capability = YoloDetectionCapability(detector)

        output = capability.recognize(RecognitionRequest(image_reference=Path("bus.jpg")))

        item = output.observations[0]
        self.assertIs(output.state, CapabilityState.SUCCEEDED)
        self.assertEqual(item.label_en, "bus")
        self.assertEqual(item.confidence, 0.881)
        self.assertEqual(item.bounding_box, (0, 10, 80, 90))
        self.assertEqual(item.image_reference, Path("bus.jpg"))
        self.assertEqual(item.source.capability_name, "object_detection")
        self.assertEqual(item.source.model_name, "fake-yolo26n")
        self.assertEqual(item.source.device, "cuda:0")
        self.assertEqual(detector.calls, [Path("bus.jpg")])

    def test_confidence_is_assessed_only_with_model_specific_threshold(self):
        source = CapabilitySource("object_detection", "model-a", "local:a")
        observation = Observation(label_en="chair", confidence=0.7, source=source)

        unassessed = assess_observation(observation, {})
        accepted = assess_observation(observation, {("object_detection", "model-a"): 0.6})
        uncertain = assess_observation(observation, {("object_detection", "model-a"): 0.8})

        self.assertEqual(observation.confidence, 0.7)
        self.assertIs(unassessed.confidence_assessment.status, ConfidenceStatus.UNASSESSED)
        self.assertIs(accepted.confidence_assessment.status, ConfidenceStatus.ACCEPTED)
        self.assertIs(uncertain.confidence_assessment.status, ConfidenceStatus.UNCERTAIN)

    def test_orchestrator_returns_yolo_and_explicit_unavailable_capabilities(self):
        detector = FakeDetector([Detection("bus", 0.881, (0, 10, 80, 90))])
        capability = YoloDetectionCapability(detector)
        orchestrator = RecognitionOrchestrator([capability])

        response = orchestrator.recognize("bus.jpg")

        self.assertEqual(response.image_reference, "bus.jpg")
        self.assertEqual(len(response.observations), 1)
        self.assertEqual(response.observations[0].label_en, "bus")
        self.assertEqual(response.observations[0].confidence, 0.881)
        self.assertIs(
            response.observations[0].confidence_assessment.status,
            ConfidenceStatus.UNASSESSED,
        )
        self.assertEqual(response.annotated_image.shape, (8, 12, 3))
        states = {report.capability_name: report.state for report in response.capabilities}
        self.assertIs(states["object_detection"], CapabilityState.SUCCEEDED)
        self.assertIs(states["text_reading"], CapabilityState.UNAVAILABLE)
        self.assertIs(states["currency_recognition"], CapabilityState.UNAVAILABLE)

    def test_invalid_confidence_threshold_is_rejected(self):
        source = CapabilitySource("object_detection", "model-a", "local:a")
        observation = Observation(label_en="chair", confidence=0.7, source=source)

        with self.assertRaisesRegex(ValueError, "must be finite"):
            assess_observation(
                observation,
                {("object_detection", "model-a"): float("nan")},
            )


if __name__ == "__main__":
    unittest.main()
