"""YOLO26 object detection for Baseerah AI.

This module expects a YOLO26 weights file to already exist locally. It never
downloads weights automatically.

Python API:
    detector = YoloObjectDetector()
    result = detector.detect("path/to/image.jpg")
    print(result.detections)
    # result.annotated_image is a BGR NumPy array suitable for OpenCV/Streamlit.

Command line:
    python src/detection/yolo_detector.py path/to/image.jpg
    python src/detection/yolo_detector.py path/to/image.jpg --model models/yolo26n.pt
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


class DetectionError(RuntimeError):
    """Raised when a model cannot be loaded or an image cannot be processed."""


@dataclass(frozen=True)
class Detection:
    """One detected object, with its pixel bounding box in (x1, y1, x2, y2) order."""

    name: str
    confidence: float
    box: tuple[int, int, int, int]


@dataclass(frozen=True)
class DetectionResult:
    """Detections and the annotated image returned from one inference call."""

    detections: tuple[Detection, ...]
    annotated_image: np.ndarray  # OpenCV BGR image.
    output_path: Path | None = None


def default_model_path() -> Path:
    """Return the project-local location expected for the YOLO26 nano weights."""
    repository_root = Path(__file__).resolve().parents[2]
    return repository_root / "models" / "yolo26n.pt"


class YoloObjectDetector:
    """Load a local YOLO26 model and detect objects in image files.

    Args:
        model_path: Path to a locally available YOLO26 ``.pt`` weights file.
        confidence_threshold: Minimum confidence accepted by YOLO (0.0 to 1.0).
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        confidence_threshold: float = 0.25,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0")

        self.model_path = Path(model_path) if model_path else default_model_path()
        self.confidence_threshold = confidence_threshold
        self.device: int | str = 0 if torch.cuda.is_available() else "cpu"

        if not self.model_path.is_file():
            raise DetectionError(
                f"YOLO weights were not found: {self.model_path}\n"
                "Place a YOLO26 weights file there, or pass its location with "
                "model_path / --model. No weights were downloaded."
            )

        try:
            self.model = YOLO(str(self.model_path))
        except Exception as exc:
            raise DetectionError(
                f"Could not load YOLO model from '{self.model_path}': {exc}"
            ) from exc

    def detect(
        self,
        image_path: str | Path,
        output_path: str | Path | None = None,
    ) -> DetectionResult:
        """Detect objects in an image and optionally save the annotated result.

        The returned annotated image uses OpenCV's BGR channel order. Set
        ``output_path`` to save it; the parent folder is created if needed.
        """
        path = Path(image_path).expanduser()
        if not path.is_file():
            raise DetectionError(f"Image file does not exist: {path}")

        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise DetectionError(
                f"Could not decode image: {path}. Check that it is a valid, "
                "supported image file."
            )

        try:
            predictions = self.model.predict(
                source=image,
                device=self.device,
                conf=self.confidence_threshold,
                verbose=False,
            )
            if not predictions:
                raise DetectionError("The YOLO model returned no prediction result.")
            prediction = predictions[0]
            detections = self._read_detections(prediction)
            annotated_image = prediction.plot()
        except DetectionError:
            raise
        except Exception as exc:
            raise DetectionError(f"Object detection failed for '{path}': {exc}") from exc

        saved_path = Path(output_path).expanduser() if output_path else None
        if saved_path is not None:
            try:
                saved_path.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(saved_path), annotated_image):
                    raise DetectionError(f"OpenCV could not save image to: {saved_path}")
            except DetectionError:
                raise
            except Exception as exc:
                raise DetectionError(
                    f"Could not save annotated image to '{saved_path}': {exc}"
                ) from exc

        return DetectionResult(
            detections=tuple(detections),
            annotated_image=annotated_image,
            output_path=saved_path,
        )

    @staticmethod
    def _read_detections(prediction: object) -> list[Detection]:
        """Convert Ultralytics' box tensors into plain Python values."""
        boxes = prediction.boxes
        if boxes is None or len(boxes) == 0:
            return []

        coordinates = boxes.xyxy.cpu().tolist()
        class_ids = boxes.cls.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        names = prediction.names

        return [
            Detection(
                name=str(names[int(class_id)]),
                confidence=float(confidence),
                box=tuple(int(round(value)) for value in box),
            )
            for box, class_id, confidence in zip(
                coordinates, class_ids, confidences, strict=True
            )
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect objects with YOLO26.")
    parser.add_argument("image", help="path to the image to analyze")
    parser.add_argument(
        "--model",
        default=str(default_model_path()),
        help="local YOLO26 .pt weights path (default: models/yolo26n.pt)",
    )
    parser.add_argument(
        "--output",
        help="annotated image output path (default: <image>_annotated.<ext>)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="minimum detection confidence between 0 and 1 (default: 0.25)",
    )
    args = parser.parse_args()

    try:
        image = Path(args.image).expanduser()
        if not image.is_file():
            raise DetectionError(f"Image file does not exist: {image}")
        output = (
            Path(args.output).expanduser()
            if args.output
            else image.with_name(f"{image.stem}_annotated{image.suffix or '.jpg'}")
        )
        detector = YoloObjectDetector(args.model, args.confidence)
        result = detector.detect(image, output)
    except (DetectionError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Device: {'CUDA GPU 0' if detector.device == 0 else 'CPU'}")
    if result.detections:
        for item in result.detections:
            print(
                f"{item.name}: {item.confidence:.1%} "
                f"(box: {item.box})"
            )
    else:
        print("No objects detected above the confidence threshold.")
    print(f"Annotated image saved to: {result.output_path}")


if __name__ == "__main__":
    main()
