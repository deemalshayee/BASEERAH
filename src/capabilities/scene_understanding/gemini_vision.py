"""Question-driven image understanding using Google's official Gemini SDK.

The API key is loaded from ``GEMINI_API_KEY`` (including the project-root
``.env`` file) and is never included in results or error messages. This
capability returns a description, not a calibrated confidence score.
"""

from __future__ import annotations

import mimetypes
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

from src.capabilities.base import RecognitionCapability
from src.intelligence.results import (
    CapabilityOutput,
    CapabilitySource,
    CapabilityState,
    Observation,
    RecognitionRequest,
)

DEFAULT_MODEL_ID = "gemini-3.8-flash"
CAPABILITY_NAME = "scene_understanding"
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


class InvalidImageError(ValueError):
    """Raised for missing, unreadable, or unsupported image input."""


def _load_image(request: RecognitionRequest) -> tuple[bytes, str]:
    """Read and validate image input, returning bytes and their MIME type."""
    try:
        if request.image is not None:
            image = np.asarray(request.image)
            if image.size == 0 or image.ndim not in (2, 3):
                raise InvalidImageError("Image array is empty or has an unsupported shape.")
            if image.dtype != np.uint8:
                raise InvalidImageError("Image arrays must use uint8 pixel values.")
            success, encoded = cv2.imencode(".png", image)
            if not success:
                raise InvalidImageError("OpenCV could not encode the supplied image array.")
            payload = encoded.tobytes()
            mime_type = "image/png"
        else:
            path = Path(request.image_reference).expanduser()
            if not path.is_file():
                raise InvalidImageError("Image file does not exist or is not readable.")
            mime_type, _ = mimetypes.guess_type(path.name)
            if mime_type is None or not mime_type.startswith("image/"):
                raise InvalidImageError("The image file type is not supported.")
            payload = path.read_bytes()

        decoded = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if decoded is None or decoded.size == 0:
            raise InvalidImageError("The supplied file is not a readable image.")
    except InvalidImageError:
        raise
    except (cv2.error, OSError, TypeError, ValueError) as exc:
        raise InvalidImageError("The supplied image is invalid or could not be decoded.") from exc
    return payload, mime_type


def _language_for(request: RecognitionRequest) -> str:
    """Choose the response language from the explicit hint or question script."""
    if request.language:
        return "Arabic" if request.language.lower().startswith("ar") else "English"
    question = request.question or ""
    if any("\u0600" <= char <= "\u06ff" for char in question):
        return "Arabic"
    return "English"


def _failure_message(error: Exception) -> str:
    """Convert provider/transport exceptions to safe, useful messages."""
    status = getattr(error, "code", None) or getattr(error, "status_code", None)
    try:
        status = int(status)
    except (TypeError, ValueError):
        status = None

    error_text = str(error).lower()
    error_name = type(error).__name__.lower()
    if status == 429 or "resource_exhausted" in error_text or "rate limit" in error_text:
        return (
            "Gemini quota or rate limit reached for this model/API project. "
            "Check model access, project quota, and billing; free-tier access is not assumed."
        )
    if status in (401, 403) or "permission_denied" in error_text:
        return (
            "Gemini access was denied. Check the API key, model access, project quota, and billing."
        )
    if status == 404 or "not_found" in error_text:
        return "The configured Gemini model is unavailable or not enabled for this API project."
    if (
        isinstance(error, (TimeoutError, ConnectionError))
        or any(word in error_name for word in ("timeout", "connect", "network"))
        or any(word in error_text for word in ("network", "connection", "timed out"))
    ):
        return "Could not reach Gemini. Check the network connection and try again."
    return "Gemini request failed. Check API configuration and model availability, then try again."


class GeminiVisionCapability(RecognitionCapability):
    """Answer image questions in English or Arabic through Gemini Flash."""

    def __init__(
        self,
        *,
        model_id: str | None = None,
        client: Any | None = None,
        env_file: str | Path | None = None,
    ) -> None:
        self._env_file = Path(env_file) if env_file else REPOSITORY_ROOT / ".env"
        # Only environment values are loaded; neither values nor dotenv output are logged.
        load_dotenv(dotenv_path=self._env_file, override=False)
        configured_model = os.getenv("GEMINI_MODEL", "").strip()
        self.model_id = model_id or configured_model or DEFAULT_MODEL_ID
        self._client = client

    @property
    def name(self) -> str:
        return CAPABILITY_NAME

    @property
    def source(self) -> CapabilitySource:
        return CapabilitySource(
            capability_name=self.name,
            model_name=self.model_id,
            model_source="Google Gemini API via google-genai",
            confidence_semantics="No calibrated confidence score is returned",
        )

    def recognize(self, request: RecognitionRequest) -> CapabilityOutput:
        source = self.source
        if not request.question or not request.question.strip():
            return CapabilityOutput(
                capability_name=self.name,
                state=CapabilityState.FAILED,
                source=source,
                message="A question is required for scene understanding.",
            )

        try:
            image_bytes, mime_type = _load_image(request)
        except InvalidImageError as exc:
            return CapabilityOutput(
                capability_name=self.name,
                state=CapabilityState.FAILED,
                source=source,
                message=str(exc),
            )

        if self._client is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                return CapabilityOutput(
                    capability_name=self.name,
                    state=CapabilityState.UNAVAILABLE,
                    source=source,
                    message=(
                        "GEMINI_API_KEY is not set. Add it to the root .env file "
                        "or the process environment."
                    ),
                )
            try:
                self._client = genai.Client(api_key=api_key)
            except Exception as exc:
                return CapabilityOutput(
                    capability_name=self.name,
                    state=CapabilityState.FAILED,
                    source=source,
                    message=_failure_message(exc),
                )

        language = _language_for(request)
        prompt = (
            f"Answer the user's question in {language}. Be concise and describe "
            "only what is visible; say when the image does not provide enough "
            f"evidence. User question: {request.question.strip()}"
        )
        try:
            response = self._client.models.generate_content(
                model=self.model_id,
                contents=[
                    prompt,
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                ],
            )
            answer = (response.text or "").strip()
        except Exception as exc:
            return CapabilityOutput(
                capability_name=self.name,
                state=CapabilityState.FAILED,
                source=source,
                message=_failure_message(exc),
            )

        if not answer:
            return CapabilityOutput(
                capability_name=self.name,
                state=CapabilityState.FAILED,
                source=source,
                message="Gemini returned an empty response for the image question.",
            )

        is_arabic = language == "Arabic"
        observation = Observation(
            label_en="Scene description",
            label_ar="وصف المشهد",
            description_en=answer if not is_arabic else None,
            description_ar=answer if is_arabic else None,
            category=self.name,
            confidence=None,
            source=source,
            image_reference=request.image_reference,
        )
        return CapabilityOutput(
            capability_name=self.name,
            state=CapabilityState.SUCCEEDED,
            source=source,
            observations=(observation,),
        )
