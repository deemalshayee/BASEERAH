import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.capabilities.scene_understanding.gemini_vision import (
    DEFAULT_MODEL_ID,
    GeminiVisionCapability,
)
from src.intelligence.orchestrator import RecognitionOrchestrator
from src.intelligence.results import (
    CapabilityState,
    RecognitionRequest,
)


class ProviderError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class GeminiVisionTests(unittest.TestCase):
    def make_capability(self, response_text="A red cup.", side_effect=None, model_id=None):
        client = Mock()
        if side_effect is not None:
            client.models.generate_content.side_effect = side_effect
        else:
            client.models.generate_content.return_value = Mock(text=response_text)
        capability = GeminiVisionCapability(
            model_id=model_id,
            client=client,
            env_file=Path(tempfile.gettempdir()) / "baseerah-test-no-secrets.env",
        )
        return capability, client

    @staticmethod
    def make_request(question="What is in the picture?", language=None):
        return RecognitionRequest(
            image_reference="memory-image.png",
            image=np.zeros((12, 16, 3), dtype=np.uint8),
            language=language,
            question=question,
        )

    def test_english_question_returns_structured_result_without_confidence(self):
        capability, client = self.make_capability("A red cup is on a table.")

        output = capability.recognize(self.make_request())

        self.assertIs(output.state, CapabilityState.SUCCEEDED)
        self.assertEqual(output.capability_name, "scene_understanding")
        self.assertEqual(len(output.observations), 1)
        item = output.observations[0]
        self.assertEqual(item.label_en, "Scene description")
        self.assertEqual(item.label_ar, "وصف المشهد")
        self.assertEqual(item.description_en, "A red cup is on a table.")
        self.assertIsNone(item.description_ar)
        self.assertIsNone(item.confidence)
        self.assertEqual(item.image_reference, "memory-image.png")
        self.assertEqual(item.source.model_name, DEFAULT_MODEL_ID)
        self.assertEqual(item.source.capability_name, "scene_understanding")
        self.assertIsNone(item.confidence_assessment)
        self.assertIn("English", client.models.generate_content.call_args.kwargs["contents"][0])

    def test_arabic_question_returns_arabic_description(self):
        capability, client = self.make_capability("كوب أحمر على الطاولة.")

        output = capability.recognize(
            self.make_request("ماذا يوجد في الصورة؟", language="ar")
        )

        item = output.observations[0]
        self.assertEqual(item.description_ar, "كوب أحمر على الطاولة.")
        self.assertIsNone(item.description_en)
        self.assertIn("Arabic", client.models.generate_content.call_args.kwargs["contents"][0])

    def test_model_id_can_be_set_through_environment(self):
        with patch.dict(os.environ, {"GEMINI_MODEL": "custom-flash-model"}):
            capability = GeminiVisionCapability(
                client=Mock(),
                env_file=Path(tempfile.gettempdir()) / "baseerah-test-no-secrets.env",
            )
        self.assertEqual(capability.source.model_name, "custom-flash-model")

    def test_empty_model_setting_uses_flash_default(self):
        with patch.dict(os.environ, {"GEMINI_MODEL": ""}):
            capability = GeminiVisionCapability(
                client=Mock(),
                env_file=Path(tempfile.gettempdir()) / "baseerah-test-no-secrets.env",
            )
        self.assertEqual(capability.source.model_name, DEFAULT_MODEL_ID)

    def test_missing_key_is_explicit_and_does_not_create_client(self):
        capability = GeminiVisionCapability(
            env_file=Path(tempfile.gettempdir()) / "baseerah-test-no-secrets.env"
        )
        with patch.dict(os.environ, {}, clear=True), patch(
            "src.capabilities.scene_understanding.gemini_vision.genai.Client"
        ) as client_factory:
            output = capability.recognize(self.make_request())

        self.assertIs(output.state, CapabilityState.UNAVAILABLE)
        self.assertIn("GEMINI_API_KEY", output.message)
        client_factory.assert_not_called()

    def test_missing_question_is_a_clear_failure(self):
        capability, client = self.make_capability()

        output = capability.recognize(self.make_request(question="  "))

        self.assertIs(output.state, CapabilityState.FAILED)
        self.assertIn("question is required", output.message.lower())
        client.models.generate_content.assert_not_called()

    def test_invalid_image_is_a_clear_failure_and_does_not_call_api(self):
        capability, client = self.make_capability()
        request = RecognitionRequest(
            image_reference="missing-image-not-a-real-file.png",
            question="What is this?",
        )

        output = capability.recognize(request)

        self.assertIs(output.state, CapabilityState.FAILED)
        self.assertIn("Image file does not exist", output.message)
        client.models.generate_content.assert_not_called()

    def test_corrupt_image_is_rejected_before_api_call(self):
        capability, client = self.make_capability()
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "corrupt.png"
            image_path.write_bytes(b"not an image")
            output = capability.recognize(
                RecognitionRequest(image_reference=image_path, question="Describe this.")
            )

        self.assertIs(output.state, CapabilityState.FAILED)
        self.assertIn("not a readable image", output.message)
        client.models.generate_content.assert_not_called()

    def test_rate_limit_message_covers_quota_without_exposing_provider_error(self):
        secret_like_text = "AIza-not-a-real-key-do-not-return-this"
        capability, _ = self.make_capability(
            side_effect=ProviderError(429, f"RESOURCE_EXHAUSTED {secret_like_text}")
        )

        output = capability.recognize(self.make_request())

        self.assertIs(output.state, CapabilityState.FAILED)
        self.assertIn("quota or rate limit", output.message)
        self.assertIn("free-tier access is not assumed", output.message)
        self.assertNotIn(secret_like_text, output.message)

    def test_model_access_error_is_reported_safely(self):
        capability, _ = self.make_capability(side_effect=ProviderError(404, "model not found"))

        output = capability.recognize(self.make_request())

        self.assertIs(output.state, CapabilityState.FAILED)
        self.assertIn("model is unavailable", output.message)

    def test_network_error_is_reported_safely(self):
        capability, _ = self.make_capability(side_effect=ConnectionError("network down"))

        output = capability.recognize(self.make_request())

        self.assertIs(output.state, CapabilityState.FAILED)
        self.assertIn("network connection", output.message)

    def test_orchestrator_passes_optional_question_and_keeps_compatibility(self):
        capability, _ = self.make_capability("A red cup.")
        orchestrator = RecognitionOrchestrator([capability])

        response = orchestrator.recognize(
            "memory-image.png",
            image=np.zeros((12, 16, 3), dtype=np.uint8),
            question="What is this?",
            requested_capabilities=["scene_understanding"],
        )
        old_style_response = orchestrator.recognize(
            "memory-image.png",
            image=np.zeros((12, 16, 3), dtype=np.uint8),
            requested_capabilities=["scene_understanding"],
        )

        self.assertEqual(response.observations[0].description_en, "A red cup.")
        self.assertIs(response.observations[0].confidence, None)
        self.assertEqual(len(old_style_response.observations), 0)
        self.assertIs(old_style_response.capabilities[0].state, CapabilityState.FAILED)


if __name__ == "__main__":
    unittest.main()
