"""Automated tests for FarmSaathi Voice Routes and Audio Validation (Step 5)."""

import io
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient

import test_environment
from main import app
from voice_routes import _SARVAM_LANGUAGE_MAP


class VoiceRoutesIntegrationTests(unittest.TestCase):
    """Test suite for /voice/stt and /voice/tts format validation, limits, and error handling."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)

    def setUp(self):
        self.client = TestClient(app)

    def test_stt_rejects_empty_audio_file(self):
        """Verify that an empty uploaded audio file is rejected with HTTP 400."""
        with patch("voice_routes.os.getenv") as mock_env:
            mock_env.side_effect = lambda k, default="": "false" if k == "USE_MOCK_AI" else default
            files = {"file": ("empty.wav", io.BytesIO(b""), "audio/wav")}
            resp = self.client.post("/voice/stt", files=files)
            self.assertEqual(resp.status_code, 400)
            self.assertIn("empty", resp.json()["detail"].lower())

    def test_stt_rejects_unsupported_audio_formats(self):
        """Verify that non-audio and unsupported MIME types are rejected with HTTP 415."""
        with patch("voice_routes.os.getenv") as mock_env:
            mock_env.side_effect = lambda k, default="": "false" if k == "USE_MOCK_AI" else default

            unsupported_cases = [
                ("document.pdf", b"dummy PDF bytes", "application/pdf"),
                ("script.py", b"print('hello')", "text/x-python"),
                ("image.jpg", b"\xff\xd8\xff", "image/jpeg"),
                ("video.avi", b"RIFFavi", "video/x-msvideo"),
            ]
            for filename, content, content_type in unsupported_cases:
                files = {"file": (filename, io.BytesIO(content), content_type)}
                resp = self.client.post("/voice/stt", files=files)
                self.assertEqual(
                    resp.status_code,
                    415,
                    f"Expected 415 for unsupported format {content_type}",
                )
                self.assertIn("unsupported", resp.json()["detail"].lower())

    def test_stt_accepts_browser_recorded_mime_types(self):
        """Verify supported browser audio containers (WebM, Ogg, MP4, WAV) pass format validation."""
        supported_types = [
            ("recording.webm", "audio/webm"),
            ("recording.webm", "audio/webm;codecs=opus"),
            ("recording.ogg", "audio/ogg"),
            ("recording.ogg", "audio/ogg;codecs=opus"),
            ("recording.mp4", "audio/mp4"),
            ("recording.mp4", "audio/mp4;codecs=mp4a.40.2"),
            ("recording.wav", "audio/wav"),
        ]

        # In mock AI mode, valid audio passes format check and enters transcribe which returns 503
        for filename, content_type in supported_types:
            files = {"file": (filename, io.BytesIO(b"RIFFdummybytes1234567890"), content_type)}
            resp = self.client.post("/voice/stt", files=files)
            # Must NOT be 415 Unsupported Media Type
            self.assertNotEqual(
                resp.status_code,
                415,
                f"MIME type {content_type} should be accepted by /voice/stt",
            )
            # In mock environment, it will be 503 Mock AI
            self.assertIn(resp.status_code, (200, 502, 503))

    def test_stt_rejects_oversized_audio_files(self):
        """Verify audio files larger than 15 MB are rejected with HTTP 413."""
        with patch("voice_routes.os.getenv") as mock_env:
            mock_env.side_effect = lambda k, default="": "false" if k == "USE_MOCK_AI" else default

            oversized_bytes = b"0" * (15 * 1024 * 1024 + 1)
            files = {"file": ("giant.webm", io.BytesIO(oversized_bytes), "audio/webm")}
            resp = self.client.post("/voice/stt", files=files)
            self.assertEqual(resp.status_code, 413)
            self.assertIn("too large", resp.json()["detail"].lower())

    def test_tts_language_mapping_coverage(self):
        """Verify English, Hindi, Kannada, and Marathi language codes are properly mapped."""
        self.assertIn("en-in", _SARVAM_LANGUAGE_MAP)
        self.assertIn("hi-in", _SARVAM_LANGUAGE_MAP)
        self.assertIn("kn-in", _SARVAM_LANGUAGE_MAP)
        self.assertIn("mr-in", _SARVAM_LANGUAGE_MAP)

        self.assertEqual(_SARVAM_LANGUAGE_MAP["kannada"], "kn-IN")
        self.assertEqual(_SARVAM_LANGUAGE_MAP["hindi"], "hi-IN")
        self.assertEqual(_SARVAM_LANGUAGE_MAP["english"], "en-IN")
        self.assertEqual(_SARVAM_LANGUAGE_MAP["marathi"], "mr-IN")

    def test_tts_rejects_empty_text_and_invalid_language(self):
        """Verify /voice/tts rejects blank text (400) and unsupported language (400)."""
        with patch("voice_routes.os.getenv") as mock_env:
            mock_env.side_effect = lambda k, default="": "false" if k == "USE_MOCK_AI" else default

            # Blank text
            res1 = self.client.post(
                "/voice/tts", json={"text": "   ", "language_code": "hi-IN"}
            )
            self.assertEqual(res1.status_code, 400)

            # Unsupported language
            res2 = self.client.post(
                "/voice/tts", json={"text": "Hello", "language_code": "fr-FR"}
            )
            self.assertEqual(res2.status_code, 400)
            self.assertIn("supported languages", res2.json()["detail"].lower())


if __name__ == "__main__":
    unittest.main()
