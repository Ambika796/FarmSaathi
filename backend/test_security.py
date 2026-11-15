"""Tests for FarmSaathi Security, Input Validation, and Rate Limiting (Weeks 5-6, Step 2)."""

import os
from unittest.mock import patch
import unittest

import test_environment
from fastapi import FastAPI, Depends, Request
from fastapi.testclient import TestClient

from security import (
    MAX_QUESTION_LENGTH,
    MAX_IDENTIFIER_LENGTH,
    SlidingWindowRateLimiter,
    check_voice_rate_limit,
    parse_rate_limit,
    validate_and_clean_question,
    validate_identifier,
    voice_rate_limiter,
)
from voice_routes import router as voice_router
from websocket_test_utils import authenticated_websocket


class InputValidationTests(unittest.TestCase):
    """Test question and identifier input validation."""

    def test_normal_questions_in_all_supported_languages(self):
        """Verify standard agricultural questions in English, Hindi, Kannada, and Marathi pass cleanly."""
        questions = {
            "English": "How often should I water my tomato crop in red soil?",
            "Hindi": "मेरी कपास की फसल में कीट लग रहे हैं, क्या करें?",
            "Kannada": "ನನ್ನ ಬೆಳೆಯ ಎಲೆಗಳು ಹಳದಿಯಾಗುತ್ತಿವೆ, ಏನು ಮಾಡಬೇಕು?",
            "Marathi": "कापसावरील माव्याचे नियंत्रण कसे करावे?",
        }
        for lang, q in questions.items():
            cleaned, err = validate_and_clean_question(q)
            self.assertIsNone(err, f"Failed on valid {lang} input: {err}")
            self.assertEqual(cleaned, q)

    def test_empty_and_whitespace_only_questions(self):
        """Verify empty and whitespace-only questions are rejected with friendly messages."""
        for empty_val in ("", "   ", "\t\t", "\n\n   \n", None, 12345, []):
            cleaned, err = validate_and_clean_question(empty_val)
            self.assertIsNone(cleaned)
            self.assertIsNotNone(err)
            self.assertIn("question", err.lower())

    def test_whitespace_normalization(self):
        """Verify safe whitespace collapsing (multiple spaces, newlines, tabs) into a single space."""
        raw = "   How   often   \n\n  should  I    water   \t  cotton?   "
        cleaned, err = validate_and_clean_question(raw)
        self.assertIsNone(err)
        self.assertEqual(cleaned, "How often should I water cotton?")

    def test_oversized_question_rejection(self):
        """Verify questions exceeding 1000 characters are rejected."""
        exact_1000 = "a" * MAX_QUESTION_LENGTH
        cleaned, err = validate_and_clean_question(exact_1000)
        self.assertIsNone(err)
        self.assertEqual(len(cleaned), 1000)

        oversized = "a" * (MAX_QUESTION_LENGTH + 1)
        cleaned, err = validate_and_clean_question(oversized)
        self.assertIsNone(cleaned)
        self.assertIn("too long", err)
        self.assertIn("1000", err)

    def test_control_character_rejection(self):
        """Verify dangerous control characters (null bytes, escape sequences) are rejected."""
        dangerous_inputs = [
            "What is my crop?\x00",
            "Yellow leaves\x07alert",
            "Pest problem\x1b[31m",
            "Soil pH\x7fdelete",
            "Crop advice\x0bvertical",
        ]
        for bad_input in dangerous_inputs:
            cleaned, err = validate_and_clean_question(bad_input)
            self.assertIsNone(cleaned)
            self.assertIn("control characters", err)

    def test_safe_tabs_and_newlines_are_normalized(self):
        """Verify standard tabs and newlines in multi-line user queries are safely normalized."""
        multiline = "My crop is tomato.\nSoil is black clay.\nWhat fertilizer should I apply?"
        cleaned, err = validate_and_clean_question(multiline)
        self.assertIsNone(err)
        self.assertEqual(
            cleaned,
            "My crop is tomato. Soil is black clay. What fertilizer should I apply?",
        )

    def test_valid_identifier_patterns(self):
        """Verify valid UUIDs, frontend identifiers, timestamps, and default conversation IDs pass."""
        valid_ids = [
            "09cdfb6f-4d5f-40d1-871a-543814afc068",
            "farm-1793256977963-clikm2aid5o",
            "default",
            "chat_user_123",
            "session.2026-11-02",
            "farmer:karnataka:zone1",
        ]
        for vid in valid_ids:
            cleaned, err = validate_identifier(vid, "session_id")
            self.assertIsNone(err, f"Valid ID rejected: {vid} with {err}")
            self.assertEqual(cleaned, vid)

    def test_malformed_and_injection_identifiers_are_rejected(self):
        """Verify path traversal, injection punctuation, and empty/oversized IDs are rejected."""
        bad_ids = [
            ("", "empty"),
            ("   ", "whitespace"),
            ("x" * (MAX_IDENTIFIER_LENGTH + 1), "oversized"),
            ("../../etc/passwd", "path traversal dotdot"),
            ("session/one", "forward slash"),
            ("session\\one", "backward slash"),
            ("conv'; DROP TABLE messages;--", "SQL injection semicolon/quote"),
            ("<script>alert(1)</script>", "HTML tag"),
            ("session%00null", "percent symbol"),
            ("session\x00", "null byte"),
            ("session`cmd`", "backtick"),
            (None, "none type"),
            (12345, "number type"),
        ]
        for bad_id, reason in bad_ids:
            cleaned, err = validate_identifier(bad_id, "conversation_id")
            self.assertIsNone(cleaned, f"Should reject {reason}: {bad_id}")
            self.assertIsNotNone(err)


class RateLimiterTests(unittest.TestCase):
    """Test rate limiting logic, HTTP 429 status, and Retry-After header."""

    def test_sliding_window_rate_limiter_unit(self):
        """Verify unit behavior of SlidingWindowRateLimiter."""
        limiter = SlidingWindowRateLimiter(max_requests=3, window_seconds=60, name="test")
        key = "client-1"

        # 3 allowed
        self.assertTrue(limiter.is_allowed(key)[0])
        self.assertTrue(limiter.is_allowed(key)[0])
        self.assertTrue(limiter.is_allowed(key)[0])

        # 4th rejected
        allowed, retry_after = limiter.is_allowed(key)
        self.assertFalse(allowed)
        self.assertGreaterEqual(retry_after, 1)

        # Different key is still allowed
        self.assertTrue(limiter.is_allowed("client-2")[0])

        # Reset allows again
        limiter.reset()
        self.assertTrue(limiter.is_allowed(key)[0])

    def test_parse_rate_limit_configurations(self):
        """Verify parsing of environment rate limit strings."""
        self.assertEqual(parse_rate_limit("10/minute", 20, 60), (10, 60))
        self.assertEqual(parse_rate_limit("5/second", 20, 60), (5, 1))
        self.assertEqual(parse_rate_limit("100/hour", 20, 60), (100, 3600))
        self.assertEqual(parse_rate_limit("50/30", 20, 60), (50, 30))
        self.assertEqual(parse_rate_limit("15", 20, 60), (15, 60))
        self.assertEqual(parse_rate_limit("", 20, 60), (20, 60))
        self.assertEqual(parse_rate_limit("invalid/str", 20, 60), (20, 60))

    def test_http_rate_limit_429_response(self):
        """Verify HTTP endpoints return status 429 and Retry-After header when limit exceeded."""
        test_app = FastAPI()
        test_limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60, name="http_test")

        async def dep_test(request: Request):
            from security import _get_client_ip
            ip = _get_client_ip(request)
            allowed, retry_after = test_limiter.is_allowed(ip)
            if not allowed:
                from fastapi import HTTPException
                raise HTTPException(
                    status_code=429,
                    detail="Too many requests. Please wait.",
                    headers={"Retry-After": str(retry_after)},
                )

        @test_app.get("/test-rate", dependencies=[Depends(dep_test)])
        def endpoint():
            return {"status": "ok"}

        client = TestClient(test_app)

        # First 2 requests succeed
        res1 = client.get("/test-rate")
        self.assertEqual(res1.status_code, 200)
        res2 = client.get("/test-rate")
        self.assertEqual(res2.status_code, 200)

        # 3rd request is rate limited
        res3 = client.get("/test-rate")
        self.assertEqual(res3.status_code, 429)
        self.assertIn("Retry-After", res3.headers)
        self.assertIn("Too many requests", res3.json()["detail"])


class VoiceSecurityTests(unittest.TestCase):
    """Test voice endpoint security and sanitized error responses."""

    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(voice_router)
        self.client = TestClient(self.app)
        voice_rate_limiter.reset()

    def test_tts_rejects_empty_text(self):
        """Verify TTS endpoint validates input and rejects empty text with 400."""
        with patch.dict(os.environ, {"USE_MOCK_AI": "false"}):
            res = self.client.post("/voice/tts", json={"text": "", "language_code": "hi-IN"})
            self.assertEqual(res.status_code, 400)
            self.assertIn("provide text", res.json()["detail"].lower())

    def test_tts_rejects_unsupported_language(self):
        """Verify TTS endpoint rejects unsupported languages with clear list."""
        with patch.dict(os.environ, {"USE_MOCK_AI": "false"}):
            res = self.client.post("/voice/tts", json={"text": "Hello", "language_code": "fr-FR"})
            self.assertEqual(res.status_code, 400)
            self.assertIn("Supported languages", res.json()["detail"])

    def test_tts_sanitized_502_error_response_never_leaks_secrets(self):
        """Verify that when Sarvam TTS fails, raw stack traces, API keys, and paths are not leaked."""
        with patch.dict(os.environ, {"USE_MOCK_AI": "false", "SARVAM_API_KEY": "dummy_secret_api_key_12345"}):
            with patch("voice_routes.get_sarvam_client") as mock_get_client:
                # Simulate upstream exception containing sensitive request URL with token
                mock_client = mock_get_client.return_value
                mock_client.text_to_speech.convert.side_effect = Exception(
                    "ConnectionError to https://api.sarvam.ai/v1/tts?key=dummy_secret_api_key_12345 at /var/app/backend"
                )

                res = self.client.post(
                    "/voice/tts",
                    json={"text": "पिकाला पाणी कधी द्यावे?", "language_code": "mr-IN"},
                )
                self.assertEqual(res.status_code, 502)
                detail = res.json()["detail"]
                # Must be a clean, generic message
                self.assertEqual(detail, "Text-to-speech failed. Please try again later.")
                # Must never contain internal paths or the secret key
                self.assertNotIn("dummy_secret", detail)
                self.assertNotIn("/var/app", detail)
                self.assertNotIn("ConnectionError", detail)

    def test_stt_sanitized_502_error_response_never_leaks_secrets(self):
        """Verify that when Sarvam STT fails, raw exception details and secrets are not leaked."""
        with patch.dict(os.environ, {"USE_MOCK_AI": "false", "SARVAM_API_KEY": "dummy_secret_api_key_12345"}):
            with patch("voice_routes.get_sarvam_client") as mock_get_client:
                mock_client = mock_get_client.return_value
                mock_client.speech_to_text.transcribe.side_effect = Exception(
                    "Upstream timeout from https://api.sarvam.ai with auth Bearer secret_token_xyz"
                )

                # Send a valid small WAV header
                dummy_wav = b"RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x44\xac\x00\x00\x88\x58\x01\x00\x02\x00\x10\x00data\x00\x00\x00\x00"
                res = self.client.post(
                    "/voice/stt",
                    files={"file": ("test.wav", dummy_wav, "audio/wav")},
                )
                self.assertEqual(res.status_code, 502)
                detail = res.json()["detail"]
                self.assertIn("Speech recognition failed", detail)
                self.assertNotIn("secret_token_xyz", detail)
                self.assertNotIn("Upstream timeout", detail)


class WebSocketSecurityTests(unittest.TestCase):
    """Test WebSocket input validation and throttling through the live FastAPI app."""

    def setUp(self):
        import main
        from security import ws_message_rate_limiter, ws_connect_rate_limiter
        self.app = main.app
        self.client = TestClient(self.app)
        ws_message_rate_limiter.reset()
        ws_connect_rate_limiter.reset()

    def test_websocket_oversized_question_returns_error_and_stays_open(self):
        """Verify WebSocket rejects questions > 1000 characters without closing."""
        with authenticated_websocket(self.client) as ws:
            ws.send_json({
                "question": "x" * 1005,
                "language": "English",
                "conversation_id": "test-sec-chat",
            })
            resp = ws.receive_json()
            self.assertEqual(resp["type"], "error")
            self.assertIn("too long", resp["message"])

            # Verify socket is still healthy and responsive
            ws.send_json({
                "question": "",
                "language": "English",
                "conversation_id": "test-sec-chat",
            })
            resp2 = ws.receive_json()
            self.assertEqual(resp2["type"], "error")
            self.assertIn("Please enter a farming question", resp2["message"])

    def test_websocket_control_characters_rejected(self):
        """Verify WebSocket rejects control character inputs safely."""
        with authenticated_websocket(self.client) as ws:
            ws.send_json({
                "question": "What is my crop?\x00",
                "language": "English",
            })
            resp = ws.receive_json()
            self.assertEqual(resp["type"], "error")
            self.assertIn("control characters", resp["message"])

    def test_websocket_invalid_identifier_rejected(self):
        """Verify WebSocket rejects malicious conversation IDs."""
        with authenticated_websocket(self.client) as ws:
            ws.send_json({
                "question": "How to water wheat?",
                "conversation_id": "../../etc/passwd",
            })
            resp = ws.receive_json()
            self.assertEqual(resp["type"], "error")
            self.assertIn("Invalid conversation_id", resp["message"])

    def test_websocket_message_rate_limiting(self):
        """Verify WebSocket returns rate_limited error when flooded."""
        from security import ws_message_rate_limiter
        ws_message_rate_limiter.max_requests = 2
        try:
            with authenticated_websocket(self.client) as ws:
                # 1st request (empty question returns regular validation error)
                ws.send_json({"question": ""})
                r1 = ws.receive_json()
                self.assertEqual(r1["type"], "error")
                self.assertNotEqual(r1.get("code"), "rate_limited")

                # 2nd request
                ws.send_json({"question": ""})
                r2 = ws.receive_json()
                self.assertEqual(r2["type"], "error")

                # 3rd request should hit rate limit
                ws.send_json({"question": ""})
                r3 = ws.receive_json()
                self.assertEqual(r3["type"], "error")
                self.assertEqual(r3.get("code"), "rate_limited")
                self.assertIn("Rate limit exceeded", r3["message"])
        finally:
            ws_message_rate_limiter.max_requests = 60
            ws_message_rate_limiter.reset()


if __name__ == "__main__":
    unittest.main()
