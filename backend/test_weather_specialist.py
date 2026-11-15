"""Tests for weather specialist routing, location extraction, and live data flow."""

import os
import unittest
from unittest.mock import AsyncMock, patch
import uuid

from fastapi.testclient import TestClient

from live_data import LiveDataResult
import main
from specialists import route_specialist
from websocket_test_utils import authenticated_websocket


class WeatherLocationExtractionTests(unittest.TestCase):
    def test_extract_location_from_natural_questions(self):
        cases = [
            (
                "What is the current weather and three-day forecast for Solapur, Maharashtra?",
                "Solapur, Maharashtra",
            ),
            (
                "What is the weather in Pune?",
                "Pune",
            ),
            (
                "Weather for Solapur",
                "Solapur",
            ),
            (
                "Current weather and forecast in Solapur, Maharashtra today",
                "Solapur, Maharashtra",
            ),
            (
                "Will it rain at Baramati tomorrow?",
                "Baramati",
            ),
            (
                "Solapur, Maharashtra weather forecast",
                "Solapur, Maharashtra",
            ),
        ]
        for question, expected in cases:
            with self.subTest(question=question):
                self.assertEqual(main._extract_location(question), expected)

    def test_extract_location_ignores_generic_farm_phrases(self):
        cases = [
            "What is the weather forecast for my farm?",
            "Will it rain at my farm today?",
            "What is the weather in my field?",
            "Tell me the weather for this crop",
        ]
        for question in cases:
            with self.subTest(question=question):
                self.assertIsNone(main._extract_location(question))

    def test_extract_location_handles_indic_queries(self):
        self.assertEqual(
            main._extract_location("सोलहपुर में मौसम कैसा है?"),
            "सोलहपुर",
        )
        self.assertEqual(
            main._extract_location("सोलापूर मध्ये हवामान काय आहे?"),
            "सोलापूर",
        )


class WeatherSpecialistRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_route_specialist_passes_location_to_get_weather(self):
        mock_result = LiveDataResult(
            status="success",
            data={
                "current": {"temperature_2m": 31.5},
                "daily": {"temperature_2m_max": [33.0, 32.0, 31.0]},
            },
            source="Open-Meteo",
            source_url="https://open-meteo.com/",
            retrieved_at="2026-10-29T12:00:00+00:00",
        )
        with patch("specialists.get_weather", new_callable=AsyncMock) as mock_get_weather:
            mock_get_weather.return_value = mock_result
            response = await route_specialist(
                intent="weather",
                language="English",
                draft_answer="Draft guidance",
                evidence=[],
                request_context={"location": "Solapur, Maharashtra"},
            )
            mock_get_weather.assert_awaited_once_with(
                None,
                None,
                location="Solapur, Maharashtra",
            )
            self.assertEqual(response.intent, "weather")
            self.assertEqual(response.live_data_status, "success")
            self.assertIn("Open-Meteo forecast", response.message)


MOCK_WEATHER_FORECAST = {
    "current": {
        "temperature_2m": 31.5,
        "relative_humidity_2m": 45,
        "precipitation": 0.0,
        "weather_code": 0,
    },
    "daily": {
        "time": ["2026-10-29", "2026-10-30", "2026-10-31"],
        "temperature_2m_max": [33.0, 32.5, 31.0],
        "temperature_2m_min": [21.0, 20.5, 19.5],
        "precipitation_probability_max": [10, 5, 0],
        "precipitation_sum": [0.0, 0.0, 0.0],
    },
}

MOCK_GEOCODING_RESULT = {
    "results": [
        {
            "name": "Solapur",
            "latitude": 17.6599,
            "longitude": 75.9064,
            "country_code": "IN",
        }
    ]
}


class WeatherChatIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.session_id = f"weather-session-{uuid.uuid4().hex[:8]}"
        self.env_patcher = patch.dict(
            os.environ,
            {"FARMSAATHI_WEATHER_API_URL": "https://api.open-meteo.com/v1/forecast"},
        )
        self.env_patcher.start()

        async def fake_weather_request(url, **kwargs):
            if "geocoding" in url:
                params = kwargs.get("params") or {}
                name = str(params.get("name") or "").casefold()
                if "solapur" in name or "pune" in name or "baramati" in name:
                    return MOCK_GEOCODING_RESULT
                return {"results": []}
            return MOCK_WEATHER_FORECAST

        self.request_patcher = patch(
            "live_data._request_json",
            new_callable=AsyncMock,
            side_effect=fake_weather_request,
        )
        self.request_patcher.start()
        self.client = TestClient(main.app)

    def tearDown(self):
        self.client.close()
        self.request_patcher.stop()
        self.env_patcher.stop()

    def test_chat_weather_query_for_solapur(self):
        with authenticated_websocket(self.client) as websocket:
            websocket.send_json({
                "question": "What is the current weather and three-day forecast for Solapur, Maharashtra?",
                "language": "English",
                "conversation_id": "weather-test-conv",
                "session_id": self.session_id,
            })
            response = websocket.receive_json()

        self.assertEqual(response["type"], "assistant_response")
        self.assertEqual(response["intent"], "weather")
        self.assertEqual(response["specialist"]["intent"], "weather")
        self.assertEqual(response["specialist"]["live_data_status"], "success")
        self.assertEqual(response["source"], "Open-Meteo")
        self.assertEqual(response["source_url"], "https://open-meteo.com/")
        self.assertIn("Open-Meteo forecast", response["message"])
        self.assertIn("current", response["message"])
        self.assertIn("daily", response["message"])

    def test_weather_missing_location_asks_for_village_or_district(self):
        with authenticated_websocket(self.client) as websocket:
            websocket.send_json({
                "question": "What is the current weather and irrigation advice for my farm?",
                "language": "English",
                "conversation_id": "weather-missing-loc",
                "session_id": self.session_id,
            })
            response = websocket.receive_json()

        self.assertEqual(response["type"], "assistant_response")
        self.assertEqual(response["intent"], "weather")
        self.assertEqual(response["specialist"]["live_data_status"], "location_required")
        self.assertIn("share your village or district name", response["message"])

    def test_weather_multi_turn_clarification_with_saved_crop(self):
        conv_id = "weather-turn-clarify"
        session_id = self.session_id
        with authenticated_websocket(self.client) as websocket:
            # Turn 1: Save crop profile
            websocket.send_json({
                "question": "My crop is tomato, soil is black soil, 20 days old.",
                "language": "English",
                "conversation_id": conv_id,
                "session_id": session_id,
            })
            resp1 = websocket.receive_json()
            self.assertEqual(resp1["type"], "assistant_response")

            # Turn 2: Farmer asks for weather & irrigation for their farm
            websocket.send_json({
                "question": "What is the current weather and irrigation advice for my farm?",
                "language": "English",
                "conversation_id": conv_id,
                "session_id": session_id,
            })
            resp2 = websocket.receive_json()
            self.assertEqual(resp2["intent"], "weather")
            self.assertEqual(resp2["specialist"]["live_data_status"], "location_required")
            self.assertIn("share your village or district name", resp2["message"])

            # Turn 3: Farmer provides location "Solapur"
            websocket.send_json({
                "question": "I am in Solapur",
                "language": "English",
                "conversation_id": conv_id,
                "session_id": session_id,
            })
            resp3 = websocket.receive_json()
            self.assertEqual(resp3["intent"], "weather")
            self.assertEqual(resp3["specialist"]["live_data_status"], "success")
            self.assertIn("Open-Meteo forecast", resp3["message"])
            self.assertIn("Irrigation Guidance for Tomato", resp3["message"])
            self.assertIn("Black Soil", resp3["message"])
            self.assertIn("20 days", resp3["message"])

    def test_weather_query_with_location_and_saved_tomato_profile(self):
        conv_id = "weather-direct-tomato"
        session_id = self.session_id
        with authenticated_websocket(self.client) as websocket:
            # Turn 1: Establish crop details
            websocket.send_json({
                "question": "My crop is tomato, soil is black soil, 20 days old.",
                "language": "English",
                "conversation_id": conv_id,
                "session_id": session_id,
            })
            _ = websocket.receive_json()

            # Turn 2: Ask weather and irrigation for Solapur
            websocket.send_json({
                "question": "What is the current weather and irrigation advice for Solapur?",
                "language": "English",
                "conversation_id": conv_id,
                "session_id": session_id,
            })
            resp = websocket.receive_json()
            self.assertEqual(resp["intent"], "weather")
            self.assertEqual(resp["specialist"]["live_data_status"], "success")
            self.assertIn("Open-Meteo forecast", resp["message"])
            self.assertIn("Irrigation Guidance for Tomato", resp["message"])
            self.assertIn("Black Soil", resp["message"])

    def test_weather_provider_failure_returns_limitation(self):
        with patch("live_data._request_json", new_callable=AsyncMock) as mock_request:
            mock_request.return_value = None
            with authenticated_websocket(self.client) as websocket:
                websocket.send_json({
                    "question": "What is the current weather in Solapur?",
                    "language": "English",
                    "conversation_id": "weather-provider-fail",
                    "session_id": self.session_id,
                })
                resp = websocket.receive_json()
            self.assertEqual(resp["intent"], "weather")
            self.assertEqual(resp["specialist"]["live_data_status"], "unavailable")
            self.assertIn("will not guess weather conditions", resp["message"])


if __name__ == "__main__":
    unittest.main()
