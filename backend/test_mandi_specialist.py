"""Offline unit tests for FarmSaathi's live mandi-price specialist and adapter."""

import os
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from live_data import (
    LiveDataResult,
    _configured_https_url,
    extract_mandi_entities,
    get_mandi_prices,
    normalize_commodity,
)
from specialists import route_specialist


class MandiEntityExtractionTests(unittest.TestCase):
    def test_extract_english_market_state_and_commodity(self) -> None:
        """Extract commodity, state, and market from common English questions."""
        cases = [
            (
                "What is the cotton price in Solapur, Maharashtra?",
                ("Cotton", "Maharashtra", "Solapur"),
            ),
            (
                "Tell me today's wheat mandi rate in Pune, Maharashtra.",
                ("Wheat", "Maharashtra", "Pune"),
            ),
            (
                "What is the tomato price?",
                ("Tomato", None, None),
            ),
            (
                "What is the onion rate in Nashik?",
                ("Onion", None, "Nashik"),
            ),
            (
                "What is the soybean price in Gujarat?",
                ("Soyabean", "Gujarat", None),
            ),
        ]
        for query, expected in cases:
            with self.subTest(query=query):
                self.assertEqual(extract_mandi_entities(query), expected)

    def test_extract_indic_wording_marathi_and_hindi(self) -> None:
        """Extract commodity, state, and market from common Marathi and Hindi queries."""
        cases = [
            (
                "सोलापुर, महाराष्ट्र में कपास का भाव क्या है?",
                ("Cotton", "Maharashtra", "Solapur"),
            ),
            (
                "सोलापूर, महाराष्ट्र मध्ये कापसाचा बाजार भाव काय आहे?",
                ("Cotton", "Maharashtra", "Solapur"),
            ),
            (
                "पुण्यात गव्हाचा भाव काय आहे?",
                ("Wheat", None, "Pune"),
            ),
            (
                "महाराष्ट्र मध्ये कांद्याचा भाव सांगा",
                ("Onion", "Maharashtra", None),
            ),
        ]
        for query, expected in cases:
            with self.subTest(query=query):
                self.assertEqual(extract_mandi_entities(query), expected)

    def test_ambiguous_locations_leave_unknown_values_unset(self) -> None:
        """Do not guess market or state when phrasing is ambiguous."""
        ambiguous_cases = [
            ("What is the price of cotton near the river?", ("Cotton", None, None)),
            ("What is today's mandi price in my area?", (None, None, None)),
            ("What is the mandi rate for wheat in my field?", ("Wheat", None, None)),
            ("Tell me the price for this crop", (None, None, None)),
            ("Tell me the rate in Maharashtra", (None, "Maharashtra", None)),
        ]
        for query, expected in ambiguous_cases:
            with self.subTest(query=query):
                self.assertEqual(extract_mandi_entities(query), expected)

    def test_commodity_aliases_normalize_to_agmarknet_canonical_names(self) -> None:
        """Unambiguous commodity aliases are normalized to official AGMARKNET names."""
        aliases = [
            ("cotton", "Cotton"),
            ("कपास", "Cotton"),
            ("कापूस", "Cotton"),
            ("wheat", "Wheat"),
            ("गेहूँ", "Wheat"),
            ("गहू", "Wheat"),
            ("tomato", "Tomato"),
            ("टमाटर", "Tomato"),
            ("onion", "Onion"),
            ("कांदा", "Onion"),
            ("potato", "Potato"),
            ("आलू", "Potato"),
            ("soybean", "Soyabean"),
            ("maize", "Maize"),
            ("sugarcane", "Sugarcane"),
            ("groundnut", "Groundnut"),
        ]
        for alias, expected in aliases:
            with self.subTest(alias=alias):
                self.assertEqual(normalize_commodity(alias), expected)

        self.assertIsNone(normalize_commodity(None))
        self.assertIsNone(normalize_commodity(""))
        self.assertIsNone(normalize_commodity("   "))


class MandiAdapterUnitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.sample_records = [
            {
                "state": "Maharashtra",
                "district": "Solapur",
                "market": "Solapur",
                "commodity": "Cotton",
                "variety": "Medium Staple",
                "arrival_date": "29/10/2026",
                "min_price": "7100",
                "max_price": "7800",
                "modal_price": "7500",
            }
        ]

    async def test_unconfigured_when_url_missing(self) -> None:
        """Missing or empty Mandi API URL returns unconfigured status and never invents prices."""
        with patch.dict(
            os.environ,
            {"FARMSAATHI_MANDI_API_URL": "", "FARMSAATHI_MANDI_API_KEY": "valid-key"},
            clear=False,
        ):
            result = await get_mandi_prices("Cotton")
            self.assertEqual(result.status, "unconfigured")
            self.assertIsNone(result.data)
            self.assertIn("Configure the official data.gov.in endpoint", result.message or "")

    async def test_unconfigured_when_api_key_missing(self) -> None:
        """Missing or empty API key returns unconfigured status and never invents prices."""
        with patch.dict(
            os.environ,
            {
                "FARMSAATHI_MANDI_API_URL": "https://api.data.gov.in/resource/test-resource",
                "FARMSAATHI_MANDI_API_KEY": "",
            },
            clear=False,
        ):
            result = await get_mandi_prices("Cotton")
            self.assertEqual(result.status, "unconfigured")
            self.assertIsNone(result.data)
            self.assertIn("Configure the official data.gov.in endpoint", result.message or "")

    async def test_missing_commodity_returns_invalid_request(self) -> None:
        """Missing or non-string commodity returns invalid_request status."""
        with patch.dict(
            os.environ,
            {
                "FARMSAATHI_MANDI_API_URL": "https://api.data.gov.in/resource/test-resource",
                "FARMSAATHI_MANDI_API_KEY": "valid-key",
            },
            clear=False,
        ):
            for empty_commodity in [None, "", "   ", 12345]:
                with self.subTest(commodity=empty_commodity):
                    result = await get_mandi_prices(empty_commodity)  # type: ignore[arg-type]
                    self.assertEqual(result.status, "invalid_request")
                    self.assertIsNone(result.data)
                    self.assertEqual(
                        result.message,
                        "A commodity is required to look up mandi prices.",
                    )

    async def test_http_failure_returns_unavailable(self) -> None:
        """HTTP error from data.gov.in returns safe unavailable result without raising unhandled exceptions."""
        def error_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="Internal Server Error")

        async with httpx.AsyncClient(transport=httpx.MockTransport(error_handler)) as mock_client:
            with patch.dict(
                os.environ,
                {
                    "FARMSAATHI_MANDI_API_URL": "https://api.data.gov.in/resource/test-resource",
                    "FARMSAATHI_MANDI_API_KEY": "valid-key",
                },
                clear=False,
            ):
                result = await get_mandi_prices("Cotton", client=mock_client)
                self.assertEqual(result.status, "unavailable")
                self.assertIsNone(result.data)
                self.assertEqual(
                    result.message,
                    "The configured mandi service returned no usable records.",
                )

    async def test_malformed_json_returns_unavailable(self) -> None:
        """Non-dict JSON or invalid records structure returns safe unavailable result."""
        for bad_payload in [{"records": "invalid_type"}, {"error": "unexpected_schema"}, []]:
            def bad_json_handler(request: httpx.Request) -> httpx.Response:
                return httpx.Response(200, json=bad_payload)

            async with httpx.AsyncClient(transport=httpx.MockTransport(bad_json_handler)) as mock_client:
                with patch.dict(
                    os.environ,
                    {
                        "FARMSAATHI_MANDI_API_URL": "https://api.data.gov.in/resource/test-resource",
                        "FARMSAATHI_MANDI_API_KEY": "valid-key",
                    },
                    clear=False,
                ):
                    result = await get_mandi_prices("Cotton", client=mock_client)
                    self.assertEqual(result.status, "unavailable")
                    self.assertIsNone(result.data)

    async def test_empty_records_returns_unavailable(self) -> None:
        """When data.gov.in returns zero matching records, a safe unavailable result is returned."""
        def empty_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"records": []})

        async with httpx.AsyncClient(transport=httpx.MockTransport(empty_handler)) as mock_client:
            with patch.dict(
                os.environ,
                {
                    "FARMSAATHI_MANDI_API_URL": "https://api.data.gov.in/resource/test-resource",
                    "FARMSAATHI_MANDI_API_KEY": "valid-key",
                },
                clear=False,
            ):
                result = await get_mandi_prices("Cotton", state="Goa", client=mock_client)
                self.assertEqual(result.status, "unavailable")
                self.assertIsNone(result.data)
                self.assertEqual(
                    result.message,
                    "No mandi records matched the requested filters.",
                )

    async def test_success_preserves_market_and_price_fields(self) -> None:
        """Valid mocked AGMARKNET JSON response returns success and preserves market and price fields."""
        def success_handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.params["api-key"], "valid-key")
            self.assertEqual(request.url.params["filters[commodity]"], "Cotton")
            self.assertEqual(request.url.params["filters[state]"], "Maharashtra")
            self.assertEqual(request.url.params["filters[market]"], "Solapur")
            return httpx.Response(200, json={"records": self.sample_records})

        async with httpx.AsyncClient(transport=httpx.MockTransport(success_handler)) as mock_client:
            with patch.dict(
                os.environ,
                {
                    "FARMSAATHI_MANDI_API_URL": "https://api.data.gov.in/resource/test-resource",
                    "FARMSAATHI_MANDI_API_KEY": "valid-key",
                },
                clear=False,
            ):
                result = await get_mandi_prices(
                    "Cotton",
                    state="Maharashtra",
                    market="Solapur",
                    client=mock_client,
                )
                self.assertEqual(result.status, "success")
                self.assertEqual(result.source, "Configured data.gov.in mandi data")
                self.assertEqual(result.source_url, "https://data.gov.in/")
                self.assertIsNotNone(result.retrieved_at)
                self.assertEqual(result.data, self.sample_records)
                self.assertEqual(result.data[0]["market"], "Solapur")
                self.assertEqual(result.data[0]["modal_price"], "7500")
                self.assertEqual(result.data[0]["min_price"], "7100")
                self.assertEqual(result.data[0]["max_price"], "7800")

    async def test_adapter_normalizes_lowercase_commodity(self) -> None:
        """get_mandi_prices normalizes lowercase 'cotton' to official 'Cotton' for data.gov.in."""
        def handler(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.url.params["filters[commodity]"], "Cotton")
            return httpx.Response(200, json={"records": self.sample_records})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_client:
            with patch.dict(
                os.environ,
                {
                    "FARMSAATHI_MANDI_API_URL": "https://api.data.gov.in/resource/test-resource",
                    "FARMSAATHI_MANDI_API_KEY": "valid-key",
                },
                clear=False,
            ):
                result = await get_mandi_prices("cotton", client=mock_client)
                self.assertEqual(result.status, "success")

    async def test_invalid_records_without_price_returns_unavailable(self) -> None:
        """When records contain corrupt or missing price data, a safe unavailable result is returned."""
        corrupt_records = [
            {"commodity": "Cotton", "market": "Solapur", "modal_price": "N/A", "min_price": None},
            {"commodity": "Cotton", "market": "", "modal_price": "0"},
            {"random_key": "unexpected_data"},
        ]

        def corrupt_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"records": corrupt_records})

        async with httpx.AsyncClient(transport=httpx.MockTransport(corrupt_handler)) as mock_client:
            with patch.dict(
                os.environ,
                {
                    "FARMSAATHI_MANDI_API_URL": "https://api.data.gov.in/resource/test-resource",
                    "FARMSAATHI_MANDI_API_KEY": "valid-key",
                },
                clear=False,
            ):
                result = await get_mandi_prices("Cotton", client=mock_client)
                self.assertEqual(result.status, "unavailable")
                self.assertIsNone(result.data)

    async def test_resource_id_fallback_when_url_unset(self) -> None:
        """When FARMSAATHI_MANDI_API_URL is unset, official data.gov.in resource ID is used."""
        requested_urls = []

        def capture_handler(request: httpx.Request) -> httpx.Response:
            requested_urls.append(str(request.url))
            return httpx.Response(200, json={"records": self.sample_records})

        async with httpx.AsyncClient(transport=httpx.MockTransport(capture_handler)) as mock_client:
            # Delete FARMSAATHI_MANDI_API_URL from environ, provide key
            env = {"FARMSAATHI_MANDI_API_KEY": "secret-api-key-12345"}
            with patch.dict(os.environ, env, clear=True):
                result = await get_mandi_prices("Cotton", district="Solapur", client=mock_client)
                self.assertEqual(result.status, "success")
                self.assertTrue(len(requested_urls) > 0)
                self.assertIn("https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070", requested_urls[0])
                # Ensure secret key is NEVER exposed in the result
                self.assertNotIn("secret-api-key-12345", str(result.data))
                self.assertNotIn("secret-api-key-12345", str(result.source_url or ""))

    def test_url_security_rules_reject_unsafe_urls(self) -> None:
        """Ensure HTTP, non-data.gov.in domains, and URLs with embedded credentials or queries are rejected."""
        unsafe_cases = [
            ("http://api.data.gov.in/resource/test", "insecure HTTP scheme"),
            ("https://thirdparty-mandi.com/api", "unrelated non-data.gov.in domain"),
            ("https://data.gov.in.attacker.org/api", "domain suffix spoofing"),
            ("https://admin:secret@api.data.gov.in/resource", "embedded credentials"),
            ("https://api.data.gov.in/resource?key=secret", "query string in base URL"),
        ]
        for url, reason in unsafe_cases:
            with self.subTest(reason=reason, url=url):
                with patch.dict(os.environ, {"FARMSAATHI_MANDI_API_URL": url}, clear=False):
                    validated = _configured_https_url("FARMSAATHI_MANDI_API_URL", ("data.gov.in",))
                    self.assertIsNone(validated, f"Should reject {reason}")


class MandiSpecialistRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_route_specialist_dispatches_commodity_state_market(self) -> None:
        """Specialist correctly unpacks commodity, state, and market context into get_mandi_prices."""
        mock_result = LiveDataResult(
            status="success",
            data=[
                {
                    "market": "Solapur",
                    "commodity": "Cotton",
                    "modal_price": "7500",
                }
            ],
            source="Configured data.gov.in mandi data",
            source_url="https://data.gov.in/",
            retrieved_at="2026-10-29T12:00:00+00:00",
        )
        with patch("specialists.get_mandi_prices", new_callable=AsyncMock) as mock_get_mandi:
            mock_get_mandi.return_value = mock_result
            response = await route_specialist(
                intent="market_prices",
                language="English",
                draft_answer="Draft guidance",
                evidence=[],
                request_context={
                    "commodity": "Cotton",
                    "state": "Maharashtra",
                    "market": "Solapur",
                },
            )
            mock_get_mandi.assert_awaited_once_with(
                "Cotton",
                state="Maharashtra",
                market="Solapur",
            )
            self.assertEqual(response.intent, "market_prices")
            self.assertEqual(response.live_data_status, "success")
            self.assertIn("Official mandi records", response.message)
            self.assertIn("7500", response.message)
            self.assertEqual(response.source, "Configured data.gov.in mandi data")
            self.assertEqual(response.source_url, "https://data.gov.in/")

    async def test_route_specialist_extracts_entities_from_natural_query(self) -> None:
        """Specialist automatically extracts commodity, state, and market from context query string."""
        mock_result = LiveDataResult(
            status="success",
            data=[{"market": "Solapur", "commodity": "Cotton", "modal_price": "7500"}],
            source="Configured data.gov.in mandi data",
            source_url="https://data.gov.in/",
            retrieved_at="2026-10-29T12:00:00+00:00",
        )
        with patch("specialists.get_mandi_prices", new_callable=AsyncMock) as mock_get_mandi:
            mock_get_mandi.return_value = mock_result
            response = await route_specialist(
                intent="market_prices",
                language="English",
                draft_answer="Draft",
                evidence=[],
                request_context={"query": "What is the cotton price in Solapur, Maharashtra?"},
            )
            mock_get_mandi.assert_awaited_once_with(
                "Cotton",
                state="Maharashtra",
                market="Solapur",
            )
            self.assertEqual(response.live_data_status, "success")

    async def test_route_specialist_preserves_explicit_client_values(self) -> None:
        """Explicit client-provided commodity, state, and market are preserved and never overwritten."""
        mock_result = LiveDataResult(
            status="success",
            data=[{"market": "Surat", "commodity": "Cotton", "modal_price": "7800"}],
            source="Configured data.gov.in mandi data",
            source_url="https://data.gov.in/",
            retrieved_at="2026-10-29T12:00:00+00:00",
        )
        with patch("specialists.get_mandi_prices", new_callable=AsyncMock) as mock_get_mandi:
            mock_get_mandi.return_value = mock_result
            response = await route_specialist(
                intent="market_prices",
                language="English",
                draft_answer="Draft",
                evidence=[],
                request_context={
                    "query": "What is the wheat price in Pune, Maharashtra?",
                    "commodity": "Cotton",
                    "state": "Gujarat",
                    "market": "Surat",
                },
            )
            mock_get_mandi.assert_awaited_once_with(
                "Cotton",
                state="Gujarat",
                market="Surat",
            )
            self.assertEqual(response.live_data_status, "success")

    async def test_route_specialist_falls_back_to_crop_when_commodity_absent(self) -> None:
        """Specialist falls back to request_context['crop'] if 'commodity' is not directly passed."""
        mock_result = LiveDataResult(
            status="unavailable",
            message="No mandi records matched the requested filters.",
        )
        with patch("specialists.get_mandi_prices", new_callable=AsyncMock) as mock_get_mandi:
            mock_get_mandi.return_value = mock_result
            response = await route_specialist(
                intent="market_prices",
                language="English",
                draft_answer="Draft",
                evidence=[],
                request_context={"crop": "Wheat"},
            )
            mock_get_mandi.assert_awaited_once_with(
                "Wheat",
                state=None,
                market=None,
            )
            self.assertEqual(response.intent, "market_prices")
            self.assertEqual(response.live_data_status, "unavailable")
            self.assertIn("Live mandi data is unavailable or not configured. I will not guess prices", response.message)
            self.assertIsNone(response.source)

    async def test_unconfigured_never_invents_prices_and_returns_limitation(self) -> None:
        """When mandi integration is unconfigured, routing returns limitation message and never invents prices."""
        with patch.dict(
            os.environ,
            {"FARMSAATHI_MANDI_API_URL": "", "FARMSAATHI_MANDI_API_KEY": ""},
            clear=False,
        ):
            response = await route_specialist(
                intent="market_prices",
                language="English",
                draft_answer="Draft guidance",
                evidence=[],
                request_context={"commodity": "Cotton"},
            )
            self.assertEqual(response.live_data_status, "unconfigured")
            self.assertIsNone(response.source)
            self.assertIsNone(response.source_url)
            self.assertIn("Live mandi data is unavailable or not configured. I will not guess prices", response.message)
            self.assertNotIn("₹", response.message)
            self.assertNotIn("Rs", response.message)

    async def test_unconfigured_supports_multilingual_limitations(self) -> None:
        """Unconfigured limitation message is localized for Hindi, Marathi, and Kannada."""
        with patch.dict(
            os.environ,
            {"FARMSAATHI_MANDI_API_URL": "", "FARMSAATHI_MANDI_API_KEY": ""},
            clear=False,
        ):
            cases = [
                ("Hindi", "लाइव मंडी डेटा उपलब्ध या कॉन्फ़िगर नहीं है"),
                ("Marathi", "थेट मंडी माहिती उपलब्ध किंवा कॉन्फिगर केलेली नाही"),
                ("Kannada", "ನೇರ ಮಾರುಕಟ್ಟೆ ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ ಅಥವಾ ಸಂರಚಿಸಲಾಗಿಲ್ಲ"),
            ]
            for language, expected_phrase in cases:
                with self.subTest(language=language):
                    response = await route_specialist(
                        intent="market_prices",
                        language=language,
                        draft_answer="Draft",
                        evidence=[],
                        request_context={"commodity": "Cotton"},
                    )
                    self.assertEqual(response.live_data_status, "unconfigured")
                    self.assertIn(expected_phrase, response.message)


if __name__ == "__main__":
    unittest.main()
