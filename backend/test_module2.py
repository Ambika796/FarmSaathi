"""Offline tests for persistent retrieval, response quality, and data adapters."""

import asyncio
import gc
import os
import shutil
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

os.environ["FARMSAATHI_INTENT_MODEL"] = ""

import test_environment
import main
from conversation_store import ConversationStore
from knowledge_base import build_retrieval_chain, retrieve_knowledge
from knowledge_store import ChromaKnowledgeStore
from live_data import get_mandi_prices, get_scheme_information, get_weather
from quality_scoring import enqueue_review, get_review_queue, score_response
from specialists import SUPPORTED_SPECIALISTS, route_specialist
from websocket_test_utils import authenticated_websocket


class ChromaKnowledgeStoreTests(unittest.TestCase):
    def _create_store(self, directory):
        return ChromaKnowledgeStore(directory)

    def test_initialization_persistence_idempotence_and_refresh(self):
        directory = tempfile.mkdtemp(prefix="farmsaathi-chroma-")
        self.addCleanup(shutil.rmtree, directory)
        store = self._create_store(directory)
        reopened = None
        try:
            original = {
                "topic": "soil_health",
                "language": "English",
                "text": "Test soil guidance",
                "source": "Test agricultural source",
                "source_url": "https://example.org/soil",
                "geographic_scope": "Test region",
            }
            store.sync([original], [[1.0, 0.0, 0.0]])
            document_id = store.document_id(original)
            original_version = store.version_path.read_text(encoding="utf-8")
            self.assertEqual(store.collection.count(), 1)

            store.sync([original], [[1.0, 0.0, 0.0]])
            self.assertEqual(store.collection.count(), 1)

            changed = {**original, "text": "Updated soil guidance"}
            store.sync([changed], [[0.0, 1.0, 0.0]])
            self.assertNotEqual(
                store.version_path.read_text(encoding="utf-8"),
                original_version,
            )
            self.assertEqual(store.collection.count(), 1)
            stored = store.collection.get(
                ids=[document_id],
                include=["documents", "metadatas", "embeddings"],
            )
            self.assertEqual(stored["documents"], ["Updated soil guidance"])
            self.assertEqual(
                stored["metadatas"][0]["source_url"],
                "https://example.org/soil",
            )
            self.assertEqual(stored["metadatas"][0]["geographic_scope"], "Test region")

            reopened = self._create_store(directory)
            self.assertEqual(reopened.collection.count(), 1)
            self.assertEqual(
                reopened.collection.get(ids=[document_id], include=["documents"])[
                    "documents"
                ],
                ["Updated soil guidance"],
            )
            self.assertTrue(reopened.version_path.read_text(encoding="utf-8"))

            reopened.sync([], [])
            self.assertEqual(reopened.collection.count(), 0)
            self.assertEqual(reopened.query_ids([1.0, 0.0, 0.0], "English"), [])
        finally:
            if reopened is not None:
                reopened.client.close()
                del reopened
            store.client.close()
            del store
            gc.collect()

    def test_unique_ids_and_missing_metadata(self):
        directory = tempfile.mkdtemp(prefix="farmsaathi-chroma-")
        self.addCleanup(shutil.rmtree, directory)
        store = self._create_store(directory)
        try:
            record = {
                "topic": "irrigation",
                "language": "Hindi",
                "text": "मिट्टी की नमी जाँचें।",
            }
            store.sync([record], [[0.0, 1.0]])
            document_id = store.document_id(record)
            metadata = store.collection.get(
                ids=[document_id],
                include=["metadatas"],
            )["metadatas"][0]
            self.assertEqual(metadata["language"], "Hindi")
            self.assertEqual(metadata["source_url"], "")
            with self.assertRaises(ValueError):
                store.sync([record, record], [[0.0, 1.0], [0.0, 1.0]])
        finally:
            store.client.close()
            del store
            gc.collect()

    def test_language_filtered_candidates_for_all_supported_languages(self):
        directory = tempfile.mkdtemp(prefix="farmsaathi-chroma-")
        self.addCleanup(shutil.rmtree, directory)
        store = self._create_store(directory)
        try:
            languages = ("English", "Hindi", "Marathi", "Kannada")
            records = [
                {
                    "topic": "irrigation",
                    "language": language,
                    "text": f"Guidance in {language}",
                    "source": "Test source",
                    "source_url": None,
                }
                for language in languages
            ]
            vectors = [[1.0, 0.0] for _ in records]
            store.sync(records, vectors)
            for record in records:
                self.assertEqual(
                    store.query_ids([1.0, 0.0], record["language"]),
                    [store.document_id(record)],
                )
        finally:
            store.client.close()
            del store
            gc.collect()


class RetrievalIntegrationTests(unittest.TestCase):
    def test_langchain_retrieval_chain_returns_grounded_sources(self):
        chain = build_retrieval_chain(
            main.model,
            main.knowledge_embeddings,
            top_k=1,
        )
        result = chain.invoke({
            "question": "Where can I check current PM-KISAN information?",
            "language": "English",
            "intent": "government_schemes",
        })

        self.assertEqual(len(result["evidence"]), 1)
        self.assertEqual(
            result["evidence"][0]["source_url"],
            "https://pmkisan.gov.in/",
        )

    def test_langchain_retrieval_chain_rejects_empty_questions(self):
        chain = build_retrieval_chain(main.model, main.knowledge_embeddings)
        with self.assertRaisesRegex(ValueError, "non-empty question"):
            chain.invoke({"question": " ", "language": "English"})

    def test_new_specialist_intents_route_across_supported_languages(self):
        cases = (
            ("What is today's mandi price for cotton?", "market_prices"),
            ("आज मंडी में कपास का भाव क्या है?", "market_prices"),
            ("आज बाजारात कापसाचा भाव किती आहे?", "market_prices"),
            ("ಈ ಬೆಳೆ ಬೆಲೆಯ ಮಂಡಿ ದರ ಎಷ್ಟು?", "market_prices"),
            ("What is the weather forecast for my farm?", "weather"),
            ("मेरे खेत के लिए मौसम का पूर्वानुमान क्या है?", "weather"),
            ("माझ्या शेतासाठी हवामानाचा अंदाज काय आहे?", "weather"),
            ("ನನ್ನ ಹೊಲದ ಹವಾಮಾನ ಮುನ್ಸೂಚನೆ ಏನು?", "weather"),
            ("Which crop and variety should I grow this season?", "crop_advisory"),
            ("इस मौसम में कौन सी फसल और किस्म बोनी चाहिए?", "crop_advisory"),
            ("माझ्या जमिनीसाठी या हंगामात कोणते पीक योग्य आहे?", "crop_advisory"),
            ("ಈ ಹಂಗಾಮಿನಲ್ಲಿ ಯಾವ ಬೆಳೆ ಮತ್ತು ತಳಿ ಬೆಳೆಯಬೇಕು?", "crop_advisory"),
            ("What fertilizer is suitable for tomato plants?", "fertilizer"),
            ("फसल के लिए कौन सी खाद डालें?", "fertilizer"),
            ("पिकासाठी कोणते खत वापरावे?", "fertilizer"),
            ("ಬೆಳೆಗೆ ಯಾವ ಗೊಬ್ಬರ ಬಳಸಬೇಕು?", "fertilizer"),
        )
        for question, expected_intent in cases:
            with self.subTest(question=question):
                self.assertEqual(main.detect_intent(question)[0], expected_intent)

    def test_retrieval_prefers_selected_language_and_requested_intent(self):
        cases = (
            ("When should I irrigate cotton?", "English", "irrigation"),
            ("मेरी फसल के पत्ते पीले हो रहे हैं", "Hindi", "crop_health"),
            ("माझ्या पिकाला पाणी कधी द्यावे?", "Marathi", "irrigation"),
            ("ಬೆಳೆ ಮೇಲೆ ಕೀಟಗಳಿದ್ದರೆ ಏನು ಮಾಡಬೇಕು?", "Kannada", "pest_management"),
        )
        for question, language, intent in cases:
            with self.subTest(language=language, intent=intent):
                results = retrieve_knowledge(
                    question,
                    language,
                    main.model,
                    main.knowledge_embeddings,
                    top_k=2,
                    intent=intent,
                )
                self.assertTrue(results)
                self.assertEqual(results[0]["language"], language)
                self.assertEqual(results[0]["topic"], intent)

    def test_irrelevant_question_returns_no_evidence(self):
        results = retrieve_knowledge(
            "Explain nebulae, spacecraft, and quantum computing.",
            "English",
            main.model,
            main.knowledge_embeddings,
            top_k=2,
            intent="crop_advisory",
        )
        self.assertEqual(results, [])

    def test_supported_specialists_share_a_response_shape(self):
        evidence = [{
            "topic": "crop_health",
            "language": "English",
            "text": "Inspect leaves and record symptoms.",
            "source": "Test guidance",
            "source_url": None,
            "similarity": 0.82,
        }]
        with patch.dict(os.environ, {}, clear=True):
            for intent in SUPPORTED_SPECIALISTS:
                with self.subTest(intent=intent):
                    result = asyncio.run(
                        route_specialist(
                            intent,
                            "English",
                            "Safe draft answer.",
                            evidence,
                            request_context={
                                "query": "farming question",
                                "commodity": "cotton",
                            },
                        )
                    )
                    self.assertEqual(result.intent, intent)
                    self.assertTrue(result.message)
                    self.assertIn("live_data_status", result.as_dict())
                    self.assertIn("retrieved_at", result.as_dict())

        fallback = asyncio.run(
            route_specialist("unknown", "English", "Safe fallback.", [], {})
        )
        self.assertEqual(fallback.message, "Safe fallback.")

    def test_low_confidence_is_queued_without_claiming_review(self):
        quality = score_response([], "English", "crop_health")
        self.assertEqual(quality["level"], "low")
        self.assertTrue(quality["review_required"])
        item = enqueue_review("crop_health", "English", quality["score"])
        self.assertEqual(item["status"], "pending")
        self.assertNotIn("question", item)
        self.assertIn(item["review_id"], [entry["review_id"] for entry in get_review_queue()])

    def test_review_threshold_is_configurable_and_validated(self):
        with patch.dict(os.environ, {"FARMSAATHI_REVIEW_THRESHOLD": "0.8"}):
            quality = score_response([], "English", "crop_health")
        self.assertEqual(quality["review_threshold"], 0.8)
        self.assertTrue(quality["review_required"])

        with patch.dict(os.environ, {"FARMSAATHI_REVIEW_THRESHOLD": "1.1"}):
            with self.assertRaisesRegex(ValueError, "number from 0 to 1"):
                score_response([], "English", "crop_health")


class LiveAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_missing_credentials_do_not_call_external_services(self):
        requests = []

        def handler(request):
            requests.append(request)
            return httpx.Response(200, json={})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with patch.dict(os.environ, {}, clear=True):
                mandi = await get_mandi_prices("cotton", client=client)
                weather = await get_weather(12.0, 77.0, client=client)
                schemes = await get_scheme_information("farmer scheme", client=client)

        self.assertEqual(mandi.status, "unconfigured")
        self.assertEqual(weather.status, "unconfigured")
        self.assertEqual(schemes.status, "unconfigured")
        self.assertEqual(requests, [])

    async def test_mandi_and_weather_data_are_returned_only_from_service(self):
        requested = []

        def handler(request):
            requested.append(request)
            if "data.gov.in" in request.url.host:
                return httpx.Response(
                    200,
                    json={"records": [{"commodity": "cotton", "modal_price": "7200"}]},
                    request=request,
                )
            return httpx.Response(
                200,
                json={
                    "current": {"temperature_2m": 31.0, "time": "2026-10-19T12:00"},
                    "daily": {
                        "time": ["2026-10-19"],
                        "precipitation_sum": [1.2],
                    },
                },
                request=request,
            )

        env = {
            "FARMSAATHI_MANDI_API_URL": "https://api.data.gov.in/resource/test-id",
            "FARMSAATHI_MANDI_API_KEY": "test-only-key",
            "FARMSAATHI_WEATHER_API_URL": "https://api.open-meteo.com/v1/forecast",
        }
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with patch.dict(os.environ, env, clear=True):
                mandi = await get_mandi_prices("cotton", state="Karnataka", client=client)
                weather = await get_weather(12.0, 77.0, client=client)

        self.assertEqual(mandi.status, "success")
        self.assertEqual(mandi.data[0]["modal_price"], "7200")
        self.assertEqual(mandi.source_url, "https://data.gov.in/")
        self.assertIsNotNone(mandi.retrieved_at)
        self.assertEqual(weather.status, "success")
        self.assertEqual(weather.data["daily"]["precipitation_sum"], [1.2])
        self.assertEqual(len(requested), 2)

    async def test_provider_failures_are_reported_as_unavailable(self):
        def handler(request):
            return httpx.Response(
                503,
                json={"error": "unavailable"},
                request=request,
            )

        env = {
            "FARMSAATHI_MANDI_API_URL": "https://api.data.gov.in/resource/test-id",
            "FARMSAATHI_MANDI_API_KEY": "test-only-key",
            "FARMSAATHI_WEATHER_API_URL": "https://api.open-meteo.com/v1/forecast",
            "FARMSAATHI_SCHEMES_API_URL": "https://api.myscheme.gov.in/search",
            "FARMSAATHI_SCHEMES_API_KEY": "test-only-key",
        }
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with patch.dict(os.environ, env, clear=True):
                results = (
                    await get_mandi_prices("wheat", client=client),
                    await get_weather(12.0, 77.0, client=client),
                    await get_scheme_information("scheme eligibility", client=client),
                )
        self.assertEqual([result.status for result in results], ["unavailable"] * 3)
        self.assertTrue(all(result.retrieved_at is None for result in results))

    async def test_weather_timeout_is_unavailable(self):
        def handler(request):
            raise httpx.ReadTimeout("simulated timeout", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with patch.dict(os.environ, {
                "FARMSAATHI_WEATHER_API_URL": (
                    "https://api.open-meteo.com/v1/forecast"
                ),
            }, clear=True):
                result = await get_weather(12.0, 77.0, client=client)
        self.assertEqual(result.status, "unavailable")


class WebSocketQualityTests(unittest.TestCase):
    def setUp(self):
        self.previous_store = main.conversation_store
        self.database_directory = tempfile.TemporaryDirectory(
            prefix="farmsaathi-websocket-test-"
        )
        main.conversation_store = ConversationStore(
            os.path.join(self.database_directory.name, "test.db"),
            retention_days=0,
        )
        main.conversations.clear()

    def tearDown(self):
        main.conversation_store = self.previous_store
        main.conversations.clear()
        self.database_directory.cleanup()

    def test_live_data_absence_does_not_fabricate_prices_or_weather(self):
        with patch.dict(os.environ, {
            "FARMSAATHI_MANDI_API_URL": "",
            "FARMSAATHI_MANDI_API_KEY": "",
            "FARMSAATHI_WEATHER_API_URL": "",
        }):
            with authenticated_websocket(TestClient(main.app)) as websocket:
                websocket.send_json({
                    "question": "What is today's mandi price for cotton?",
                    "language": "English",
                    "conversation_id": "no-live-prices",
                    "session_id": "quality-test",
                })
                price = websocket.receive_json()
                websocket.send_json({
                    "question": "What is the weather forecast for my farm?",
                    "language": "English",
                    "conversation_id": "no-live-weather",
                    "session_id": "quality-test",
                })
                weather = websocket.receive_json()

        self.assertEqual(price["intent"], "market_prices")
        self.assertIn("will not guess prices", price["message"])
        self.assertIsNone(price["source"])
        self.assertEqual(price["specialist"]["live_data_status"], "unconfigured")
        self.assertEqual(price["confidence_level"], "low")
        self.assertTrue(price["review_required"])
        self.assertIn("no human review has occurred", price["message"])
        self.assertEqual(weather["intent"], "weather")
        self.assertIn("will not guess weather conditions", weather["message"])
        self.assertNotIn("temperature", weather["message"].lower())
        self.assertIsNone(weather["source"])

    def test_invalid_identifiers_return_websocket_error(self):
        with authenticated_websocket(TestClient(main.app)) as websocket:
            websocket.send_json({
                "question": "How do I improve soil?",
                "language": "English",
                "session_id": "valid-session",
                "conversation_id": "x" * 201,
            })
            response = websocket.receive_json()
        self.assertEqual(response["type"], "error")
        self.assertIn("Invalid conversation_id", response["message"])

    def test_sqlite_errors_are_logged_and_do_not_drop_response(self):
        class BrokenConversationStore:
            @staticmethod
            def create_session(session_id=None):
                return session_id or "db-error-session", "test-token-" + "x" * 24

            @staticmethod
            def verify_session(session_token, session_id=None):
                if session_token != "test-token-" + "x" * 24:
                    return None
                return session_id or "db-error-session"

            @staticmethod
            def load_state(session_id, conversation_id):
                raise sqlite3.OperationalError("database unavailable")

            @staticmethod
            def save_turn(**kwargs):
                raise sqlite3.OperationalError("database unavailable")

        with patch.object(main, "conversation_store", BrokenConversationStore()):
            with self.assertLogs("main", level="ERROR") as logged:
                with authenticated_websocket(TestClient(main.app)) as websocket:
                    websocket.send_json({
                        "question": "How can I improve soil health?",
                        "language": "English",
                        "session_id": "db-error-session",
                        "conversation_id": "db-error-chat",
                    })
                    response = websocket.receive_json()
        self.assertEqual(response["type"], "assistant_response")
        self.assertTrue(any("Could not load" in entry for entry in logged.output))
        self.assertTrue(any("Could not persist" in entry for entry in logged.output))
