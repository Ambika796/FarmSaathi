"""Regression tests for FarmSaathi conversation-memory recall."""

import os
import unittest
import uuid

from fastapi.testclient import TestClient

import main
from main import (
    extract_recalled_fields,
    format_recalled_memory,
    is_memory_recall_query,
)
from websocket_test_utils import authenticated_websocket
from security import ws_connect_rate_limiter, ws_message_rate_limiter


class MemoryRecallUnitTests(unittest.TestCase):
    """Direct unit tests for recall detection and field formatting."""

    def test_positive_recall_queries(self):
        positive_queries = [
            "What crop, soil type and crop age did I tell you?",
            "What crop, soil type, and crop age did I tell you?",
            "what crop,  soil type and crop age did i tell you ?",
            "What did I tell you?",
            "What did I tell you earlier?",
            "What did I tell you about my crop?",
            "What crop did I tell you?",
            "What soil did I tell you?",
            "What soil type did I tell you?",
            "What crop age did I tell you?",
            "What did I say about my crop?",
            "What details did I share with you?",
            "Do you remember what crop I told you?",
            "Do you remember what I told you?",
            "What do you remember?",
            "What do you remember about my farm?",
            "What details do you remember?",
            "What have you remembered?",
            "What do you know about my crop?",
            "What is my crop?",
            "What is my soil?",
            "What is my soil type?",
            "What is my crop age?",
            "What are my crop and soil?",
            "Tell me what crop and soil I told you",
            "मेरी फसल क्या है",
            "मैंने आपको क्या बताया था",
            "मैंने अपनी फसल और मिट्टी क्या बताई थी?",
            "तुम्हाला माझ्या पिकाबद्दल काय आठवते",
            "माझे पीक कोणते आहे",
            "मी तुम्हाला कोणते पीक सांगितले होते?",
            "ನನ್ನ ಬೆಳೆ ಯಾವುದು",
            "ನಾನು ನಿಮಗೆ ಹೇಳಿದ ಬೆಳೆ ಯಾವುದು?",
            "ನನ್ನ ಬಗ್ಗೆ ನಿಮಗೆ ಏನು ನೆನಪಿದೆ",
        ]
        for query in positive_queries:
            with self.subTest(query=query):
                self.assertTrue(
                    is_memory_recall_query(query),
                    f"Query should be recognized as memory recall: {query!r}",
                )

    def test_negative_agricultural_queries_not_misclassified(self):
        negative_queries = [
            "What crop should I grow in black soil?",
            "What soil is best for tomato?",
            "What is the best soil type for wheat?",
            "How old should tomato plants be before transplanting?",
            "Can you tell me how to water my tomato crop?",
            "How often should I water my crop?",
            "What fertilizer should I apply for tomato?",
            "What is the market price of tomato in Solapur?",
            "What is the weather in Pune?",
            "My crop leaves are turning yellow, what should I do?",
            "What diseases affect cotton?",
            "Why is my soil dry?",
            "How to improve my soil fertility?",
            "What is black soil?",
            "Do you know how to grow cotton?",
            "Do you remember the joke?",
        ]
        for query in negative_queries:
            with self.subTest(query=query):
                self.assertFalse(
                    is_memory_recall_query(query),
                    f"General agricultural query should NOT be classified as memory recall: {query!r}",
                )

    def test_field_extraction_order_and_types(self):
        self.assertEqual(
            extract_recalled_fields("What crop, soil type and crop age did I tell you?"),
            ["crop", "soil_type", "crop_age"],
        )
        self.assertEqual(
            extract_recalled_fields("What crop did I tell you?"),
            ["crop"],
        )
        self.assertEqual(
            extract_recalled_fields("What is my soil type?"),
            ["soil_type"],
        )
        self.assertEqual(
            extract_recalled_fields("What is my crop age?"),
            ["crop_age"],
        )
        self.assertEqual(
            extract_recalled_fields("मैंने आपको क्या फसल और मिट्टी बताई थी?"),
            ["crop", "soil_type"],
        )

    def test_format_recalled_memory_english(self):
        memory = {
            "crop": "tomato",
            "soil_type": "black soil",
            "crop_age": "20 days",
        }
        formatted = format_recalled_memory(
            memory,
            ["crop", "soil_type", "crop_age"],
            language="English",
        )
        expected = (
            "- Crop: Tomato\n"
            "- Soil type: Black soil\n"
            "- Crop age: 20 days"
        )
        self.assertEqual(formatted, expected)

    def test_format_recalled_memory_missing_fields_no_hallucination(self):
        memory = {
            "crop": "tomato",
            "soil_type": None,
            "crop_age": None,
        }
        formatted = format_recalled_memory(
            memory,
            ["crop", "soil_type", "crop_age"],
            language="English",
        )
        self.assertIn("- Crop: Tomato", formatted)
        self.assertIn("- Soil type: Not available", formatted)
        self.assertIn("- Crop age: Not available", formatted)


class MemoryRecallIntegrationTests(unittest.TestCase):
    """End-to-end WebSocket integration tests for multi-turn conversational memory recall."""

    def setUp(self):
        ws_connect_rate_limiter.reset()
        ws_message_rate_limiter.reset()
        self.client = TestClient(main.app)
        self.session_id = f"test-recall-session-{uuid.uuid4().hex[:8]}"

    def tearDown(self):
        self.client.close()
        ws_connect_rate_limiter.reset()
        ws_message_rate_limiter.reset()

    def test_exact_multiturn_conversation_recall(self):
        """Verify the exact user flow:
        Farmer: My crop is tomato.
        Farmer: My soil is black soil.
        Farmer: My tomato plants are 20 days old.
        Farmer: What crop, soil type and crop age did I tell you?
        """
        conv_id = f"exact-conv-{uuid.uuid4().hex[:8]}"
        with authenticated_websocket(self.client) as websocket:
            # Turn 1
            websocket.send_json({
                "question": "My crop is tomato.",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp1 = websocket.receive_json()
            self.assertEqual(resp1["entities"]["crop"], "tomato")

            # Turn 2
            websocket.send_json({
                "question": "My soil is black soil.",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp2 = websocket.receive_json()
            self.assertEqual(resp2["entities"]["soil_type"], "black soil")

            # Turn 3
            websocket.send_json({
                "question": "My tomato plants are 20 days old.",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp3 = websocket.receive_json()
            self.assertEqual(resp3["entities"]["crop_age"], "20 days")

            # Turn 4: Recall query
            websocket.send_json({
                "question": "What crop, soil type and crop age did I tell you?",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp4 = websocket.receive_json()

            self.assertEqual(resp4["intent"], "general")
            self.assertIn("confidence_score", resp4)
            self.assertEqual(resp4["entities"]["crop"], "tomato")
            self.assertEqual(resp4["entities"]["soil_type"], "black soil")
            self.assertEqual(resp4["entities"]["crop_age"], "20 days")

            message = resp4["message"]
            self.assertIn("- Crop: Tomato", message)
            self.assertIn("- Soil type: Black soil", message)
            self.assertIn("- Crop age: 20 days", message)

    def test_wording_and_spacing_variations(self):
        conv_id = f"var-conv-{uuid.uuid4().hex[:8]}"
        with authenticated_websocket(self.client) as websocket:
            # Seed profile
            websocket.send_json({
                "question": "My crop is tomato.",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            websocket.receive_json()

            websocket.send_json({
                "question": "My soil is black soil.",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            websocket.receive_json()

            websocket.send_json({
                "question": "My tomato plants are 20 days old.",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            websocket.receive_json()

            # Irregular spacing and lowercase query
            websocket.send_json({
                "question": "what crop,   soil type and crop age did i tell you ?",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp = websocket.receive_json()
            self.assertIn("- Crop: Tomato", resp["message"])
            self.assertIn("- Soil type: Black soil", resp["message"])
            self.assertIn("- Crop age: 20 days", resp["message"])

            # Specific single field query: "What crop did I tell you?"
            websocket.send_json({
                "question": "What crop did I tell you?",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp_crop = websocket.receive_json()
            self.assertIn("- Crop: Tomato", resp_crop["message"])
            self.assertNotIn("- Soil type:", resp_crop["message"])

            # Specific single field query: "What is my soil type?"
            websocket.send_json({
                "question": "What is my soil type?",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp_soil = websocket.receive_json()
            self.assertIn("- Soil type: Black soil", resp_soil["message"])
            self.assertNotIn("- Crop age:", resp_soil["message"])

    def test_missing_profile_information_reported_honestly(self):
        conv_id = f"missing-conv-{uuid.uuid4().hex[:8]}"
        with authenticated_websocket(self.client) as websocket:
            # Seed only crop
            websocket.send_json({
                "question": "My crop is tomato.",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            websocket.receive_json()

            # Ask for crop, soil type, and crop age
            websocket.send_json({
                "question": "What crop, soil type and crop age did I tell you?",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp = websocket.receive_json()
            self.assertIn("- Crop: Tomato", resp["message"])
            self.assertIn("- Soil type: Not available", resp["message"])
            self.assertIn("- Crop age: Not available", resp["message"])

    def test_conversation_isolation(self):
        conv_a = f"conv-a-{uuid.uuid4().hex[:8]}"
        conv_b = f"conv-b-{uuid.uuid4().hex[:8]}"
        with authenticated_websocket(self.client) as websocket:
            # Conv A provides tomato
            websocket.send_json({
                "question": "My crop is tomato.",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_a,
            })
            websocket.receive_json()

            # Conv B asks for crop
            websocket.send_json({
                "question": "What crop did I tell you?",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_b,
            })
            resp_b = websocket.receive_json()

            # Conv B must not see Conv A's tomato
            self.assertIn("- Crop: Not available", resp_b["message"])
            self.assertIsNone(resp_b["entities"]["crop"])

    def test_hindi_multilingual_memory_recall_and_retrieval(self):
        conv_id = f"hindi-conv-{uuid.uuid4().hex[:8]}"
        with authenticated_websocket(self.client) as websocket:
            # Turn 1: Crop in Hindi
            websocket.send_json({
                "question": "मेरी फसल टमाटर है।",
                "language": "Hindi",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            websocket.receive_json()

            # Turn 2: Soil in Hindi
            websocket.send_json({
                "question": "मेरी मिट्टी काली मिट्टी है।",
                "language": "Hindi",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            websocket.receive_json()

            # Turn 3: Age in Hindi
            websocket.send_json({
                "question": "मेरी फसल 20 दिन पुरानी है।",
                "language": "Hindi",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            websocket.receive_json()

            # Turn 4: Hindi memory query
            websocket.send_json({
                "question": "मैंने आपको क्या फसल, मिट्टी और फसल की उम्र बताई थी?",
                "language": "Hindi",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp = websocket.receive_json()
            message = resp["message"]

            self.assertIn("फसल:", message)
            self.assertIn("टमाटर", message)
            self.assertIn("मिट्टी का प्रकार:", message)
            self.assertIn("काली मिट्टी", message)
            self.assertIn("फसल की उम्र:", message)
            self.assertIn("20 दिन", message)

    def test_marathi_multilingual_memory_recall_and_retrieval(self):
        conv_id = f"marathi-conv-{uuid.uuid4().hex[:8]}"
        with authenticated_websocket(self.client) as websocket:
            websocket.send_json({
                "question": "माझे पीक टोमॅटो आहे.",
                "language": "Marathi",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            websocket.receive_json()

            websocket.send_json({
                "question": "माझी माती काळी माती आहे.",
                "language": "Marathi",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            websocket.receive_json()

            websocket.send_json({
                "question": "माझे पीक 20 दिवसांचे आहे.",
                "language": "Marathi",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            websocket.receive_json()

            websocket.send_json({
                "question": "मी तुम्हाला कोणते पीक, माती आणि पिकाचे वय सांगितले होते?",
                "language": "Marathi",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp = websocket.receive_json()
            message = resp["message"]

            self.assertIn("पीक:", message)
            self.assertIn("टोमॅटो", message)
            self.assertIn("मातीचा प्रकार:", message)
            self.assertIn("काळी माती", message)
            self.assertIn("पिकाचे वय:", message)
            self.assertIn("20 दिवस", message)

    def test_kannada_multilingual_memory_recall_and_retrieval(self):
        conv_id = f"kannada-conv-{uuid.uuid4().hex[:8]}"
        with authenticated_websocket(self.client) as websocket:
            websocket.send_json({
                "question": "ನನ್ನ ಬೆಳೆ ಟೊಮೇಟೊ.",
                "language": "Kannada",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            websocket.receive_json()

            websocket.send_json({
                "question": "ನನ್ನ ಮಣ್ಣು ಕಪ್ಪು ಮಣ್ಣು.",
                "language": "Kannada",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            websocket.receive_json()

            websocket.send_json({
                "question": "ನನ್ನ ಬೆಳೆ 20 ದಿನಗಳದು.",
                "language": "Kannada",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            websocket.receive_json()

            websocket.send_json({
                "question": "ನಾನು ನಿಮಗೆ ಹೇಳಿದ ಬೆಳೆ, ಮಣ್ಣಿನ ಪ್ರಕಾರ ಮತ್ತು ವಯಸ್ಸು ಯಾವುದು?",
                "language": "Kannada",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp = websocket.receive_json()
            message = resp["message"]

            self.assertIn("ಬೆಳೆ:", message)
            self.assertIn("ಟೊಮೇಟೊ", message)
            self.assertIn("ಮಣ್ಣಿನ ಪ್ರಕಾರ:", message)
            self.assertIn("ಕಪ್ಪು ಮಣ್ಣು", message)
            self.assertIn("ಬೆಳೆಯ ವಯಸ್ಸು:", message)
            self.assertIn("20 ದಿನಗಳು", message)

    def test_awaiting_state_preserved_during_interleaved_memory_query(self):
        conv_id = f"await-conv-{uuid.uuid4().hex[:8]}"
        with authenticated_websocket(self.client) as websocket:
            # Turn 1: Save crop, leaving system awaiting soil_type
            websocket.send_json({
                "question": "My crop is tomato.",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp1 = websocket.receive_json()
            self.assertIn("What type of soil do you have?", resp1["message"])

            # Turn 2: Farmer interrupts with a memory query
            websocket.send_json({
                "question": "What crop did I tell you?",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp2 = websocket.receive_json()
            self.assertIn("- Crop: Tomato", resp2["message"])

            # Turn 3: Farmer continues by answering the pending soil question
            websocket.send_json({
                "question": "Black soil.",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp3 = websocket.receive_json()
            self.assertEqual(resp3["entities"]["soil_type"], "black soil")

    def test_combined_crop_soil_and_age_statement_persists_clean_entities(self):
        conv_id = f"crop-soil-conv-{uuid.uuid4().hex[:8]}"
        with authenticated_websocket(self.client) as websocket:
            # Turn 1: Enter combined crop, soil, and age statement
            websocket.send_json({
                "question": "I am growing tomatoes in black soil. The plants are 20 days old.",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp1 = websocket.receive_json()
            self.assertEqual(resp1["entities"]["crop"], "tomatoes")
            self.assertNotEqual(resp1["entities"]["crop"], "tomatoes in black soil")
            self.assertEqual(resp1["entities"]["soil_type"], "black soil")
            self.assertEqual(resp1["entities"]["crop_age"], "20 days")
            self.assertIn("Crop: tomatoes", resp1["message"])
            self.assertNotIn("Crop: tomatoes in black soil", resp1["message"])
            self.assertIn("Soil: black soil", resp1["message"])
            self.assertIn("Crop age: 20 days", resp1["message"])

            # Verify persisted database state
            persisted = main.conversation_store.load_state(self.session_id, conv_id)
            self.assertEqual(persisted["crop"], "tomatoes")
            self.assertEqual(persisted["soil_type"], "black soil")
            self.assertEqual(persisted["crop_age"], "20 days")

            # Turn 2: Verify recall query
            websocket.send_json({
                "question": "What did I tell you?",
                "language": "English",
                "session_id": self.session_id,
                "conversation_id": conv_id,
            })
            resp2 = websocket.receive_json()
            self.assertIn("- Crop: Tomatoes", resp2["message"])
            self.assertIn("- Soil type: Black soil", resp2["message"])
            self.assertIn("- Crop age: 20 days", resp2["message"])

    def test_websocket_cleans_crop_entity_after_extraction_if_soil_included(self):
        """Verify WebSocket execution path cleans entities['crop'] even if extraction returned soil."""
        from unittest.mock import patch

        uncleaned_entities = {
            "crop": "tomatoes in black soil",
            "soil_type": "black soil",
            "crop_age": "20 days",
            "pest": None,
            "disease_symptom": None,
            "irrigation_need": None,
            "fertilizer": None,
        }
        conv_id = f"mock-crop-soil-{uuid.uuid4().hex[:8]}"
        with patch("main.extract_agricultural_entities", return_value=dict(uncleaned_entities)):
            with authenticated_websocket(self.client) as websocket:
                websocket.send_json({
                    "question": "I am growing tomatoes in black soil. The plants are 20 days old.",
                    "language": "English",
                    "session_id": self.session_id,
                    "conversation_id": conv_id,
                })
                resp = websocket.receive_json()
                self.assertEqual(resp["entities"]["crop"], "tomatoes")
                self.assertNotIn("tomatoes in black soil", resp["message"])
                self.assertIn("Crop: tomatoes", resp["message"])
                self.assertIn("Soil: black soil", resp["message"])
                self.assertIn("Crop age: 20 days", resp["message"])

                persisted = main.conversation_store.load_state(self.session_id, conv_id)
                self.assertEqual(persisted["crop"], "tomatoes")
                self.assertEqual(persisted["soil_type"], "black soil")
                self.assertEqual(persisted["crop_age"], "20 days")

    def test_websocket_additional_crop_soil_combinations(self):
        cases = [
            ("I am growing cotton in loamy soil. The plants are 15 days old.", "cotton", "loamy soil", "15 days"),
            ("I am growing black gram in red soil. The plants are 30 days old.", "black gram", "red soil", "30 days"),
        ]
        for query, expected_crop, expected_soil, expected_age in cases:
            conv_id = f"comb-{uuid.uuid4().hex[:8]}"
            with authenticated_websocket(self.client) as websocket:
                websocket.send_json({
                    "question": query,
                    "language": "English",
                    "session_id": self.session_id,
                    "conversation_id": conv_id,
                })
                resp = websocket.receive_json()
                self.assertEqual(resp["entities"]["crop"], expected_crop)
                self.assertEqual(resp["entities"]["soil_type"], expected_soil)
                self.assertEqual(resp["entities"]["crop_age"], expected_age)
                self.assertIn(f"Crop: {expected_crop}", resp["message"])
                self.assertIn(f"Soil: {expected_soil}", resp["message"])
                self.assertIn(f"Crop age: {expected_age}", resp["message"])
