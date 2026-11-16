"""Focused offline tests for the Module 1 language, memory, and retrieval flow."""

import os
import tempfile
import unittest
from unittest.mock import Mock, patch

os.environ["FARMSAATHI_INTENT_MODEL"] = ""

import test_environment
from fastapi import HTTPException
from fastapi.testclient import TestClient

import main
from conversation_store import ConversationStore
from agricultural_nlp import (
    classify_with_huggingface,
    detect_language,
    extract_agricultural_entities,
    normalize_language,
)
from knowledge_base import retrieve_knowledge
import voice_routes
from websocket_test_utils import authenticated_websocket
from security import ws_connect_rate_limiter, ws_message_rate_limiter


class LanguageAndEntityTests(unittest.TestCase):
    def test_supported_language_detection(self):
        self.assertEqual(
            detect_language("How should I irrigate the field?", "English"),
            "English",
        )
        self.assertEqual(
            detect_language("मेरी फसल को पानी कब देना चाहिए?", "English"),
            "Hindi",
        )
        self.assertEqual(
            detect_language("माझ्या पिकाला पाणी कधी द्यावे?", "Hindi"),
            "Marathi",
        )
        self.assertEqual(
            detect_language("ಬೆಳೆಗೆ ನೀರು ಯಾವಾಗ ಕೊಡಬೇಕು?", "English"),
            "Kannada",
        )
        self.assertEqual(normalize_language("kn-IN"), "Kannada")

    def test_extracts_canonical_agricultural_entities(self):
        entities = extract_agricultural_entities(
            "My cotton crop is 30 days old in black soil; "
            "aphids caused yellow leaves and the soil is dry."
        )
        self.assertEqual(entities["crop"], "cotton")
        self.assertEqual(entities["soil_type"], "black soil")
        self.assertEqual(entities["crop_age"], "30 days")
        self.assertEqual(entities["pest"], "aphid")
        self.assertEqual(entities["disease_symptom"], "yellowing")
        self.assertEqual(entities["irrigation_need"], "dry_soil")

    def test_crop_in_soil_excludes_soil_from_crop_value(self):
        # Exact bug report case
        entities = extract_agricultural_entities(
            "I am growing tomatoes in black soil. The plants are 20 days old."
        )
        self.assertEqual(entities["crop"], "tomatoes")
        self.assertEqual(entities["soil_type"], "black soil")
        self.assertEqual(entities["crop_age"], "20 days")

        # Related combinations with different crops and soil types
        combos = [
            ("I am growing tomatoes in black soil", "tomatoes", "black soil"),
            ("I am growing tomatoes in clay", "tomatoes", "clay soil"),
            ("My crop is tomatoes in clay soil.", "tomatoes", "clay soil"),
            ("i grow cotton in loamy soil", "cotton", "loamy soil"),
            ("I am growing black gram in red soil", "black gram", "red soil"),
            ("I am growing cabbage in sandy soil. The plants are 15 days old.", "cabbage", "sandy soil"),
        ]
        for text, exp_crop, exp_soil in combos:
            with self.subTest(text=text):
                res = extract_agricultural_entities(text)
                self.assertEqual(res["crop"], exp_crop)
                self.assertEqual(res["soil_type"], exp_soil)

    def test_extracts_entities_from_kannada(self):
        entities = extract_agricultural_entities(
            "ನನ್ನ ಹತ್ತಿ ಬೆಳೆ ೨೦ ದಿನಗಳದು, ಕಪ್ಪು ಮಣ್ಣಿನಲ್ಲಿ ಇದೆ"
        )
        self.assertEqual(entities["crop"], "cotton")
        self.assertEqual(entities["soil_type"], "black soil")

    def test_age_statement_is_not_a_crop_and_specific_yellowing_is_preserved(self):
        age_statement = extract_agricultural_entities("The crop is 45 days old.")
        self.assertIsNone(age_statement["crop"])
        self.assertEqual(age_statement["crop_age"], "45 days")

        symptom_details = extract_agricultural_entities(
            "The older lower leaves are yellow, and the crop is 45 days old."
        )
        self.assertIsNone(symptom_details["crop"])
        self.assertEqual(
            symptom_details["disease_symptom"],
            "yellowing of older lower leaves",
        )
        self.assertEqual(symptom_details["crop_age"], "45 days")

    def test_entity_corrections_and_fertilizer_extraction(self):
        entities = extract_agricultural_entities(
            "My crop was cotton but is now maize. It was sandy soil, "
            "now black soil; leaves were yellow but now show brown spots. "
            "I used DAP, then switched to urea."
        )
        self.assertEqual(entities["crop"], "maize")
        self.assertEqual(entities["soil_type"], "black soil")
        self.assertEqual(entities["disease_symptom"], "leaf_spots")
        self.assertEqual(entities["fertilizer"], "urea")
        self.assertEqual(
            extract_agricultural_entities("मेरी फसल २० दिनों की है")["crop_age"],
            "२० days",
        )

    def test_unavailable_zero_shot_model_falls_back_without_downloading(self):
        for attribute in ("_classifier", "_unavailable_model", "_model_name"):
            if hasattr(classify_with_huggingface, attribute):
                delattr(classify_with_huggingface, attribute)

        labels = [
            "irrigation and water management",
            "crop health and disease symptoms",
        ]
        pipeline = Mock(side_effect=OSError("model not cached"))
        fake_transformers = Mock(pipeline=pipeline)

        with patch.dict(
            os.environ,
            {"FARMSAATHI_INTENT_MODEL": "model-not-cached"},
        ), patch.dict("sys.modules", {"transformers": fake_transformers}):
            with self.assertLogs("agricultural_nlp", level="WARNING"):
                self.assertIsNone(
                    classify_with_huggingface("When should I irrigate?", labels)
                )
            self.assertEqual(
                main.detect_intent("When should I irrigate cotton?")[0],
                "irrigation",
            )

        pipeline.assert_called_once()
        pipeline.assert_called_once_with(
            "zero-shot-classification",
            model="model-not-cached",
            model_kwargs={"local_files_only": True},
        )
        for attribute in ("_classifier", "_unavailable_model", "_model_name"):
            if hasattr(classify_with_huggingface, attribute):
                delattr(classify_with_huggingface, attribute)


class RetrievalTests(unittest.TestCase):
    def test_realistic_queries_retrieve_relevant_categories_and_sources(self):
        cases = (
            ("When should I irrigate cotton?", "English", "irrigation"),
            (
                "What fertilizer is suitable for tomato plants?",
                "English",
                "fertilizer",
            ),
            ("मेरी फसल के पत्ते पीले हो रहे हैं", "Hindi", "crop_health"),
            ("माझ्या पिकाला पाणी कधी द्यावे?", "Marathi", "irrigation"),
            (
                "ಬೆಳೆ ಮೇಲೆ ಕೀಟಗಳಿದ್ದರೆ ಏನು ಮಾಡಬೇಕು?",
                "Kannada",
                "pest_management",
            ),
            (
                "किसान सरकारी योजना की जानकारी कहाँ देखें?",
                "Hindi",
                "government_schemes",
            ),
        )
        for question, language, expected_topic in cases:
            with self.subTest(language=language, topic=expected_topic):
                intent, score = main.detect_intent(question)
                self.assertEqual(intent, expected_topic)
                self.assertGreater(score, 0.35)
                results = retrieve_knowledge(
                    question,
                    language,
                    main.model,
                    main.knowledge_embeddings,
                    top_k=2,
                    intent=intent,
                )
                self.assertTrue(results)
                self.assertEqual(results[0]["topic"], expected_topic)
                self.assertTrue(results[0]["text"])
                if expected_topic == "government_schemes":
                    self.assertTrue(results[0]["source_url"])

    def test_cotton_aphid_symptoms_retrieve_verified_tnau_reference(self):
        results = retrieve_knowledge(
            "Cotton leaves are shiny with honeydew and curling down",
            "English",
            main.model,
            main.knowledge_embeddings,
            top_k=1,
            intent="crop_health",
            context={"crop": "cotton", "pest": "aphid"},
        )
        self.assertEqual(
            results[0]["source_url"],
            "https://agritech.tnau.ac.in/crop_protection/cotton/"
            "crop_prot_crop_insectpest%20_cotton_11.html",
        )
        self.assertEqual(
            results[0]["geographic_scope"],
            "Tamil Nadu; diagnostic reference",
        )
        self.assertIn("pesticide", results[0]["source_note"])
        self.assertNotIn("icar.org.in", results[0]["source_url"])

    def test_localized_cotton_aphid_records_keep_the_official_reference(self):
        cases = (
            (
                "कपास के पत्ते चिपचिपे हैं और मुड़ रहे हैं",
                "Hindi",
            ),
            (
                "ಹತ್ತಿ ಎಲೆಗಳಲ್ಲಿ ಜೇನುಸ್ರಾವ ಮತ್ತು ಮುದುಡಿಕೆ ಇದೆ",
                "Kannada",
            ),
            (
                "कापसाची पाने चिकट आहेत आणि खाली वाकत आहेत",
                "Marathi",
            ),
        )
        for question, language in cases:
            with self.subTest(language=language):
                results = retrieve_knowledge(
                    question,
                    language,
                    main.model,
                    main.knowledge_embeddings,
                    top_k=1,
                    intent="pest_management",
                    context={"crop": "cotton", "pest": "aphid"},
                )
                self.assertEqual(
                    results[0]["source_url"],
                    "https://agritech.tnau.ac.in/crop_protection/cotton/"
                    "crop_prot_crop_insectpest%20_cotton_11.html",
                )


class ConversationIntegrationTests(unittest.TestCase):
    def setUp(self):
        ws_connect_rate_limiter.reset()
        ws_message_rate_limiter.reset()
        os.environ["FARMSAATHI_INTENT_MODEL"] = ""
        self.previous_conversation_store = main.conversation_store
        self.database_directory = tempfile.TemporaryDirectory(
            prefix="farmsaathi-websocket-test-"
        )
        main.conversation_store = ConversationStore(
            os.path.join(self.database_directory.name, "test.db"),
            retention_days=0,
        )
        main.conversations.clear()
        self.client = TestClient(main.app)

    def tearDown(self):
        self.client.close()
        ws_connect_rate_limiter.reset()
        ws_message_rate_limiter.reset()
        main.conversation_store = self.previous_conversation_store
        main.conversations.clear()
        self.database_directory.cleanup()

    def test_follow_up_retains_crop_soil_age_and_intent(self):
        with authenticated_websocket(self.client) as websocket:
            def ask(question):
                websocket.send_json({
                    "question": question,
                    "language": "English",
                    "conversation_id": "follow-up-test",
                    "session_id": "session-one",
                })
                return websocket.receive_json()

            first = ask("How often should I water my crops?")
            self.assertIn("Which crop", first["message"])
            crop = ask("tomato")
            self.assertIn("tomato", crop["message"].lower())
            soil = ask("sandy soil")
            self.assertIn("soil", soil["message"].lower())
            age = ask("30 days old")
            self.assertIn("30 days", age["message"])
            response = ask("When should I irrigate?")

        self.assertEqual(response["intent"], "irrigation")
        self.assertIn("tomato", response["message"].lower())
        self.assertIn("sandy", response["message"].lower())
        self.assertNotIn("sandy soil soil", response["message"].lower())
        self.assertIn("30 days", response["message"])
        self.assertEqual(response["entities"]["preferred_language"], "English")

    def test_kannada_follow_up_uses_saved_crop_soil_and_age(self):
        with authenticated_websocket(self.client) as websocket:
            def ask(question):
                websocket.send_json({
                    "question": question,
                    "language": "Kannada",
                    "conversation_id": "kannada-follow-up",
                    "session_id": "kannada-session",
                })
                return websocket.receive_json()

            first = ask("ಬೆಳೆಗೆ ಎಷ್ಟು ಬಾರಿ ನೀರು ಹಾಕಬೇಕು?")
            self.assertIn("ಬೆಳೆ", first["message"])
            ask("ಟೊಮೇಟೊ")
            soil = ask("ಕಪ್ಪು ಮಣ್ಣು")
            self.assertIn("ಮಣ್ಣಿನ", soil["message"])
            age = ask("೨೦ ದಿನ")
            self.assertIn("೨೦", age["message"])
            response = ask("ನೀರಾವರಿ ಯಾವಾಗ ಮಾಡಬೇಕು?")

        self.assertEqual(response["language"], "Kannada")
        self.assertEqual(response["entities"]["crop"], "tomato")
        self.assertEqual(response["entities"]["soil_type"], "black soil")
        self.assertEqual(response["entities"]["preferred_language"], "Kannada")
        self.assertIn("tomato", response["message"])

    def test_scheme_response_includes_official_source(self):
        with authenticated_websocket(self.client) as websocket:
            websocket.send_json({
                "question": "किसान सरकारी योजना की जानकारी कहाँ देखें?",
                "language": "Hindi",
                "conversation_id": "scheme-source",
                "session_id": "hindi-session",
            })
            response = websocket.receive_json()

        self.assertEqual(response["language"], "Hindi")
        self.assertEqual(response["intent"], "government_schemes")
        self.assertTrue(response["source"])
        self.assertTrue(response["source_url"])

    def test_marathi_websocket_response_preserves_language(self):
        with authenticated_websocket(self.client) as websocket:
            websocket.send_json({
                "question": "माझ्या पिकाला पाणी कधी द्यावे?",
                "language": "Marathi",
                "conversation_id": "marathi-chat",
                "session_id": "marathi-session",
            })
            response = websocket.receive_json()

        self.assertEqual(response["language"], "Marathi")
        self.assertEqual(response["intent"], "irrigation")
        self.assertIn("पीक", response["message"])

    def test_hindi_and_marathi_follow_ups_retain_crop_context(self):
        cases = (
            (
                "Hindi",
                "हिंदी-follow-up",
                "हिंदी-session",
                "कपास की फसल को पानी कब देना चाहिए?",
                "सिंचाई कब करूँ?",
            ),
            (
                "Marathi",
                "मराठी-follow-up",
                "मराठी-session",
                "कापूस पिकाला पाणी कधी द्यावे?",
                "सिंचन कधी करावे?",
            ),
        )
        for language, conversation_id, session_id, first_question, follow_up in cases:
            with self.subTest(language=language):
                with authenticated_websocket(self.client) as websocket:
                    def ask(question):
                        websocket.send_json({
                            "question": question,
                            "language": language,
                            "conversation_id": conversation_id,
                            "session_id": session_id,
                        })
                        return websocket.receive_json()

                    first = ask(first_question)
                    response = ask(follow_up)

                self.assertEqual(first["language"], language)
                self.assertEqual(response["language"], language)
                self.assertEqual(response["intent"], "irrigation")
                self.assertEqual(response["entities"]["crop"], "cotton")
                self.assertEqual(
                    response["entities"]["preferred_language"],
                    language,
                )

    def test_mock_stt_endpoint_does_not_call_sarvam(self):
        previous_mode = main.USE_MOCK_AI
        main.USE_MOCK_AI = True
        try:
            response = self.client.post(
                "/api/mock-stt",
                json={
                    "mock_transcript": "How should I water my cotton?",
                    "language": "en-IN",
                },
            )
        finally:
            main.USE_MOCK_AI = previous_mode

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["enabled"])
        self.assertTrue(response.json()["mock"])
        self.assertEqual(
            response.json()["text"],
            "How should I water my cotton?",
        )

    def test_mock_mode_blocks_live_sarvam_routes(self):
        with patch.dict(os.environ, {"USE_MOCK_AI": "true"}), patch.object(
            voice_routes,
            "get_sarvam_client",
            side_effect=AssertionError("Sarvam client must not be created"),
        ) as get_sarvam_client:
            stt_response = self.client.post(
                "/voice/stt",
                files={"file": ("farmer.webm", b"fake audio", "audio/webm")},
            )
            tts_response = self.client.post(
                "/voice/tts",
                json={"text": "Test speech", "language_code": "en-IN"},
            )

        self.assertEqual(stt_response.status_code, 503)
        self.assertEqual(tts_response.status_code, 503)
        self.assertIn("disabled in mock mode", stt_response.json()["detail"])
        self.assertIn("disabled in mock mode", tts_response.json()["detail"])
        get_sarvam_client.assert_not_called()

    def test_sarvam_routes_are_disabled_when_mode_is_unset(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(HTTPException) as error:
                voice_routes.ensure_live_sarvam_enabled()

        self.assertEqual(error.exception.status_code, 503)

    def test_independent_sessions_do_not_share_conversation_memory(self):
        with authenticated_websocket(self.client) as first:
            first.send_json({
                "question": "I grow cotton",
                "language": "English",
                "conversation_id": "same-chat-id",
                "session_id": "farmer-one",
            })
            first.receive_json()

        with authenticated_websocket(self.client) as second:
            second.send_json({
                "question": "How often should I water my crops?",
                "language": "English",
                "conversation_id": "same-chat-id",
                "session_id": "farmer-two",
            })
            response = second.receive_json()

        self.assertEqual(main.conversations[("farmer-one", "same-chat-id")]["crop"], "cotton")
        self.assertIsNone(main.conversations[("farmer-two", "same-chat-id")]["crop"])
        self.assertIn("Which crop", response["message"])

    def test_independent_conversations_do_not_share_session_memory(self):
        with authenticated_websocket(self.client) as websocket:
            websocket.send_json({
                "question": "I grow cotton",
                "language": "English",
                "conversation_id": "chat-one",
                "session_id": "same-browser-session",
            })
            websocket.receive_json()

        with authenticated_websocket(self.client) as websocket:
            websocket.send_json({
                "question": "How often should I water my crops?",
                "language": "English",
                "conversation_id": "chat-two",
                "session_id": "same-browser-session",
            })
            response = websocket.receive_json()

        self.assertEqual(
            main.conversations[("same-browser-session", "chat-one")]["crop"],
            "cotton",
        )
        self.assertIsNone(
            main.conversations[("same-browser-session", "chat-two")]["crop"]
        )
        self.assertIn("Which crop", response["message"])

    def test_corrected_context_replaces_crop_soil_and_age(self):
        with authenticated_websocket(self.client) as websocket:
            def ask(question):
                websocket.send_json({
                    "question": question,
                    "language": "English",
                    "conversation_id": "correction-test",
                    "session_id": "correction-session",
                })
                return websocket.receive_json()

            ask("How often should I water cotton in sandy soil? My crop is 30 days old.")
            corrected = ask(
                "Actually, the crop is maize and my soil is clay soil; "
                "it is 45 days old. I switched to urea."
            )
            follow_up = ask("When should I irrigate?")
            remembered = ask("What details do you remember?")

        self.assertEqual(corrected["entities"]["crop"], "maize")
        self.assertEqual(corrected["entities"]["soil_type"], "clay soil")
        self.assertEqual(corrected["entities"]["crop_age"], "45 days")
        self.assertEqual(corrected["entities"]["fertilizer"], "urea")
        self.assertIn("maize", follow_up["message"].lower())
        self.assertIn("clay", follow_up["message"].lower())
        self.assertIn("45 days", follow_up["message"].lower())
        self.assertNotIn("sandy", follow_up["message"].lower())
        self.assertEqual(follow_up["entities"]["fertilizer"], "urea")
        self.assertIn("Fertilizer: urea", remembered["message"])

    def test_symptom_follow_up_retains_pest_and_retrieves_source(self):
        with authenticated_websocket(self.client) as websocket:
            def ask(question):
                websocket.send_json({
                    "question": question,
                    "language": "English",
                    "conversation_id": "symptom-follow-up",
                    "session_id": "aphid-session",
                })
                return websocket.receive_json()

            first = ask(
                "My cotton has aphids and the leaves are shiny with honeydew."
            )
            follow_up = ask("What about the curled leaves?")

        self.assertEqual(first["entities"]["crop"], "cotton")
        self.assertEqual(first["entities"]["pest"], "aphid")
        self.assertEqual(follow_up["entities"]["disease_symptom"], "leaf_curl")
        self.assertEqual(follow_up["entities"]["pest"], "aphid")
        self.assertEqual(
            follow_up["source_url"],
            "https://agritech.tnau.ac.in/crop_protection/cotton/"
            "crop_prot_crop_insectpest%20_cotton_11.html",
        )
        self.assertEqual(
            follow_up["source_metadata"]["geographic_scope"],
            "Tamil Nadu; diagnostic reference",
        )

    def test_fertilizer_query_routes_correctly_and_remembers_crop(self):
        """User asks 'What fertilizer is suitable for tomato plants?':
        verifies routing to fertilizer intent and remembering crop tomato.
        """
        intent, score = main.detect_intent("What fertilizer is suitable for tomato plants?")
        self.assertEqual(intent, "fertilizer")
        self.assertGreaterEqual(score, 0.35)

        with authenticated_websocket(self.client) as websocket:
            websocket.send_json({
                "question": "What fertilizer is suitable for tomato plants?",
                "language": "English",
                "conversation_id": "fertilizer-tomato-conv",
                "session_id": "fertilizer-tomato-session",
            })
            response = websocket.receive_json()

        self.assertEqual(response["intent"], "fertilizer")
        self.assertEqual(response["entities"]["crop"], "tomato")
        self.assertIn("tomato", response["message"].lower())
        self.assertIn("fertilizer", response["message"].lower())

    def test_fertilizer_query_with_prior_remembered_crop(self):
        """User establishes crop first, then asks a fertilizer question."""
        with authenticated_websocket(self.client) as websocket:
            def ask(question):
                websocket.send_json({
                    "question": question,
                    "language": "English",
                    "conversation_id": "fertilizer-prior-crop",
                    "session_id": "fertilizer-prior-session",
                })
                return websocket.receive_json()

            first = ask("I am growing tomato.")
            self.assertEqual(first["entities"]["crop"], "tomato")

            second = ask("What fertilizer is suitable?")
            self.assertEqual(second["intent"], "fertilizer")
            self.assertEqual(second["entities"]["crop"], "tomato")
            self.assertIn("tomato", second["message"].lower())


if __name__ == "__main__":
    unittest.main()
