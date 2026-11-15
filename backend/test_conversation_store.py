"""Persistence and isolation tests for SQLite conversation state."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

import test_environment
import main
import knowledge_base
from conversation_store import ConversationStore
from websocket_test_utils import authenticated_websocket


class ConversationStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(
            prefix="farmsaathi-sqlite-test-"
        )
        self.database_path = os.path.join(self.directory.name, "farmsaathi.db")

    def tearDown(self):
        self.directory.cleanup()

    def test_application_startup_uses_isolated_databases(self):
        temporary_root = Path(self.directory.name)
        document_database = temporary_root / "documents"
        curated_database = temporary_root / "curated"
        conversation_database = temporary_root / "conversations.sqlite3"
        script = """
import chromadb
from pathlib import Path

document_path = Path(__import__('os').environ['FARMSAATHI_DOCUMENT_DB_PATH'])
client = chromadb.PersistentClient(path=str(document_path))
client.get_or_create_collection('farm_document_chunks')
client.close()

import main

assert main.conversation_store.database_path == Path(
    __import__('os').environ['FARMSAATHI_CONVERSATION_DB_PATH']
).resolve()
assert main.document_retriever.db_path == document_path.resolve()
main.document_retriever.close()
"""
        environment = os.environ.copy()
        environment.update({
            "FARMSAATHI_CONVERSATION_DB_PATH": str(conversation_database),
            "FARMSAATHI_KNOWLEDGE_DB_PATH": str(curated_database),
            "FARMSAATHI_DOCUMENT_RETRIEVAL": "true",
            "FARMSAATHI_DOCUMENT_DB_PATH": str(document_database),
            "FARMSAATHI_INTENT_MODEL": "",
            "HF_HUB_OFFLINE": "1",
            "USE_MOCK_AI": "true",
            "FARMSAATHI_WEATHER_API_URL": "",
            "FARMSAATHI_MANDI_API_URL": "",
            "FARMSAATHI_MANDI_API_KEY": "",
            "FARMSAATHI_SCHEMES_API_URL": "",
            "FARMSAATHI_SCHEMES_API_KEY": "",
        })

        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=Path(__file__).resolve().parent,
            env=environment,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertTrue(conversation_database.is_file())
        self.assertTrue((curated_database / "chroma.sqlite3").is_file())

    def test_enabled_startup_rejects_missing_document_database_configuration(self):
        environment = os.environ.copy()
        environment.update({
            "FARMSAATHI_DOCUMENT_RETRIEVAL": "true",
            "FARMSAATHI_DOCUMENT_DB_PATH": "",
            "FARMSAATHI_INTENT_MODEL": "",
        })
        completed = subprocess.run(
            [sys.executable, "-c", "import main"],
            cwd=Path(__file__).resolve().parent,
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("FARMSAATHI_DOCUMENT_DB_PATH is not configured", completed.stderr)

    def test_document_retriever_closes_during_application_shutdown(self):
        class CloseProbe:
            closed = False

            def close(self):
                self.closed = True

        previous_retriever = main.document_retriever
        probe = CloseProbe()
        main.document_retriever = probe
        try:
            with TestClient(main.app):
                pass
        finally:
            main.document_retriever = previous_retriever

        self.assertTrue(probe.closed)

    def test_default_application_databases_are_test_only(self):
        test_root = Path(test_environment._test_database_root.name).resolve()

        self.assertTrue(main.conversation_store.database_path.is_relative_to(test_root))
        self.assertTrue(
            knowledge_base._knowledge_store.path.resolve().is_relative_to(test_root)
        )

    @staticmethod
    def populated_state(**overrides):
        state = {
            "crop": "cotton",
            "soil_type": "black soil",
            "crop_age": "30 days",
            "pest": "aphid",
            "disease_symptom": "yellowing",
            "irrigation_need": "dry_soil",
            "fertilizer": "urea",
            "preferred_language": "Hindi",
            "last_intent": "irrigation",
            "awaiting": None,
        }
        state.update(overrides)
        return state

    def test_state_and_messages_survive_closing_and_reopening_database(self):
        store = ConversationStore(self.database_path, retention_days=0)
        expected = self.populated_state()
        store.save_turn(
            "browser-session",
            "chat-one",
            "मेरी कपास में पानी कब देना चाहिए?",
            "मिट्टी की नमी जाँचें।",
            "Hindi",
            "irrigation",
            expected,
        )
        del store

        reopened = ConversationStore(self.database_path, retention_days=0)
        self.assertEqual(
            reopened.load_state("browser-session", "chat-one"),
            expected,
        )
        messages = reopened.get_messages("browser-session", "chat-one")
        self.assertEqual([message["role"] for message in messages], ["user", "assistant"])
        self.assertEqual(
            [message["content"] for message in messages],
            ["मेरी कपास में पानी कब देना चाहिए?", "मिट्टी की नमी जाँचें।"],
        )

    def test_restart_simulation_restores_memory_for_websocket(self):
        previous_store = main.conversation_store
        store = ConversationStore(self.database_path, retention_days=0)
        main.conversation_store = store
        main.conversations.clear()
        try:
            with authenticated_websocket(TestClient(main.app)) as websocket:
                websocket.send_json({
                    "question": (
                        "My cotton crop is 30 days old in black soil. "
                        "When should I irrigate?"
                    ),
                    "language": "English",
                    "session_id": "persistent-browser",
                    "conversation_id": "persistent-chat",
                })
                first = websocket.receive_json()
            self.assertEqual(first["entities"]["crop"], "cotton")
            self.assertEqual(first["entities"]["soil_type"], "black soil")

            store = ConversationStore(self.database_path, retention_days=0)
            main.conversation_store = store
            main.conversations.clear()
            with authenticated_websocket(TestClient(main.app)) as websocket:
                websocket.send_json({
                    "question": "When should I irrigate?",
                    "language": "English",
                    "session_id": "persistent-browser",
                    "conversation_id": "persistent-chat",
                })
                after_restart = websocket.receive_json()

            self.assertEqual(after_restart["entities"]["crop"], "cotton")
            self.assertEqual(after_restart["entities"]["soil_type"], "black soil")
            self.assertIn("cotton", after_restart["message"].lower())
        finally:
            main.conversation_store = previous_store
            main.conversations.clear()

    def test_age_and_soil_follow_ups_preserve_crop_and_persist_symptom_detail(self):
        previous_store = main.conversation_store
        main.conversation_store = ConversationStore(
            self.database_path,
            retention_days=0,
        )
        main.conversations.clear()
        try:
            with authenticated_websocket(TestClient(main.app)) as websocket:
                responses = []
                for question in (
                    "My tomato leaves are turning yellow.",
                    "The older lower leaves are yellow, and the crop is 45 days old.",
                    "The soil is black soil.",
                ):
                    websocket.send_json({
                        "question": question,
                        "language": "English",
                        "session_id": "age-follow-up-session",
                        "conversation_id": "tomato-chat",
                    })
                    responses.append(websocket.receive_json())

            state = main.conversation_store.load_state(
                "age-follow-up-session",
                "tomato-chat",
            )
            self.assertEqual(state["crop"], "tomato")
            self.assertEqual(state["crop_age"], "45 days")
            self.assertEqual(state["soil_type"], "black soil")
            self.assertEqual(
                state["disease_symptom"],
                "yellowing of older lower leaves",
            )
            self.assertEqual(responses[1]["entities"]["crop"], "tomato")
            self.assertEqual(responses[1]["entities"]["crop_age"], "45 days")
            self.assertEqual(responses[2]["entities"]["crop"], "tomato")

            reopened = ConversationStore(self.database_path, retention_days=0)
            persisted = reopened.load_state(
                "age-follow-up-session",
                "tomato-chat",
            )
            self.assertEqual(persisted, state)
            self.assertEqual(
                len(reopened.get_messages("age-follow-up-session", "tomato-chat")),
                6,
            )
        finally:
            main.conversation_store = previous_store
            main.conversations.clear()

    def test_age_only_follow_up_keeps_crop_after_reopening_sqlite(self):
        previous_store = main.conversation_store
        main.conversation_store = ConversationStore(
            self.database_path,
            retention_days=0,
        )
        main.conversations.clear()
        try:
            with authenticated_websocket(TestClient(main.app)) as websocket:
                for question in (
                    "My tomato leaves are turning yellow.",
                    "45 days old",
                ):
                    websocket.send_json({
                        "question": question,
                        "language": "English",
                        "session_id": "age-only-session",
                        "conversation_id": "tomato-age-chat",
                    })
                    response = websocket.receive_json()

            self.assertEqual(response["entities"]["crop"], "tomato")
            self.assertEqual(response["entities"]["crop_age"], "45 days")
            self.assertEqual(
                main.conversation_store.load_state(
                    "age-only-session",
                    "tomato-age-chat",
                )["crop"],
                "tomato",
            )

            reopened = ConversationStore(self.database_path, retention_days=0)
            persisted = reopened.load_state(
                "age-only-session",
                "tomato-age-chat",
            )
            self.assertEqual(persisted["crop"], "tomato")
            self.assertEqual(persisted["crop_age"], "45 days")
            self.assertEqual(persisted["disease_symptom"], "yellowing")
        finally:
            main.conversation_store = previous_store
            main.conversations.clear()

    def test_legacy_age_saved_as_crop_is_recovered_from_message_history(self):
        previous_store = main.conversation_store
        store = ConversationStore(self.database_path, retention_days=0)
        main.conversation_store = store
        main.conversations.clear()
        original_state = self.populated_state(
            crop="tomato",
            crop_age=None,
            disease_symptom="yellowing",
            preferred_language="English",
            last_intent="crop_health",
        )
        store.save_turn(
            "legacy-age-session",
            "legacy-tomato-chat",
            "My tomato leaves are turning yellow.",
            "Previous response.",
            "English",
            "crop_health",
            original_state,
        )
        legacy_state = {
            **original_state,
            "crop": "45 days old",
            "crop_age": "45 days",
        }
        store.save_turn(
            "legacy-age-session",
            "legacy-tomato-chat",
            "The older lower leaves are yellow, and the crop is 45 days old.",
            "Previous response.",
            "English",
            "crop_health",
            legacy_state,
        )

        try:
            with authenticated_websocket(TestClient(main.app)) as websocket:
                websocket.send_json({
                    "question": "What details do you remember?",
                    "language": "English",
                    "session_id": "legacy-age-session",
                    "conversation_id": "legacy-tomato-chat",
                })
                response = websocket.receive_json()

            self.assertEqual(response["entities"]["crop"], "tomato")
            self.assertEqual(response["entities"]["crop_age"], "45 days")
            self.assertEqual(
                response["entities"]["disease_symptom"],
                "yellowing of older lower leaves",
            )
            self.assertIn("Crop: tomato", response["message"])
            self.assertIn("Symptoms: yellowing of older lower leaves", response["message"])

            reopened = ConversationStore(self.database_path, retention_days=0)
            persisted = reopened.load_state(
                "legacy-age-session",
                "legacy-tomato-chat",
            )
            self.assertEqual(persisted["crop"], "tomato")
            self.assertEqual(persisted["crop_age"], "45 days")
            self.assertEqual(
                persisted["disease_symptom"],
                "yellowing of older lower leaves",
            )
        finally:
            main.conversation_store = previous_store
            main.conversations.clear()

    def test_different_session_and_conversation_keys_do_not_share_state(self):
        store = ConversationStore(self.database_path, retention_days=0)
        store.save_turn(
            "same-session",
            "first-chat",
            "I grow cotton.",
            "Saved.",
            "English",
            "crop_advisory",
            self.populated_state(crop="cotton"),
        )
        store.save_turn(
            "same-session",
            "second-chat",
            "I grow maize.",
            "Saved.",
            "English",
            "crop_advisory",
            self.populated_state(crop="maize"),
        )
        store.save_turn(
            "different-session",
            "first-chat",
            "I grow tomato.",
            "Saved.",
            "English",
            "crop_advisory",
            self.populated_state(crop="tomato"),
        )

        self.assertEqual(store.load_state("same-session", "first-chat")["crop"], "cotton")
        self.assertEqual(store.load_state("same-session", "second-chat")["crop"], "maize")
        self.assertEqual(
            store.load_state("different-session", "first-chat")["crop"],
            "tomato",
        )

    def test_invalid_ids_and_retention_policy(self):
        store = ConversationStore(self.database_path, retention_days=1)
        state = self.populated_state()
        with self.assertRaises(ValueError):
            store.load_state("", "chat")
        with self.assertRaises(ValueError):
            store.save_turn(
                "session",
                "x" * 201,
                "question",
                "answer",
                "English",
                "general",
                state,
            )

        store.save_turn(
            "old-session",
            "old-chat",
            "question",
            "answer",
            "English",
            "general",
            state,
        )
        store.save_turn(
            "recent-session",
            "recent-chat",
            "question",
            "answer",
            "English",
            "general",
            state,
        )
        with store._connection() as connection:
            connection.execute(
                """
                UPDATE conversations
                SET updated_at = '2000-01-01T00:00:00+00:00'
                WHERE session_id = ? AND conversation_id = ?
                """,
                ("old-session", "old-chat"),
            )

        self.assertEqual(store.prune_expired(), 1)
        self.assertEqual(store.load_state("old-session", "old-chat")["crop"], None)
        self.assertEqual(
            store.load_state("recent-session", "recent-chat")["crop"],
            "cotton",
        )
