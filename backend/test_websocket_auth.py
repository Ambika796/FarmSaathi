"""Authentication and ownership tests for the chat WebSocket."""

import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

import test_environment
import main
from conversation_store import ConversationStore
from security import ws_connect_rate_limiter, ws_message_rate_limiter


class WebSocketAuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.previous_store = main.conversation_store
        self.database_directory = tempfile.TemporaryDirectory(
            prefix="farmsaathi-ws-auth-"
        )
        main.conversation_store = ConversationStore(
            os.path.join(self.database_directory.name, "test.db"),
            retention_days=0,
        )
        main.conversations.clear()
        self.store = main.conversation_store
        self.client = TestClient(main.app)
        ws_connect_rate_limiter.reset()
        ws_message_rate_limiter.reset()

    def tearDown(self):
        self.client.close()
        main.conversation_store = self.previous_store
        main.conversations.clear()
        self.database_directory.cleanup()

    def _assert_rejected_before_memory_access(self, payload, expected_code):
        with (
            patch.object(self.store, "load_state", wraps=self.store.load_state) as load_state,
            patch.object(self.store, "save_turn", wraps=self.store.save_turn) as save_turn,
        ):
            with self.client.websocket_connect("/ws") as websocket:
                websocket.send_json(payload)
                response = websocket.receive_json()
                self.assertEqual(response["type"], "error")
                self.assertEqual(response["code"], expected_code)
                with self.assertRaises(WebSocketDisconnect):
                    websocket.receive_json()

        load_state.assert_not_called()
        save_turn.assert_not_called()

    def test_missing_token_is_rejected_before_memory_access(self):
        session_id, _ = self.store.create_session()
        self._assert_rejected_before_memory_access(
            {
                "session_id": session_id,
                "question": "What crop did I tell you?",
                "conversation_id": "missing-token-chat",
            },
            "authentication_required",
        )

    def test_invalid_token_is_rejected_before_memory_access(self):
        session_id, _ = self.store.create_session()
        self._assert_rejected_before_memory_access(
            {
                "session_id": session_id,
                "session_token": "invalid-session-token-value",
                "question": "What crop did I tell you?",
                "conversation_id": "invalid-token-chat",
            },
            "authentication_failed",
        )

    def test_mismatched_session_id_is_rejected_before_memory_access(self):
        session_id, session_token = self.store.create_session()
        other_session_id, _ = self.store.create_session()
        self._assert_rejected_before_memory_access(
            {
                "session_id": other_session_id,
                "session_token": session_token,
                "question": "What crop did I tell you?",
                "conversation_id": "mismatched-session-chat",
            },
            "authentication_failed",
        )

    def test_session_a_cannot_access_session_b_conversation(self):
        session_a, token_a = self.store.create_session()
        session_b, _ = self.store.create_session()
        conversation_id = "private-session-b-chat"
        private_state = {
            "crop": "cotton",
            "soil_type": "black soil",
            "preferred_language": "English",
        }
        self.store.save_turn(
            session_id=session_b,
            conversation_id=conversation_id,
            question="My crop is cotton.",
            answer="Saved privately.",
            language="English",
            intent="general",
            state=private_state,
        )
        state_before = self.store.load_state(session_b, conversation_id)
        messages_before = self.store.get_messages(session_b, conversation_id)

        self._assert_rejected_before_memory_access(
            {
                "session_id": session_b,
                "session_token": token_a,
                "question": "What crop did I tell you?",
                "conversation_id": conversation_id,
            },
            "authentication_failed",
        )

        self.assertNotEqual(session_a, session_b)
        self.assertEqual(
            self.store.load_state(session_b, conversation_id),
            state_before,
        )
        self.assertEqual(
            self.store.get_messages(session_b, conversation_id),
            messages_before,
        )

    def test_authenticated_websocket_processes_and_persists_question(self):
        session_id, session_token = self.store.create_session()
        conversation_id = "authenticated-normal-question"
        with self.client.websocket_connect("/ws") as websocket:
            websocket.send_json({
                "session_id": session_id,
                "session_token": session_token,
                "question": "How can I improve soil health?",
                "language": "English",
                "conversation_id": conversation_id,
            })
            response = websocket.receive_json()

        self.assertEqual(response["type"], "assistant_response")
        self.assertEqual(
            response["entities"]["preferred_language"],
            "English",
        )
        saved = self.store.get_messages(session_id, conversation_id)
        self.assertEqual(len(saved), 2)
        self.assertEqual(saved[0]["content"], "How can I improve soil health?")


if __name__ == "__main__":
    unittest.main()
