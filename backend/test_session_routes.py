"""Tests for FarmSaathi Session Management and Conversation History REST APIs (Weeks 5-6, Step 3)."""

import unittest
from fastapi.testclient import TestClient

import test_environment
from main import app, conversation_store


class SessionRoutesTests(unittest.TestCase):
    """Test suite for session creation, listing, retrieval, deletion, and cross-session security."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.store = conversation_store
        assert cls.store is not None, "ConversationStore must be initialized for tests."

    def setUp(self):
        # Clean state for reliable testing
        self.client = TestClient(app)

    def test_create_session(self):
        """Verify POST /api/sessions creates an unpredictable session identifier and token."""
        response = self.client.post("/api/sessions")
        self.assertEqual(response.status_code, 201)

        data = response.json()
        self.assertIn("session_id", data)
        self.assertIn("session_token", data)
        self.assertIn("created_at", data)

        session_id = data["session_id"]
        session_token = data["session_token"]

        self.assertTrue(session_id.startswith("sess_"))
        self.assertGreaterEqual(len(session_token), 32)

        # Call again: verify high-entropy unpredictability (no duplicate identifiers)
        response2 = self.client.post("/api/sessions")
        self.assertEqual(response2.status_code, 201)
        data2 = response2.json()
        self.assertNotEqual(data["session_id"], data2["session_id"])
        self.assertNotEqual(data["session_token"], data2["session_token"])

    def test_create_session_does_not_accept_arbitrary_client_ownership(self):
        """Verify arbitrary client-provided session IDs cannot hijack or dictate new sessions."""
        spoofed_payload = {
            "session_id": "malicious-admin-session-hijack",
            "session_token": "client-chosen-insecure-token",
        }
        response = self.client.post("/api/sessions", json=spoofed_payload)
        self.assertEqual(response.status_code, 201)

        data = response.json()
        # Server must generate its own ID and token, ignoring client claims
        self.assertNotEqual(data["session_id"], "malicious-admin-session-hijack")
        self.assertNotEqual(data["session_token"], "client-chosen-insecure-token")
        self.assertTrue(data["session_id"].startswith("sess_"))

    def test_unauthenticated_requests_are_rejected(self):
        """Verify history operations reject missing or invalid credentials with HTTP 401."""
        # 1. Missing header
        res1 = self.client.get("/api/conversations")
        self.assertEqual(res1.status_code, 401)
        self.assertIn("credentials required", res1.json()["detail"].lower())

        # 2. Invalid bearer token
        headers = {"Authorization": "Bearer definitely-invalid-fake-token-123456"}
        res2 = self.client.get("/api/conversations", headers=headers)
        self.assertEqual(res2.status_code, 401)
        self.assertIn("invalid or expired", res2.json()["detail"].lower())

        # 3. Empty bearer
        res3 = self.client.get("/api/conversations", headers={"Authorization": "Bearer "})
        self.assertEqual(res3.status_code, 401)

    def test_list_conversations_for_authenticated_session(self):
        """Verify conversations returned belong strictly to the authenticated session."""
        # Create Session A
        res_a = self.client.post("/api/sessions")
        sess_a = res_a.json()
        token_a = sess_a["session_token"]
        id_a = sess_a["session_id"]

        # Create Session B
        res_b = self.client.post("/api/sessions")
        sess_b = res_b.json()
        token_b = sess_b["session_token"]
        id_b = sess_b["session_id"]

        # Insert 2 conversations for Session A
        self.store.save_turn(
            session_id=id_a,
            conversation_id="conv-a1",
            question="What is the best pesticide for tomato leaf curl?",
            answer="Use neem oil spray or approved insecticides.",
            language="English",
            intent="crop_health",
            state={"crop": "tomato", "preferred_language": "English"},
        )
        self.store.save_turn(
            session_id=id_a,
            conversation_id="conv-a2",
            question="How often should I irrigate wheat?",
            answer="Irrigate wheat every 10-14 days depending on soil moisture.",
            language="English",
            intent="irrigation",
            state={"crop": "wheat", "preferred_language": "English"},
        )

        # Insert 1 conversation for Session B
        self.store.save_turn(
            session_id=id_b,
            conversation_id="conv-b1",
            question="ಕಬ್ಬಿನ ಬೆಳೆಗೆ ರಸಗೊಬ್ಬರ ಪ್ರಮಾಣ ಎಷ್ಟು?",
            answer="ಕಬ್ಬಿಗೆ ಸಾರಜನಕ, ರಂಜಕ ಮತ್ತು ಪೊಟ್ಯಾಷ್ ಸಮತೋಲನದಲ್ಲಿ ನೀಡಿ.",
            language="Kannada",
            intent="fertilizer",
            state={"crop": "sugarcane", "preferred_language": "Kannada"},
        )

        # Query Session A
        headers_a = {"Authorization": f"Bearer {token_a}"}
        resp_a = self.client.get("/api/conversations", headers=headers_a)
        self.assertEqual(resp_a.status_code, 200)
        data_a = resp_a.json()

        self.assertEqual(data_a["session_id"], id_a)
        self.assertEqual(data_a["total"], 2)
        conv_ids_a = [c["conversation_id"] for c in data_a["conversations"]]
        self.assertIn("conv-a1", conv_ids_a)
        self.assertIn("conv-a2", conv_ids_a)
        self.assertNotIn("conv-b1", conv_ids_a)

        # Verify preview and title generation
        for c in data_a["conversations"]:
            self.assertTrue(len(c["title"]) > 0)
            self.assertTrue(len(c["preview"]) > 0)
            self.assertGreaterEqual(c["message_count"], 2)

        # Query Session B
        headers_b = {"Authorization": f"Bearer {token_b}"}
        resp_b = self.client.get("/api/conversations", headers=headers_b)
        self.assertEqual(resp_b.status_code, 200)
        data_b = resp_b.json()

        self.assertEqual(data_b["session_id"], id_b)
        self.assertEqual(data_b["total"], 1)
        conv_ids_b = [c["conversation_id"] for c in data_b["conversations"]]
        self.assertIn("conv-b1", conv_ids_b)
        self.assertNotIn("conv-a1", conv_ids_b)

    def test_conversation_messages_chronological_ordering(self):
        """Verify messages are retrieved in ascending chronological order."""
        res = self.client.post("/api/sessions")
        sess = res.json()
        token = sess["session_token"]
        session_id = sess["session_id"]
        conv_id = "conv-order-test"

        # Turn 1
        self.store.save_turn(
            session_id=session_id,
            conversation_id=conv_id,
            question="Question 1: Soil pH?",
            answer="Answer 1: Ideal pH is 6.5.",
            language="English",
            intent="soil",
            state={},
        )
        # Turn 2
        self.store.save_turn(
            session_id=session_id,
            conversation_id=conv_id,
            question="Question 2: Yellow leaves?",
            answer="Answer 2: Nitrogen deficiency.",
            language="English",
            intent="crop_health",
            state={},
        )

        headers = {"Authorization": f"Bearer {token}"}
        resp = self.client.get(f"/api/conversations/{conv_id}/messages", headers=headers)
        self.assertEqual(resp.status_code, 200)

        data = resp.json()
        self.assertEqual(data["conversation_id"], conv_id)
        messages = data["messages"]
        self.assertEqual(len(messages), 4)

        # Verify chronological order
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[0]["content"], "Question 1: Soil pH?")
        self.assertEqual(messages[1]["role"], "assistant")
        self.assertEqual(messages[1]["content"], "Answer 1: Ideal pH is 6.5.")
        self.assertEqual(messages[2]["role"], "user")
        self.assertEqual(messages[2]["content"], "Question 2: Yellow leaves?")
        self.assertEqual(messages[3]["role"], "assistant")
        self.assertEqual(messages[3]["content"], "Answer 2: Nitrogen deficiency.")
        self.assertLess(messages[0]["id"], messages[2]["id"])

    def test_cross_session_read_isolation(self):
        """Verify that Session A cannot retrieve messages belonging to Session B (returns 404)."""
        sess_a = self.client.post("/api/sessions").json()
        sess_b = self.client.post("/api/sessions").json()

        conv_id_b = "conv-b-private"
        self.store.save_turn(
            session_id=sess_b["session_id"],
            conversation_id=conv_id_b,
            question="Private question of Farmer B",
            answer="Private answer for Farmer B",
            language="English",
            intent="general",
            state={},
        )

        # Session A attempts to read Session B's conversation
        headers_a = {"Authorization": f"Bearer {sess_a['session_token']}"}
        resp = self.client.get(f"/api/conversations/{conv_id_b}/messages", headers=headers_a)
        # Must return 404 Not Found to prevent enumeration
        self.assertEqual(resp.status_code, 404)
        self.assertIn("not found", resp.json()["detail"].lower())

    def test_cross_session_delete_isolation(self):
        """Verify that Session A cannot delete Session B's conversation."""
        sess_a = self.client.post("/api/sessions").json()
        sess_b = self.client.post("/api/sessions").json()

        conv_id_b = "conv-b-protected"
        self.store.save_turn(
            session_id=sess_b["session_id"],
            conversation_id=conv_id_b,
            question="Protected question of Farmer B",
            answer="Protected answer for Farmer B",
            language="English",
            intent="general",
            state={},
        )

        # Session A attempts to delete Session B's conversation
        headers_a = {"Authorization": f"Bearer {sess_a['session_token']}"}
        resp = self.client.delete(f"/api/conversations/{conv_id_b}", headers=headers_a)
        self.assertEqual(resp.status_code, 404)

        # Verify Session B's conversation and messages are still 100% intact
        headers_b = {"Authorization": f"Bearer {sess_b['session_token']}"}
        check_b = self.client.get(f"/api/conversations/{conv_id_b}/messages", headers=headers_b)
        self.assertEqual(check_b.status_code, 200)
        self.assertEqual(len(check_b.json()["messages"]), 2)

    def test_valid_deletion_works(self):
        """Verify the legitimate owner can delete a conversation and its messages cascade."""
        sess = self.client.post("/api/sessions").json()
        conv_id = "conv-to-delete"

        self.store.save_turn(
            session_id=sess["session_id"],
            conversation_id=conv_id,
            question="Temporary question",
            answer="Temporary answer",
            language="English",
            intent="general",
            state={},
        )

        headers = {"Authorization": f"Bearer {sess['session_token']}"}

        # Verify it exists first
        before = self.client.get(f"/api/conversations/{conv_id}/messages", headers=headers)
        self.assertEqual(before.status_code, 200)

        # Delete conversation
        del_resp = self.client.delete(f"/api/conversations/{conv_id}", headers=headers)
        self.assertEqual(del_resp.status_code, 200)
        self.assertTrue(del_resp.json()["success"])

        # Attempt to read again: should now be 404
        after = self.client.get(f"/api/conversations/{conv_id}/messages", headers=headers)
        self.assertEqual(after.status_code, 404)

        # List conversations should now show total 0
        list_resp = self.client.get("/api/conversations", headers=headers)
        self.assertEqual(list_resp.json()["total"], 0)

    def test_pagination(self):
        """Verify limit and offset pagination on conversation listing and message retrieval."""
        sess = self.client.post("/api/sessions").json()
        token = sess["session_token"]
        session_id = sess["session_id"]
        headers = {"Authorization": f"Bearer {token}"}

        for i in range(5):
            self.store.save_turn(
                session_id=session_id,
                conversation_id=f"conv-page-{i}",
                question=f"Question number {i}",
                answer=f"Answer number {i}",
                language="English",
                intent="general",
                state={},
            )

        # Page 1 (limit 2, offset 0)
        p1 = self.client.get("/api/conversations?limit=2&offset=0", headers=headers).json()
        self.assertEqual(len(p1["conversations"]), 2)
        self.assertEqual(p1["total"], 5)

        # Page 2 (limit 2, offset 2)
        p2 = self.client.get("/api/conversations?limit=2&offset=2", headers=headers).json()
        self.assertEqual(len(p2["conversations"]), 2)
        self.assertNotEqual(
            p1["conversations"][0]["conversation_id"],
            p2["conversations"][0]["conversation_id"],
        )

        # Page 3 (limit 2, offset 4)
        p3 = self.client.get("/api/conversations?limit=2&offset=4", headers=headers).json()
        self.assertEqual(len(p3["conversations"]), 1)

        # Page beyond total (limit 2, offset 10)
        p4 = self.client.get("/api/conversations?limit=2&offset=10", headers=headers).json()
        self.assertEqual(len(p4["conversations"]), 0)

        # Validation on invalid limits
        bad_limit = self.client.get("/api/conversations?limit=0", headers=headers)
        self.assertEqual(bad_limit.status_code, 422)

    def test_existing_conversations_remain_accessible_to_legitimate_owners(self):
        """Verify pre-existing conversations are accessible once a legitimate session token is bound."""
        legacy_session_id = "legacy-farm-session-12345"
        legacy_conv_id = "legacy-chat-001"

        # Simulate pre-existing conversation stored prior to Step 3
        self.store.save_turn(
            session_id=legacy_session_id,
            conversation_id=legacy_conv_id,
            question="Legacy farmer question before token migration",
            answer="Legacy agricultural answer",
            language="Hindi",
            intent="crop_health",
            state={"crop": "cotton", "preferred_language": "Hindi"},
        )

        # Legitimate owner session token is bound to this legacy session ID
        _, token = self.store.create_session(session_id=legacy_session_id)

        # Legitimate owner presents token -> can access their conversation history
        headers = {"Authorization": f"Bearer {token}"}
        resp = self.client.get("/api/conversations", headers=headers)
        self.assertEqual(resp.status_code, 200)

        data = resp.json()
        self.assertEqual(data["session_id"], legacy_session_id)
        self.assertEqual(data["total"], 1)
        self.assertEqual(data["conversations"][0]["conversation_id"], legacy_conv_id)

        # Messages can be retrieved
        msg_resp = self.client.get(
            f"/api/conversations/{legacy_conv_id}/messages", headers=headers
        )
        self.assertEqual(msg_resp.status_code, 200)
        self.assertEqual(len(msg_resp.json()["messages"]), 2)

    def test_x_session_token_header_supported(self):
        """Verify X-Session-Token header is supported alongside Authorization Bearer."""
        sess = self.client.post("/api/sessions").json()
        headers = {"X-Session-Token": sess["session_token"]}
        resp = self.client.get("/api/conversations", headers=headers)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["session_id"], sess["session_id"])

    def test_session_id_header_mismatch_rejected(self):
        """Verify token cannot be used with a mismatched X-Session-ID header."""
        sess = self.client.post("/api/sessions").json()
        headers = {
            "Authorization": f"Bearer {sess['session_token']}",
            "X-Session-ID": "mismatched-session-id-attempt",
        }
        resp = self.client.get("/api/conversations", headers=headers)
        self.assertEqual(resp.status_code, 401)

    def test_malformed_identifier_rejected(self):
        """Verify malicious or malformed conversation IDs in path are rejected cleanly."""
        sess = self.client.post("/api/sessions").json()
        headers = {"Authorization": f"Bearer {sess['session_token']}"}

        # Path traversal
        resp = self.client.get("/api/conversations/..%2Ftraversal/messages", headers=headers)
        # Either 400 Bad Request from validate_identifier or 404 from route resolver
        self.assertIn(resp.status_code, (400, 404))


if __name__ == "__main__":
    unittest.main()
