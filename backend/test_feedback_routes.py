"""Tests for FarmSaathi Feedback Mechanism and Response Rating APIs (Weeks 5-6, Step 4)."""

import unittest
from fastapi.testclient import TestClient

import test_environment
from main import app, conversation_store


class FeedbackRoutesTests(unittest.TestCase):
    """Test suite for submitting, updating, listing, and securing assistant response feedback."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.store = conversation_store
        assert cls.store is not None, "ConversationStore must be initialized for tests."

    def setUp(self):
        self.client = TestClient(app)

    def _create_authenticated_chat(self):
        """Helper to create a session, conversation, and a turn with user and assistant messages."""
        # 1. Create session
        sess_resp = self.client.post("/api/sessions")
        self.assertEqual(sess_resp.status_code, 201)
        sess = sess_resp.json()
        token = sess["session_token"]
        session_id = sess["session_id"]
        headers = {"Authorization": f"Bearer {token}"}

        # 2. Populate conversation with turn
        conv_id = f"conv-{session_id[-8:]}"
        self.store.save_turn(
            session_id=session_id,
            conversation_id=conv_id,
            question="How to control tomato leaf curl disease?",
            answer="Tomato leaf curl is transmitted by whiteflies. Apply neem oil spray or approved insecticides.",
            language="English",
            intent="crop_health",
            state={"crop": "tomato"},
        )

        # 3. Retrieve messages to obtain message IDs
        msgs = self.store.get_conversation_messages_paginated(
            session_id=session_id,
            conversation_id=conv_id,
        )
        self.assertEqual(len(msgs), 2)
        user_msg = next(m for m in msgs if m["role"] == "user")
        asst_msg = next(m for m in msgs if m["role"] == "assistant")

        return {
            "session_id": session_id,
            "session_token": token,
            "headers": headers,
            "conversation_id": conv_id,
            "user_msg_id": user_msg["id"],
            "asst_msg_id": asst_msg["id"],
        }

    def test_submit_helpful_feedback_success(self):
        """Verify an authenticated farmer can submit a 'helpful' (thumbs up) rating for an assistant response."""
        data = self._create_authenticated_chat()
        payload = {
            "conversation_id": data["conversation_id"],
            "message_id": data["asst_msg_id"],
            "rating": "helpful",
            "comment": "Very accurate and helpful remedy.",
        }

        resp = self.client.post("/api/feedback", json=payload, headers=data["headers"])
        self.assertEqual(resp.status_code, 200)

        res_json = resp.json()
        self.assertIn("feedback_id", res_json)
        self.assertTrue(res_json["feedback_id"].startswith("fb-"))
        self.assertEqual(res_json["session_id"], data["session_id"])
        self.assertEqual(res_json["conversation_id"], data["conversation_id"])
        self.assertEqual(res_json["message_id"], str(data["asst_msg_id"]))
        self.assertEqual(res_json["rating"], "helpful")
        self.assertEqual(res_json["comment"], "Very accurate and helpful remedy.")
        self.assertFalse(res_json["updated"])
        self.assertIn("created_at", res_json)

    def test_submit_not_helpful_feedback_success(self):
        """Verify an authenticated farmer can submit a 'not_helpful' (thumbs down) rating."""
        data = self._create_authenticated_chat()
        payload = {
            "conversation_id": data["conversation_id"],
            "message_id": data["asst_msg_id"],
            "rating": "not_helpful",
            "comment": "Did not specify exact dosage.",
        }

        resp = self.client.post("/api/feedback", json=payload, headers=data["headers"])
        self.assertEqual(resp.status_code, 200)

        res_json = resp.json()
        self.assertEqual(res_json["rating"], "not_helpful")
        self.assertEqual(res_json["comment"], "Did not specify exact dosage.")
        self.assertFalse(res_json["updated"])

    def test_submit_feedback_updates_existing_rating(self):
        """Verify updating a previously rated message modifies the existing record in-place without duplicating."""
        data = self._create_authenticated_chat()

        # Step 1: Submit initial "helpful" rating
        initial_payload = {
            "conversation_id": data["conversation_id"],
            "message_id": data["asst_msg_id"],
            "rating": "helpful",
            "comment": "Initial rating.",
        }
        res1 = self.client.post("/api/feedback", json=initial_payload, headers=data["headers"]).json()
        feedback_id_1 = res1["feedback_id"]
        self.assertFalse(res1["updated"])

        # Step 2: Change rating to "not_helpful" with a new comment
        updated_payload = {
            "conversation_id": data["conversation_id"],
            "message_id": data["asst_msg_id"],
            "rating": "not_helpful",
            "comment": "Changed my mind after checking dosage.",
        }
        res2 = self.client.post("/api/feedback", json=updated_payload, headers=data["headers"]).json()

        # Must reuse the same feedback_id, report updated=True, and have the new rating
        self.assertEqual(res2["feedback_id"], feedback_id_1)
        self.assertEqual(res2["rating"], "not_helpful")
        self.assertEqual(res2["comment"], "Changed my mind after checking dosage.")
        self.assertTrue(res2["updated"])

        # Step 3: Verify list_feedback returns only 1 record (no duplicate)
        list_resp = self.client.get("/api/feedback", headers=data["headers"]).json()
        self.assertEqual(list_resp["total"], 1)
        self.assertEqual(len(list_resp["feedback"]), 1)
        self.assertEqual(list_resp["feedback"][0]["rating"], "not_helpful")

    def test_unauthenticated_request_rejected(self):
        """Verify unauthenticated feedback requests return HTTP 401."""
        payload = {
            "conversation_id": "conv-test",
            "message_id": 1,
            "rating": "helpful",
        }
        resp = self.client.post("/api/feedback", json=payload)
        self.assertEqual(resp.status_code, 401)

    def test_invalid_rating_rejected(self):
        """Verify invalid rating strings are rejected by Pydantic validation with HTTP 422."""
        data = self._create_authenticated_chat()
        invalid_ratings = ["super_helpful", "bad", "10/10", "okay", "", "neutral"]

        for bad in invalid_ratings:
            payload = {
                "conversation_id": data["conversation_id"],
                "message_id": data["asst_msg_id"],
                "rating": bad,
            }
            resp = self.client.post("/api/feedback", json=payload, headers=data["headers"])
            self.assertEqual(resp.status_code, 422, f"Expected 422 for invalid rating '{bad}'")

    def test_cross_session_conversation_feedback_rejected(self):
        """Verify Farmer B cannot submit feedback for Farmer A's conversation (returns HTTP 404)."""
        chat_a = self._create_authenticated_chat()
        chat_b = self._create_authenticated_chat()

        # Farmer B tries to rate Farmer A's message
        malicious_payload = {
            "conversation_id": chat_a["conversation_id"],
            "message_id": chat_a["asst_msg_id"],
            "rating": "not_helpful",
        }
        resp = self.client.post("/api/feedback", json=malicious_payload, headers=chat_b["headers"])
        self.assertEqual(resp.status_code, 404)
        self.assertIn("not found", resp.json()["detail"].lower())

    def test_cross_session_message_feedback_rejected(self):
        """Verify Farmer B cannot supply a foreign message_id within Farmer B's own conversation (returns HTTP 404)."""
        chat_a = self._create_authenticated_chat()
        chat_b = self._create_authenticated_chat()

        # Farmer B targets Farmer B's conversation but Farmer A's message ID
        malicious_payload = {
            "conversation_id": chat_b["conversation_id"],
            "message_id": chat_a["asst_msg_id"],
            "rating": "helpful",
        }
        resp = self.client.post("/api/feedback", json=malicious_payload, headers=chat_b["headers"])
        self.assertEqual(resp.status_code, 404)

    def test_cannot_rate_user_message(self):
        """Verify that attempting to rate a user prompt instead of an assistant response returns HTTP 400."""
        data = self._create_authenticated_chat()
        payload = {
            "conversation_id": data["conversation_id"],
            "message_id": data["user_msg_id"],  # User message ID!
            "rating": "helpful",
        }

        resp = self.client.post("/api/feedback", json=payload, headers=data["headers"])
        self.assertEqual(resp.status_code, 400)
        self.assertIn("assistant", resp.json()["detail"].lower())

    def test_get_feedback_session_isolation(self):
        """Verify that GET /api/feedback returns strictly the authenticated farmer's feedback."""
        chat_a = self._create_authenticated_chat()
        chat_b = self._create_authenticated_chat()

        # Farmer A rates their assistant response
        self.client.post(
            "/api/feedback",
            json={
                "conversation_id": chat_a["conversation_id"],
                "message_id": chat_a["asst_msg_id"],
                "rating": "helpful",
            },
            headers=chat_a["headers"],
        )

        # Farmer B rates their assistant response
        self.client.post(
            "/api/feedback",
            json={
                "conversation_id": chat_b["conversation_id"],
                "message_id": chat_b["asst_msg_id"],
                "rating": "not_helpful",
            },
            headers=chat_b["headers"],
        )

        # Farmer A queries their feedback
        res_a = self.client.get("/api/feedback", headers=chat_a["headers"]).json()
        self.assertEqual(res_a["total"], 1)
        self.assertEqual(res_a["session_id"], chat_a["session_id"])
        self.assertEqual(res_a["feedback"][0]["conversation_id"], chat_a["conversation_id"])
        self.assertEqual(res_a["feedback"][0]["rating"], "helpful")

        # Farmer B queries their feedback
        res_b = self.client.get("/api/feedback", headers=chat_b["headers"]).json()
        self.assertEqual(res_b["total"], 1)
        self.assertEqual(res_b["session_id"], chat_b["session_id"])
        self.assertEqual(res_b["feedback"][0]["conversation_id"], chat_b["conversation_id"])
        self.assertEqual(res_b["feedback"][0]["rating"], "not_helpful")

    def test_get_conversation_feedback_sub_endpoint(self):
        """Verify GET /api/conversations/{conversation_id}/feedback endpoint returns feedback for that conversation."""
        data = self._create_authenticated_chat()

        # Submit feedback
        self.client.post(
            "/api/feedback",
            json={
                "conversation_id": data["conversation_id"],
                "message_id": data["asst_msg_id"],
                "rating": "helpful",
                "comment": "Sub-endpoint verification.",
            },
            headers=data["headers"],
        )

        # Query sub-endpoint
        url = f"/api/conversations/{data['conversation_id']}/feedback"
        resp = self.client.get(url, headers=data["headers"])
        self.assertEqual(resp.status_code, 200)

        json_data = resp.json()
        self.assertEqual(json_data["total"], 1)
        self.assertEqual(json_data["feedback"][0]["message_id"], str(data["asst_msg_id"]))
        self.assertEqual(json_data["feedback"][0]["comment"], "Sub-endpoint verification.")

    def test_malformed_identifier_rejected(self):
        """Verify invalid or malicious identifiers in conversation_id are rejected."""
        data = self._create_authenticated_chat()
        bad_payload = {
            "conversation_id": "conv-bad/injection;DROP TABLE",
            "message_id": data["asst_msg_id"],
            "rating": "helpful",
        }
        resp = self.client.post("/api/feedback", json=bad_payload, headers=data["headers"])
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
