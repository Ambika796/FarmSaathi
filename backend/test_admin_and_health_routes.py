"""Tests for FarmSaathi Admin Routes and Health Check Endpoint."""

import os
import unittest
from fastapi.testclient import TestClient

# Ensure test database isolation and environment flags are set first
os.environ.setdefault("ADMIN_API_KEY", "test-admin-secret-key-2026")
import test_environment
from main import app, conversation_store


class AdminAndHealthRoutesTests(unittest.TestCase):
    """Test suite for /health and /api/admin/* endpoints."""

    @classmethod
    def setUpClass(cls):
        os.environ["ADMIN_API_KEY"] = "test-admin-secret-key-2026"
        cls.client = TestClient(app)
        cls.store = conversation_store
        assert cls.store is not None, "ConversationStore must be initialized for tests."
        cls.admin_headers = {"X-Admin-Key": "test-admin-secret-key-2026"}

    def setUp(self):
        self.client = TestClient(app)

    def test_health_check_endpoint(self):
        """GET /health returns 200 OK with expected service payload."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertEqual(data["service"], "farmsaathi-backend")
        self.assertIn("mock_ai", data)

    def test_admin_satisfaction_requires_auth(self):
        """GET /api/admin/satisfaction returns 401 without admin credentials."""
        response = self.client.get("/api/admin/satisfaction")
        self.assertEqual(response.status_code, 401)

    def test_admin_satisfaction_with_invalid_key_fails(self):
        """GET /api/admin/satisfaction returns 401 when an invalid key is provided."""
        response = self.client.get(
            "/api/admin/satisfaction",
            headers={"X-Admin-Key": "invalid-wrong-key"},
        )
        self.assertEqual(response.status_code, 401)

    def test_admin_satisfaction_calculates_helpful_ratings_accurately(self):
        """Ensure normalized 'helpful' ratings calculate satisfaction percentage accurately."""
        # 1. Create a session and submit positive/helpful feedback
        sess_resp = self.client.post("/api/sessions")
        self.assertEqual(sess_resp.status_code, 201)
        sess = sess_resp.json()
        token = sess["session_token"]
        session_id = sess["session_id"]
        headers = {"Authorization": f"Bearer {token}"}

        conv_id = f"conv-sat-{session_id[-8:]}"
        self.store.save_turn(
            session_id=session_id,
            conversation_id=conv_id,
            question="How to water tomatoes?",
            answer="Water deeply every 3-5 days in well-drained soil.",
            language="English",
            intent="irrigation",
            state={"crop": "tomato"},
        )

        msgs = self.store.get_conversation_messages_paginated(
            session_id=session_id,
            conversation_id=conv_id,
        )
        asst_msg = next(m for m in msgs if m["role"] == "assistant")

        # Submit 'helpful' rating via the feedback endpoint
        fb_resp = self.client.post(
            "/api/feedback",
            headers=headers,
            json={
                "conversation_id": conv_id,
                "message_id": asst_msg["id"],
                "rating": "helpful",
                "comment": "Very practical advice!",
            },
        )
        self.assertEqual(fb_resp.status_code, 200)
        self.assertEqual(fb_resp.json()["rating"], "helpful")

        # Query admin satisfaction endpoint
        admin_resp = self.client.get(
            "/api/admin/satisfaction",
            headers=self.admin_headers,
        )
        self.assertEqual(admin_resp.status_code, 200)
        data = admin_resp.json()
        self.assertGreaterEqual(data["total_feedback"], 1)
        # Satisfaction rate must reflect the helpful feedback (not 0.0%)
        self.assertGreater(data["satisfaction_percent"], 0.0)

        # Check analytics endpoint consistency
        analytics_resp = self.client.get(
            "/api/admin/analytics",
            headers=self.admin_headers,
        )
        self.assertEqual(analytics_resp.status_code, 200)
        analytics_data = analytics_resp.json()
        self.assertGreaterEqual(analytics_data["satisfaction_rate_percent"], 0.0)

    def test_admin_unanswered_and_knowledge_endpoints(self):
        """GET /api/admin/unanswered and /api/admin/knowledge return 200 OK with admin key."""
        unanswered_resp = self.client.get(
            "/api/admin/unanswered",
            headers=self.admin_headers,
        )
        self.assertEqual(unanswered_resp.status_code, 200)
        self.assertIn("queries", unanswered_resp.json())

        knowledge_resp = self.client.get(
            "/api/admin/knowledge",
            headers=self.admin_headers,
        )
        self.assertEqual(knowledge_resp.status_code, 200)
        self.assertIn("entries", knowledge_resp.json())


if __name__ == "__main__":
    unittest.main()
