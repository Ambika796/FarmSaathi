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


class RetrievalConfigurationTests(unittest.TestCase):
    """Test suite for memory-efficient startup and retrieval toggling."""

    def setUp(self):
        from main import app
        self.client = TestClient(app)

    def test_retrieval_disabled_at_startup_keeps_embeddings_and_retriever_none(self):
        """When document retrieval is disabled, ChromaDB and document retriever are not loaded."""
        import main
        self.assertFalse(main.ENABLE_DOCUMENT_RETRIEVAL)
        self.assertIsNone(main.knowledge_embeddings)
        self.assertIsNone(main.document_retriever)
        self.assertIsNotNone(main.rag_retrieval_chain)

    def test_low_memory_startup_invariants(self):
        """Ensure low-memory mode invariants: document retrieval disabled and mock AI enabled."""
        import main
        self.assertFalse(main.ENABLE_DOCUMENT_RETRIEVAL)
        self.assertTrue(main.USE_MOCK_AI)
        self.assertIsNone(main.document_retriever)
        self.assertTrue(getattr(main.model, "is_mock", False))

    def test_chat_handles_none_rag_retrieval_chain_gracefully(self):
        """When rag_retrieval_chain is None, chat flow completes without raising errors."""
        import main
        from test_security import authenticated_websocket

        original_chain = main.rag_retrieval_chain
        try:
            main.rag_retrieval_chain = None
            with authenticated_websocket(self.client) as websocket:
                websocket.send_json({
                    "question": "How often should I water wheat?",
                    "language": "English",
                    "conversation_id": "conv-test-no-chain",
                    "session_id": "test-session-no-chain",
                })
                response = websocket.receive_json()
                self.assertIn("message", response)
                self.assertIn("watering", response["message"].lower())
        finally:
            main.rag_retrieval_chain = original_chain

    def test_retrieve_knowledge_handles_none_knowledge_embeddings(self):
        """retrieve_knowledge returns safely without exception when embeddings are None."""
        import main
        from knowledge_base import retrieve_knowledge

        # With mock model, returns mock evidence safely
        results = retrieve_knowledge(
            "How to irrigate cotton?",
            "English",
            main.model,
            None,
            top_k=2,
            intent="irrigation",
        )
        self.assertIsInstance(results, list)

        # With a non-mock dummy model and None embeddings, returns empty list without error
        class NonMockModel:
            is_mock = False
            def encode(self, *args, **kwargs):
                return [0.0] * 384

        empty_results = retrieve_knowledge(
            "How to irrigate cotton?",
            "English",
            NonMockModel(),
            None,
            top_k=2,
            intent="irrigation",
        )
        self.assertEqual(empty_results, [])

    def test_build_retrieval_chain_handles_none_embeddings(self):
        """build_retrieval_chain creates a chain that executes safely with None embeddings."""
        import main
        from knowledge_base import build_retrieval_chain

        chain = build_retrieval_chain(main.model, None, top_k=1)
        result = chain.invoke({
            "question": "Where can I check PM-KISAN information?",
            "language": "English",
            "intent": "government_schemes",
        })
        self.assertIn("evidence", result)

    def test_retrieval_toggle_lifecycle(self):
        """setup_knowledge_retrieval can enable and disable retrieval on demand."""
        import main

        try:
            # Enable retrieval on demand
            retriever, embeddings, chain = main.setup_knowledge_retrieval(enable=True)
            self.assertTrue(main.ENABLE_DOCUMENT_RETRIEVAL)
            self.assertIsNotNone(main.knowledge_embeddings)
            self.assertIsNotNone(main.rag_retrieval_chain)
            self.assertIsNotNone(embeddings)
            self.assertIsNotNone(chain)

            # Test that chain functions when enabled
            res = main.rag_retrieval_chain.invoke({
                "question": "Where can I check PM-KISAN information?",
                "language": "English",
                "intent": "government_schemes",
            })
            self.assertIn("evidence", res)

        finally:
            # Reset back to disabled for other tests and low-memory mode
            retriever, embeddings, chain = main.setup_knowledge_retrieval(enable=False)
            self.assertFalse(main.ENABLE_DOCUMENT_RETRIEVAL)
            self.assertIsNone(main.knowledge_embeddings)
            self.assertIsNone(main.document_retriever)
            self.assertIsNotNone(main.rag_retrieval_chain)
            self.assertIsNone(embeddings)
            self.assertIsNotNone(chain)


if __name__ == "__main__":
    unittest.main()
