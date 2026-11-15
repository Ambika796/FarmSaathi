"""Tests for Weeks 5-6 safe SQLite schema extensions: feedback, unanswered queries, and analytics."""

import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

from conversation_store import ConversationStore, INITIAL_STATE, _sanitize_metadata


class SchemaExtensionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="farmsaathi-ext-test-")
        self.database_path = os.path.join(self.directory.name, "test_farmsaathi.db")
        self.store = ConversationStore(self.database_path)

    def tearDown(self):
        self.directory.cleanup()

    def test_idempotent_initialization(self):
        """Verify calling initialize() multiple times does not raise errors or duplicate tables."""
        for _ in range(5):
            self.store.initialize()

        with self.store._connection() as conn:
            tables = [
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
                ).fetchall()
            ]
        self.assertIn("conversations", tables)
        self.assertIn("conversation_state", tables)
        self.assertIn("messages", tables)
        self.assertIn("feedback", tables)
        self.assertIn("unanswered_queries", tables)
        self.assertIn("analytics_events", tables)

    def test_existing_conversations_and_messages_remain_accessible(self):
        """Verify existing conversation records are preserved and readable alongside new tables."""
        self.store.save_turn(
            session_id="session-alpha",
            conversation_id="conv-1",
            question="What fertilizer should I use for cotton?",
            answer="Apply balanced NPK according to soil test recommendations.",
            language="English",
            intent="fertilizer",
            state=dict(INITIAL_STATE, crop="cotton"),
        )
        # Re-initialize to simulate application restart with extended schema
        self.store.initialize()

        state = self.store.load_state("session-alpha", "conv-1")
        self.assertEqual(state["crop"], "cotton")
        messages = self.store.get_messages("session-alpha", "conv-1")
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "user")
        self.assertEqual(messages[1]["role"], "assistant")

    def test_feedback_insert_and_retrieve(self):
        """Test recording and retrieving feedback entries."""
        fb1 = self.store.record_feedback(
            conversation_id="conv-1",
            rating="positive",
            message_id="msg-101",
            comment="Very helpful advisory on cotton pest control.",
            session_id="session-alpha",
        )
        self.assertTrue(fb1["feedback_id"].startswith("fb-"))
        self.assertEqual(fb1["rating"], "positive")
        self.assertEqual(fb1["comment"], "Very helpful advisory on cotton pest control.")

        # Test thumbs_down normalization
        fb2 = self.store.record_feedback(
            conversation_id="conv-1",
            rating="thumbs_down",
            message_id="msg-102",
            comment="Did not recognize my regional language terms.",
            session_id="session-alpha",
        )
        self.assertEqual(fb2["rating"], "negative")

        # Retrieve by conversation
        feedback_list = self.store.get_feedback(conversation_id="conv-1")
        self.assertEqual(len(feedback_list), 2)
        self.assertEqual(feedback_list[0]["feedback_id"], fb2["feedback_id"])

        # Retrieve by ID
        fetched = self.store.get_feedback_by_id(fb1["feedback_id"])
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched["message_id"], "msg-101")
        self.assertEqual(fetched["rating"], "positive")

        # Invalid rating rejection
        with self.assertRaises(ValueError):
            self.store.record_feedback(
                conversation_id="conv-1",
                rating="invalid_rating",
            )

    def test_unanswered_query_lifecycle(self):
        """Test recording, querying, and resolving unanswered queries."""
        uq = self.store.record_unanswered_query(
            conversation_id="conv-2",
            session_id="session-beta",
            question="What is the cure for black spot on pomegranate in Solapur?",
            detected_intent="crop_health",
            language="English",
            confidence_score=0.42,
            status="pending",
        )
        self.assertTrue(uq["query_id"].startswith("uq-"))
        self.assertEqual(uq["status"], "pending")
        self.assertEqual(uq["confidence_score"], 0.42)
        self.assertIsNone(uq["resolved_at"])

        # Fetch pending queries
        pending = self.store.get_unanswered_queries(status="pending")
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["query_id"], uq["query_id"])

        # Resolve query
        resolved = self.store.resolve_unanswered_query(
            query_id=uq["query_id"],
            resolution_notes="Recommend copper oxychloride spray at 2.5g/L; verified by extension officer.",
            status="resolved",
        )
        self.assertTrue(resolved)

        # Verify updated record
        updated = self.store.get_unanswered_query_by_id(uq["query_id"])
        self.assertIsNotNone(updated)
        self.assertEqual(updated["status"], "resolved")
        self.assertIn("copper oxychloride", updated["resolution_notes"])
        self.assertIsNotNone(updated["resolved_at"])

        # Verify no longer in pending list
        pending_after = self.store.get_unanswered_queries(status="pending")
        self.assertEqual(len(pending_after), 0)

        # Invalid status rejection
        with self.assertRaises(ValueError):
            self.store.record_unanswered_query(
                conversation_id="conv-2",
                question="Some question",
                status="unknown_status",
            )

    def test_analytics_event_and_metadata_sanitization(self):
        """Test recording analytics events and ensuring sensitive keys are redacted."""
        sensitive_meta = {
            "intent": "crop_health",
            "latency_ms": 145,
            "api_key": "secret-sarvam-token-xyz",
            "user_password": "PlainPassword123",
            "auth_header": "Bearer confidential_token",
            "nested": {
                "token": "nested_secret_123",
                "crop": "cotton",
            },
            "safe_list": ["safe_item_1", "safe_item_2"],
        }
        evt = self.store.record_analytics_event(
            event_type="intent_classified",
            conversation_id="conv-3",
            session_id="session-gamma",
            metadata=sensitive_meta,
        )
        self.assertTrue(evt["event_id"].startswith("evt-"))
        self.assertEqual(evt["event_type"], "intent_classified")

        # Check metadata sanitization in returned object
        meta = evt["metadata"]
        self.assertEqual(meta["api_key"], "[REDACTED]")
        self.assertEqual(meta["user_password"], "[REDACTED]")
        self.assertEqual(meta["auth_header"], "[REDACTED]")
        self.assertEqual(meta["nested"]["token"], "[REDACTED]")
        self.assertEqual(meta["nested"]["crop"], "cotton")
        self.assertEqual(meta["intent"], "crop_health")
        self.assertEqual(meta["latency_ms"], 145)

        # Retrieve from database and verify stored JSON was also sanitized
        events = self.store.get_analytics_events(event_type="intent_classified")
        self.assertEqual(len(events), 1)
        stored_meta = events[0]["metadata"]
        self.assertEqual(stored_meta["api_key"], "[REDACTED]")
        self.assertEqual(stored_meta["user_password"], "[REDACTED]")
        self.assertEqual(stored_meta["nested"]["token"], "[REDACTED]")
        self.assertEqual(stored_meta["nested"]["crop"], "cotton")

    def test_live_database_remains_intact_and_accessible(self):
        """Verify the real backend/farmsaathi.db file has existing conversations preserved."""
        live_db_path = Path(__file__).resolve().parent / "farmsaathi.db"
        if live_db_path.exists():
            store = ConversationStore(live_db_path)
            with store._connection() as conn:
                conv_count = conn.execute("SELECT count(*) FROM conversations").fetchone()[0]
                msg_count = conn.execute("SELECT count(*) FROM messages").fetchone()[0]
            self.assertGreater(conv_count, 0)
            self.assertGreater(msg_count, 0)

    def test_feedback_pagination_stable_with_identical_timestamps(self):
        """Verify get_feedback pagination is deterministic and non-overlapping when timestamps match."""
        fixed_time = "2026-11-10T12:00:00.000000+00:00"
        with self.store._connection() as conn:
            for i in range(5):
                conn.execute(
                    """
                    INSERT INTO feedback (
                        feedback_id, conversation_id, message_id, session_id,
                        rating, comment, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (f"fb-{i:03d}", "conv-p", f"msg-{i}", "sess-p", "positive", f"comment {i}", fixed_time),
                )

        p1 = self.store.get_feedback(session_id="sess-p", limit=2, offset=0)
        p2 = self.store.get_feedback(session_id="sess-p", limit=2, offset=2)
        p3 = self.store.get_feedback(session_id="sess-p", limit=2, offset=4)

        self.assertEqual(len(p1), 2)
        self.assertEqual(len(p2), 2)
        self.assertEqual(len(p3), 1)

        ids_p1 = [r["feedback_id"] for r in p1]
        ids_p2 = [r["feedback_id"] for r in p2]
        ids_p3 = [r["feedback_id"] for r in p3]

        self.assertEqual(ids_p1, ["fb-004", "fb-003"])
        self.assertEqual(ids_p2, ["fb-002", "fb-001"])
        self.assertEqual(ids_p3, ["fb-000"])

        all_ids = ids_p1 + ids_p2 + ids_p3
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertEqual(set(all_ids), {f"fb-{i:03d}" for i in range(5)})

    def test_unanswered_queries_pagination_stable_with_identical_timestamps(self):
        """Verify get_unanswered_queries pagination is deterministic and non-overlapping when timestamps match."""
        fixed_time = "2026-11-10T12:00:00.000000+00:00"
        with self.store._connection() as conn:
            for i in range(5):
                conn.execute(
                    """
                    INSERT INTO unanswered_queries (
                        query_id, conversation_id, session_id, question,
                        detected_intent, language, confidence_score, status,
                        resolution_notes, created_at, resolved_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (f"uq-{i:03d}", "conv-p", "sess-p", f"Question {i}", "crop_health", "en", 0.5, "pending", None, fixed_time, None, fixed_time),
                )

        p1 = self.store.get_unanswered_queries(limit=2, offset=0)
        p2 = self.store.get_unanswered_queries(limit=2, offset=2)
        p3 = self.store.get_unanswered_queries(limit=2, offset=4)

        self.assertEqual(len(p1), 2)
        self.assertEqual(len(p2), 2)
        self.assertEqual(len(p3), 1)

        ids_p1 = [r["query_id"] for r in p1]
        ids_p2 = [r["query_id"] for r in p2]
        ids_p3 = [r["query_id"] for r in p3]

        self.assertEqual(ids_p1, ["uq-004", "uq-003"])
        self.assertEqual(ids_p2, ["uq-002", "uq-001"])
        self.assertEqual(ids_p3, ["uq-000"])

        all_ids = ids_p1 + ids_p2 + ids_p3
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_analytics_events_pagination_stable_with_identical_timestamps(self):
        """Verify get_analytics_events pagination is deterministic and non-overlapping when timestamps match."""
        fixed_time = "2026-11-10T12:00:00.000000+00:00"
        with self.store._connection() as conn:
            for i in range(5):
                conn.execute(
                    """
                    INSERT INTO analytics_events (
                        event_id, event_type, conversation_id, session_id,
                        metadata, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (f"ev-{i:03d}", "test_event", "conv-p", "sess-p", "{}", fixed_time),
                )

        p1 = self.store.get_analytics_events(limit=2, offset=0)
        p2 = self.store.get_analytics_events(limit=2, offset=2)
        p3 = self.store.get_analytics_events(limit=2, offset=4)

        self.assertEqual(len(p1), 2)
        self.assertEqual(len(p2), 2)
        self.assertEqual(len(p3), 1)

        ids_p1 = [r["event_id"] for r in p1]
        ids_p2 = [r["event_id"] for r in p2]
        ids_p3 = [r["event_id"] for r in p3]

        self.assertEqual(ids_p1, ["ev-004", "ev-003"])
        self.assertEqual(ids_p2, ["ev-002", "ev-001"])
        self.assertEqual(ids_p3, ["ev-000"])

        all_ids = ids_p1 + ids_p2 + ids_p3
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_list_conversations_pagination_stable_with_identical_timestamps(self):
        """Verify list_conversations pagination is deterministic and non-overlapping when updated_at timestamps match."""
        fixed_time = "2026-11-10T12:00:00.000000+00:00"
        with self.store._connection() as conn:
            for i in range(5):
                conn.execute(
                    """
                    INSERT INTO conversations (
                        session_id, conversation_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?)
                    """,
                    ("sess-conv", f"conv-{i:03d}", fixed_time, fixed_time),
                )

        p1 = self.store.list_conversations(session_id="sess-conv", limit=2, offset=0)
        p2 = self.store.list_conversations(session_id="sess-conv", limit=2, offset=2)
        p3 = self.store.list_conversations(session_id="sess-conv", limit=2, offset=4)

        self.assertEqual(len(p1), 2)
        self.assertEqual(len(p2), 2)
        self.assertEqual(len(p3), 1)

        ids_p1 = [r["conversation_id"] for r in p1]
        ids_p2 = [r["conversation_id"] for r in p2]
        ids_p3 = [r["conversation_id"] for r in p3]

        self.assertEqual(ids_p1, ["conv-004", "conv-003"])
        self.assertEqual(ids_p2, ["conv-002", "conv-001"])
        self.assertEqual(ids_p3, ["conv-000"])

        all_ids = ids_p1 + ids_p2 + ids_p3
        self.assertEqual(len(all_ids), len(set(all_ids)))


if __name__ == "__main__":
    unittest.main()
