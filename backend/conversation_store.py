"""Persistent, session-scoped SQLite storage for FarmSaathi conversations."""

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import secrets
import sqlite3
from typing import Any, Generator
import uuid


logger = logging.getLogger(__name__)
STATE_FIELDS = (
    "crop",
    "soil_type",
    "crop_age",
    "pest",
    "disease_symptom",
    "irrigation_need",
    "fertilizer",
    "preferred_language",
    "last_intent",
    "awaiting",
)
INITIAL_STATE: dict[str, Any] = {
    "crop": None,
    "soil_type": None,
    "crop_age": None,
    "pest": None,
    "disease_symptom": None,
    "irrigation_need": None,
    "fertilizer": None,
    "preferred_language": "English",
    "last_intent": None,
    "awaiting": None,
}
MAX_IDENTIFIER_LENGTH = 200

SENSITIVE_KEY_PATTERNS = (
    "key",
    "apikey",
    "api_key",
    "secret",
    "token",
    "password",
    "passwd",
    "pwd",
    "auth",
    "authorization",
    "bearer",
    "credential",
    "private",
    "ssn",
    "aadhaar",
    "credit_card",
    "cvv",
)


DISALLOWED_IDENTIFIER_CHARS = set("/\\<>;'\"%`")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _validate_identifier(value: str, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string.")
    cleaned = value.strip()
    if not cleaned or len(cleaned) > MAX_IDENTIFIER_LENGTH:
        raise ValueError(
            f"{name} must contain between 1 and {MAX_IDENTIFIER_LENGTH} characters."
        )
    if any(ord(character) < 32 or ord(character) == 127 for character in cleaned):
        raise ValueError(f"{name} must not contain control characters.")
    if any(c in DISALLOWED_IDENTIFIER_CHARS for c in cleaned):
        raise ValueError(f"{name} contains disallowed characters.")
    if ".." in cleaned:
        raise ValueError(f"{name} must not contain path traversal sequences.")
    return cleaned


def _retention_days(value: int | None) -> int:
    if value is not None:
        if value < 0:
            raise ValueError("Retention days cannot be negative.")
        return value
    raw = os.getenv("FARMSAATHI_RETENTION_DAYS", "365")
    try:
        days = int(raw)
    except ValueError as error:
        raise ValueError("FARMSAATHI_RETENTION_DAYS must be a non-negative integer.") from error
    if days < 0:
        raise ValueError("FARMSAATHI_RETENTION_DAYS must be non-negative.")
    return days


def _sanitize_metadata(data: Any) -> Any:
    """Recursively sanitize metadata to remove keys/passwords/PII before storage."""
    if data is None:
        return {}
    if not isinstance(data, dict):
        return {"value": str(data)}

    clean: dict[str, Any] = {}
    for k, v in data.items():
        k_str = str(k).strip()
        k_lower = k_str.lower().replace("-", "_")
        if any(pattern in k_lower for pattern in SENSITIVE_KEY_PATTERNS):
            clean[k_str] = "[REDACTED]"
            continue

        if isinstance(v, dict):
            clean[k_str] = _sanitize_metadata(v)
        elif isinstance(v, (list, tuple)):
            clean[k_str] = [
                _sanitize_metadata(item)
                if isinstance(item, dict)
                else (
                    "[REDACTED]"
                    if isinstance(item, str)
                    and any(
                        item.strip().lower().startswith(prefix)
                        for prefix in ("bearer ", "sk-", "ghp_", "aiza")
                    )
                    else item
                )
                for item in v
            ]
        elif isinstance(v, str):
            v_stripped = v.strip()
            if any(
                v_stripped.lower().startswith(prefix)
                for prefix in ("bearer ", "sk-", "ghp_", "aiza")
            ):
                clean[k_str] = "[REDACTED]"
            else:
                clean[k_str] = v
        else:
            clean[k_str] = v
    return clean


class ConversationStore:
    """SQLite store using short-lived connections and explicit transactions."""

    def __init__(
        self,
        database_path: str | Path | None = None,
        retention_days: int | None = None,
    ) -> None:
        backend_dir = Path(__file__).resolve().parent
        configured_path = database_path or os.getenv("FARMSAATHI_CONVERSATION_DB_PATH")
        if configured_path:
            raw_path = Path(configured_path).expanduser()
            self.database_path = (raw_path if raw_path.is_absolute() else backend_dir / raw_path).resolve()
        else:
            self.database_path = (backend_dir / "farmsaathi.db").resolve()
        self.retention_days = _retention_days(retention_days)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(
            str(self.database_path),
            timeout=5.0,
            isolation_level="DEFERRED",
        )
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 5000")
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        """Create the schema safely when the database is first opened."""
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                BEGIN IMMEDIATE;

                CREATE TABLE IF NOT EXISTS conversations (
                    session_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, conversation_id)
                );

                CREATE TABLE IF NOT EXISTS conversation_state (
                    session_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    crop TEXT,
                    soil_type TEXT,
                    crop_age TEXT,
                    pest TEXT,
                    disease_symptom TEXT,
                    irrigation_need TEXT,
                    fertilizer TEXT,
                    preferred_language TEXT NOT NULL DEFAULT 'English',
                    last_intent TEXT,
                    awaiting TEXT,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (session_id, conversation_id),
                    FOREIGN KEY (session_id, conversation_id)
                        REFERENCES conversations(session_id, conversation_id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    language TEXT NOT NULL,
                    intent TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (session_id, conversation_id)
                        REFERENCES conversations(session_id, conversation_id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS messages_conversation_created_idx
                    ON messages(session_id, conversation_id, created_at);

                -- Weeks 5-6 Safe Schema Extension: Feedback
                CREATE TABLE IF NOT EXISTS feedback (
                    feedback_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    message_id TEXT,
                    session_id TEXT,
                    rating TEXT NOT NULL CHECK (rating IN ('positive', 'negative')),
                    comment TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS feedback_conversation_idx
                    ON feedback(conversation_id);

                CREATE INDEX IF NOT EXISTS feedback_created_idx
                    ON feedback(created_at);

                CREATE INDEX IF NOT EXISTS feedback_session_conv_msg_idx
                    ON feedback(session_id, conversation_id, message_id);

                -- Weeks 5-6 Safe Schema Extension: Unanswered Queries
                CREATE TABLE IF NOT EXISTS unanswered_queries (
                    query_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    session_id TEXT,
                    question TEXT NOT NULL,
                    detected_intent TEXT,
                    language TEXT,
                    confidence_score REAL,
                    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'in_review', 'resolved', 'ignored')),
                    resolution_notes TEXT,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS unanswered_status_created_idx
                    ON unanswered_queries(status, created_at);

                CREATE INDEX IF NOT EXISTS unanswered_conversation_idx
                    ON unanswered_queries(conversation_id);

                -- Weeks 5-6 Safe Schema Extension: Analytics Events
                CREATE TABLE IF NOT EXISTS analytics_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    conversation_id TEXT,
                    session_id TEXT,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS analytics_type_created_idx
                    ON analytics_events(event_type, created_at);

                CREATE INDEX IF NOT EXISTS analytics_conversation_idx
                    ON analytics_events(conversation_id);

                -- Weeks 5-6 Safe Schema Extension: Sessions (Authentication & Ownership)
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    session_token TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS sessions_token_idx
                    ON sessions(session_token);

                COMMIT;
                """
            )
        self.prune_expired()

    def load_state(self, session_id: str, conversation_id: str) -> dict[str, Any]:
        session_id = _validate_identifier(session_id, "session_id")
        conversation_id = _validate_identifier(conversation_id, "conversation_id")
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT crop, soil_type, crop_age, pest, disease_symptom,
                irrigation_need, fertilizer, preferred_language,
                last_intent, awaiting
                FROM conversation_state
                WHERE session_id = ? AND conversation_id = ?
                """,
                (session_id, conversation_id),
            ).fetchone()
        if row is None:
            return dict(INITIAL_STATE)
        return {field: row[field] for field in STATE_FIELDS}

    def save_turn(
        self,
        session_id: str,
        conversation_id: str,
        question: str,
        answer: str,
        language: str,
        intent: str | None,
        state: dict[str, Any],
    ) -> None:
        session_id = _validate_identifier(session_id, "session_id")
        conversation_id = _validate_identifier(conversation_id, "conversation_id")
        if not isinstance(question, str) or not isinstance(answer, str):
            raise ValueError("Conversation messages must be strings.")
        if not isinstance(language, str) or not language.strip():
            raise ValueError("Conversation language must be a non-empty string.")
        now = _utc_now()
        values = {field: state.get(field) for field in STATE_FIELDS}
        values["preferred_language"] = (
            values["preferred_language"] or language.strip()
        )

        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO conversations (session_id, conversation_id, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id, conversation_id)
                DO UPDATE SET updated_at = excluded.updated_at
                """,
                (session_id, conversation_id, now, now),
            )
            cursor = connection.cursor()
            cursor.execute(
                """
                INSERT INTO messages (
                    session_id, conversation_id, role, content, language, intent, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, conversation_id, "user", question, language, intent, now),
            )
            user_msg_id = cursor.lastrowid
            cursor.execute(
                """
                INSERT INTO messages (
                    session_id, conversation_id, role, content, language, intent, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (session_id, conversation_id, "assistant", answer, language, intent, now),
            )
            assistant_msg_id = cursor.lastrowid
            connection.execute(
                """
                INSERT INTO conversation_state (
                    session_id, conversation_id, crop, soil_type, crop_age, pest,
                    disease_symptom, irrigation_need, fertilizer, preferred_language,
                    last_intent, awaiting, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, conversation_id)
                DO UPDATE SET
                    crop = excluded.crop,
                    soil_type = excluded.soil_type,
                    crop_age = excluded.crop_age,
                    pest = excluded.pest,
                    disease_symptom = excluded.disease_symptom,
                    irrigation_need = excluded.irrigation_need,
                    fertilizer = excluded.fertilizer,
                    preferred_language = excluded.preferred_language,
                    last_intent = excluded.last_intent,
                    awaiting = excluded.awaiting,
                    updated_at = excluded.updated_at
                """,
                (
                    session_id,
                    conversation_id,
                    values["crop"],
                    values["soil_type"],
                    values["crop_age"],
                    values["pest"],
                    values["disease_symptom"],
                    values["irrigation_need"],
                    values["fertilizer"],
                    values["preferred_language"],
                    values["last_intent"],
                    values["awaiting"],
                    now,
                ),
            )
            return {
                "user_message_id": user_msg_id,
                "assistant_message_id": assistant_msg_id,
            }

    def get_messages(
        self,
        session_id: str,
        conversation_id: str,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        session_id = _validate_identifier(session_id, "session_id")
        conversation_id = _validate_identifier(conversation_id, "conversation_id")
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("Message limit must be between 1 and 1000.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT role, content, language, intent, created_at
                FROM messages
                WHERE session_id = ? AND conversation_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, conversation_id, limit),
            ).fetchall()
        return [dict(row) for row in reversed(rows)]

    def prune_expired(self, now: datetime | None = None) -> int:
        """Delete expired conversations; a retention of zero disables deletion."""
        if self.retention_days == 0:
            return 0
        cutoff = (now or datetime.now(timezone.utc)) - timedelta(
            days=self.retention_days
        )
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM conversations WHERE updated_at < ?",
                (cutoff.isoformat(timespec="microseconds"),),
            )
            deleted = cursor.rowcount
        if deleted:
            logger.info("Pruned %s expired FarmSaathi conversations.", deleted)
        return deleted

    # ==========================================
    # Feedback Operations (Weeks 5-6 Extension)
    # ==========================================

    def record_feedback(
        self,
        conversation_id: str,
        rating: str,
        message_id: str | int | None = None,
        comment: str | None = None,
        session_id: str | None = None,
        feedback_id: str | None = None,
    ) -> dict[str, Any]:
        """Record farmer feedback (helpful/not_helpful, positive/negative) with optional comment.

        Deduplicates ratings per (session_id, conversation_id, message_id), updating existing ratings in place.
        """
        conversation_id = _validate_identifier(conversation_id, "conversation_id")
        if session_id:
            session_id = _validate_identifier(session_id, "session_id")

        normalized_rating = str(rating or "").strip().lower()
        if normalized_rating in ("positive", "thumbs_up", "up", "helpful", "1", "true"):
            normalized_rating = "positive"
        elif normalized_rating in ("negative", "thumbs_down", "down", "not_helpful", "unhelpful", "0", "false"):
            normalized_rating = "negative"
        else:
            raise ValueError("Rating must be either 'helpful'/'positive' or 'not_helpful'/'negative'.")

        msg_id_str = str(message_id).strip() if message_id is not None else None
        clean_comment = str(comment).strip() if comment is not None else None
        now = _utc_now()
        was_updated = False

        with self._connection() as connection:
            # 1. Check for existing rating for this farmer and message to prevent duplicates
            existing_fb = None
            if session_id and msg_id_str:
                existing_fb = connection.execute(
                    """
                    SELECT feedback_id FROM feedback
                    WHERE session_id = ? AND conversation_id = ? AND message_id = ?
                    LIMIT 1
                    """,
                    (session_id, conversation_id, msg_id_str),
                ).fetchone()

            if existing_fb is not None:
                f_id = existing_fb["feedback_id"]
                connection.execute(
                    """
                    UPDATE feedback
                    SET rating = ?, comment = ?, created_at = ?
                    WHERE feedback_id = ?
                    """,
                    (normalized_rating, clean_comment, now, f_id),
                )
                was_updated = True
            else:
                f_id = (
                    _validate_identifier(feedback_id, "feedback_id")
                    if feedback_id
                    else f"fb-{uuid.uuid4().hex[:16]}"
                )
                connection.execute(
                    """
                    INSERT INTO feedback (
                        feedback_id, conversation_id, message_id, session_id,
                        rating, comment, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(feedback_id) DO UPDATE SET
                        rating = excluded.rating,
                        comment = excluded.comment
                    """,
                    (f_id, conversation_id, msg_id_str, session_id, normalized_rating, clean_comment, now),
                )

        return {
            "feedback_id": f_id,
            "conversation_id": conversation_id,
            "message_id": msg_id_str,
            "session_id": session_id,
            "rating": normalized_rating,
            "comment": clean_comment,
            "created_at": now,
            "updated": was_updated,
        }

    def get_message(
        self,
        session_id: str,
        conversation_id: str,
        message_id: int | str,
    ) -> dict[str, Any] | None:
        """Fetch a message verifying that it belongs to the given session and conversation."""
        session_id = _validate_identifier(session_id, "session_id")
        conversation_id = _validate_identifier(conversation_id, "conversation_id")
        try:
            msg_id_int = int(message_id)
        except (ValueError, TypeError):
            return None

        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT id, session_id, conversation_id, role, content, language, intent, created_at
                FROM messages
                WHERE id = ? AND session_id = ? AND conversation_id = ?
                """,
                (msg_id_int, session_id, conversation_id),
            ).fetchone()
            return dict(row) if row else None

    def get_feedback(
        self,
        conversation_id: str | None = None,
        session_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Retrieve feedback entries, optionally filtered by session and conversation."""
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("Limit must be between 1 and 1000.")
        if not isinstance(offset, int) or offset < 0:
            raise ValueError("Offset must be non-negative.")

        query = (
            "SELECT feedback_id, conversation_id, message_id, session_id, rating, comment, created_at "
            "FROM feedback"
        )
        clauses: list[str] = []
        params: list[Any] = []

        if session_id:
            cleaned_sess_id = _validate_identifier(session_id, "session_id")
            clauses.append("session_id = ?")
            params.append(cleaned_sess_id)

        if conversation_id:
            cleaned_conv_id = _validate_identifier(conversation_id, "conversation_id")
            clauses.append("conversation_id = ?")
            params.append(cleaned_conv_id)

        if clauses:
            query += " WHERE " + " AND ".join(clauses)

        query += " ORDER BY created_at DESC, feedback_id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with self._connection() as connection:
            rows = connection.execute(query, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def count_feedback(
        self,
        conversation_id: str | None = None,
        session_id: str | None = None,
    ) -> int:
        """Count feedback entries, optionally filtered by session and conversation."""
        query = "SELECT COUNT(*) FROM feedback"
        clauses: list[str] = []
        params: list[Any] = []

        if session_id:
            cleaned_sess = _validate_identifier(session_id, "session_id")
            clauses.append("session_id = ?")
            params.append(cleaned_sess)

        if conversation_id:
            cleaned_conv = _validate_identifier(conversation_id, "conversation_id")
            clauses.append("conversation_id = ?")
            params.append(cleaned_conv)

        if clauses:
            query += " WHERE " + " AND ".join(clauses)

        with self._connection() as connection:
            row = connection.execute(query, tuple(params)).fetchone()
            return row[0] if row else 0

    def get_feedback_by_id(self, feedback_id: str) -> dict[str, Any] | None:
        """Fetch a specific feedback item by ID."""
        cleaned_id = _validate_identifier(feedback_id, "feedback_id")
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT feedback_id, conversation_id, message_id, session_id, rating, comment, created_at
                FROM feedback WHERE feedback_id = ?
                """,
                (cleaned_id,),
            ).fetchone()
        return dict(row) if row else None

    # ====================================================
    # Unanswered Queries Operations (Weeks 5-6 Extension)
    # ====================================================

    def record_unanswered_query(
        self,
        conversation_id: str,
        question: str,
        confidence_score: float | None = None,
        status: str = "pending",
        resolution_notes: str | None = None,
        session_id: str | None = None,
        detected_intent: str | None = None,
        language: str | None = None,
        query_id: str | None = None,
    ) -> dict[str, Any]:
        """Record an unanswered or low-confidence query for specialist review."""
        conversation_id = _validate_identifier(conversation_id, "conversation_id")
        if session_id:
            session_id = _validate_identifier(session_id, "session_id")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")

        cleaned_status = str(status or "pending").strip().lower()
        if cleaned_status not in ("pending", "in_review", "resolved", "ignored"):
            raise ValueError(
                "Status must be one of: 'pending', 'in_review', 'resolved', 'ignored'."
            )

        q_id = (
            _validate_identifier(query_id, "query_id")
            if query_id
            else f"uq-{uuid.uuid4().hex[:16]}"
        )
        now = _utc_now()
        resolved_at = now if cleaned_status == "resolved" else None
        score_val = float(confidence_score) if confidence_score is not None else None

        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO unanswered_queries (
                    query_id, conversation_id, session_id, question,
                    detected_intent, language, confidence_score, status,
                    resolution_notes, created_at, resolved_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(query_id) DO UPDATE SET
                    confidence_score = excluded.confidence_score,
                    status = excluded.status,
                    resolution_notes = excluded.resolution_notes,
                    resolved_at = excluded.resolved_at,
                    updated_at = excluded.updated_at
                """,
                (
                    q_id,
                    conversation_id,
                    session_id,
                    question.strip(),
                    detected_intent,
                    language,
                    score_val,
                    cleaned_status,
                    resolution_notes,
                    now,
                    resolved_at,
                    now,
                ),
            )
        return {
            "query_id": q_id,
            "conversation_id": conversation_id,
            "session_id": session_id,
            "question": question.strip(),
            "detected_intent": detected_intent,
            "language": language,
            "confidence_score": score_val,
            "status": cleaned_status,
            "resolution_notes": resolution_notes,
            "created_at": now,
            "resolved_at": resolved_at,
            "updated_at": now,
        }

    def get_unanswered_queries(
        self,
        status: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Retrieve unanswered queries ordered by creation time, optionally filtered by status."""
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("Limit must be between 1 and 1000.")
        if not isinstance(offset, int) or offset < 0:
            raise ValueError("Offset must be non-negative.")

        query = (
            "SELECT query_id, conversation_id, session_id, question, "
            "detected_intent, language, confidence_score, status, "
            "resolution_notes, created_at, resolved_at, updated_at "
            "FROM unanswered_queries"
        )
        params: list[Any] = []
        if status:
            cleaned_status = str(status).strip().lower()
            query += " WHERE status = ?"
            params.append(cleaned_status)

        query += " ORDER BY created_at DESC, query_id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with self._connection() as connection:
            rows = connection.execute(query, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def get_unanswered_query_by_id(self, query_id: str) -> dict[str, Any] | None:
        """Fetch an unanswered query by ID."""
        cleaned_id = _validate_identifier(query_id, "query_id")
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT query_id, conversation_id, session_id, question,
                       detected_intent, language, confidence_score, status,
                       resolution_notes, created_at, resolved_at, updated_at
                FROM unanswered_queries WHERE query_id = ?
                """,
                (cleaned_id,),
            ).fetchone()
        return dict(row) if row else None

    def resolve_unanswered_query(
        self,
        query_id: str,
        resolution_notes: str,
        status: str = "resolved",
    ) -> bool:
        """Mark an unanswered query as resolved with agricultural extension notes."""
        cleaned_id = _validate_identifier(query_id, "query_id")
        cleaned_status = str(status or "resolved").strip().lower()
        if cleaned_status not in ("pending", "in_review", "resolved", "ignored"):
            raise ValueError(
                "Status must be one of: 'pending', 'in_review', 'resolved', 'ignored'."
            )

        now = _utc_now()
        resolved_at = now if cleaned_status == "resolved" else None

        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE unanswered_queries
                SET status = ?, resolution_notes = ?, resolved_at = ?, updated_at = ?
                WHERE query_id = ?
                """,
                (
                    cleaned_status,
                    resolution_notes.strip() if resolution_notes else "",
                    resolved_at,
                    now,
                    cleaned_id,
                ),
            )
            return cursor.rowcount > 0

    # ===============================================
    # Analytics Events Operations (Weeks 5-6 Extension)
    # ===============================================

    def record_analytics_event(
        self,
        event_type: str,
        conversation_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        session_id: str | None = None,
        event_id: str | None = None,
    ) -> dict[str, Any]:
        """Record an analytics event, sanitizing metadata to prevent sensitive leakages."""
        if not isinstance(event_type, str) or not event_type.strip():
            raise ValueError("event_type must be a non-empty string.")

        cleaned_conv_id = (
            _validate_identifier(conversation_id, "conversation_id")
            if conversation_id
            else None
        )
        cleaned_sess_id = (
            _validate_identifier(session_id, "session_id") if session_id else None
        )
        e_id = (
            _validate_identifier(event_id, "event_id")
            if event_id
            else f"evt-{uuid.uuid4().hex[:16]}"
        )

        sanitized_meta = _sanitize_metadata(metadata)
        serialized_meta = json.dumps(sanitized_meta, ensure_ascii=False)
        now = _utc_now()

        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO analytics_events (
                    event_id, event_type, conversation_id, session_id, metadata, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    metadata = excluded.metadata
                """,
                (e_id, event_type.strip(), cleaned_conv_id, cleaned_sess_id, serialized_meta, now),
            )
        return {
            "event_id": e_id,
            "event_type": event_type.strip(),
            "conversation_id": cleaned_conv_id,
            "session_id": cleaned_sess_id,
            "metadata": sanitized_meta,
            "created_at": now,
        }

    def get_analytics_events(
        self,
        event_type: str | None = None,
        conversation_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Retrieve recorded analytics events with parsed metadata."""
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("Limit must be between 1 and 1000.")
        if not isinstance(offset, int) or offset < 0:
            raise ValueError("Offset must be non-negative.")

        query = (
            "SELECT event_id, event_type, conversation_id, session_id, metadata, created_at "
            "FROM analytics_events"
        )
        clauses = []
        params: list[Any] = []

        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type.strip())
        if conversation_id:
            cleaned_conv_id = _validate_identifier(conversation_id, "conversation_id")
            clauses.append("conversation_id = ?")
            params.append(cleaned_conv_id)

        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at DESC, event_id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        with self._connection() as connection:
            rows = connection.execute(query, tuple(params)).fetchall()

        results = []
        for row in rows:
            record = dict(row)
            try:
                record["metadata"] = json.loads(record.get("metadata") or "{}")
            except (json.JSONDecodeError, TypeError):
                record["metadata"] = {}
            results.append(record)
        return results

    # ==============================================================
    # Session Management & Conversation History (Weeks 5-6 Extension)
    # ==============================================================

    def create_session(self, session_id: str | None = None) -> tuple[str, str]:
        """Create a new authenticated session with an unpredictable token.

        Returns:
            (session_id, session_token)
        """
        if session_id:
            s_id = _validate_identifier(session_id, "session_id")
        else:
            s_id = f"sess_{secrets.token_hex(16)}"

        token = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
        now = _utc_now()

        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO sessions (session_id, session_token, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    session_token = excluded.session_token,
                    updated_at = excluded.updated_at
                """,
                (s_id, token_hash, now, now),
            )
        return s_id, token

    def verify_session(self, session_token: str, session_id: str | None = None) -> str | None:
        """Verify a session token in constant time.

        Returns authenticated session_id if valid, or None if invalid.
        """
        if not session_token or not isinstance(session_token, str):
            return None

        cleaned_token = session_token.strip()
        if len(cleaned_token) > 256 or len(cleaned_token) < 16:
            return None

        token_hash = hashlib.sha256(cleaned_token.encode("utf-8")).hexdigest()
        with self._connection() as connection:
            row = connection.execute(
                "SELECT session_id, session_token FROM sessions WHERE session_token = ?",
                (token_hash,),
            ).fetchone()

            if row is None:
                return None

            # Constant-time comparison to prevent timing attacks
            if not hmac.compare_digest(row["session_token"], token_hash):
                return None

            stored_session_id = row["session_id"]
            if session_id:
                cleaned_req_session = session_id.strip()
                if not hmac.compare_digest(
                    stored_session_id.encode("utf-8"),
                        cleaned_req_session.encode("utf-8"),
                ):
                    return None

            # Update last accessed time
            connection.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (_utc_now(), stored_session_id),
            )
            return stored_session_id

    def list_conversations(
        self,
        session_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List conversations belonging strictly to the authenticated session."""
        session_id = _validate_identifier(session_id, "session_id")
        if not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("Limit must be an integer between 1 and 100.")
        if not isinstance(offset, int) or offset < 0:
            raise ValueError("Offset must be a non-negative integer.")

        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT c.conversation_id, c.created_at, c.updated_at,
                       (SELECT content FROM messages m
                        WHERE m.session_id = c.session_id AND m.conversation_id = c.conversation_id AND m.role = 'user'
                        ORDER BY m.id ASC LIMIT 1) AS first_question,
                       (SELECT content FROM messages m
                        WHERE m.session_id = c.session_id AND m.conversation_id = c.conversation_id
                        ORDER BY m.id DESC LIMIT 1) AS last_message,
                       (SELECT COUNT(*) FROM messages m
                        WHERE m.session_id = c.session_id AND m.conversation_id = c.conversation_id) AS message_count
                FROM conversations c
                WHERE c.session_id = ?
                ORDER BY c.updated_at DESC, c.conversation_id DESC
                LIMIT ? OFFSET ?
                """,
                (session_id, limit, offset),
            ).fetchall()

            results = []
            for row in rows:
                first_q = row["first_question"]
                if first_q:
                    cleaned_q = first_q.strip()
                    title = cleaned_q[:40] + ("…" if len(cleaned_q) > 40 else "")
                    preview = cleaned_q[:80] + ("…" if len(cleaned_q) > 80 else "")
                else:
                    title = "New conversation"
                    last_msg = row["last_message"] or "No messages yet."
                    preview = last_msg[:80] + ("…" if len(last_msg) > 80 else "")

                results.append({
                    "conversation_id": row["conversation_id"],
                    "title": title,
                    "preview": preview,
                    "message_count": row["message_count"],
                    "created_at": row["created_at"],
                    "updated_at": row["updated_at"],
                })
            return results

    def count_conversations(self, session_id: str) -> int:
        """Count total conversations for a given session."""
        session_id = _validate_identifier(session_id, "session_id")
        with self._connection() as connection:
            row = connection.execute(
                "SELECT COUNT(*) FROM conversations WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            return row[0] if row else 0

    def get_conversation_messages_paginated(
        self,
        session_id: str,
        conversation_id: str,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]] | None:
        """Retrieve messages for a session's conversation in chronological order.

        Returns None if conversation does not exist or belongs to another session.
        """
        session_id = _validate_identifier(session_id, "session_id")
        conversation_id = _validate_identifier(conversation_id, "conversation_id")
        if not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("Limit must be between 1 and 500.")
        if not isinstance(offset, int) or offset < 0:
            raise ValueError("Offset must be a non-negative integer.")

        with self._connection() as connection:
            exists = connection.execute(
                "SELECT 1 FROM conversations WHERE session_id = ? AND conversation_id = ?",
                (session_id, conversation_id),
            ).fetchone()
            if not exists:
                return None

            rows = connection.execute(
                """
                SELECT id, role, content, language, intent, created_at
                FROM messages
                WHERE session_id = ? AND conversation_id = ?
                ORDER BY id ASC
                LIMIT ? OFFSET ?
                """,
                (session_id, conversation_id, limit, offset),
            ).fetchall()
            return [dict(row) for row in rows]

    def delete_conversation(self, session_id: str, conversation_id: str) -> bool:
        """Delete a conversation strictly belonging to session_id.

        Preserves foreign-session data and cascades to messages and state.
        Returns True if deleted, False if not found or unauthorized.
        """
        session_id = _validate_identifier(session_id, "session_id")
        conversation_id = _validate_identifier(conversation_id, "conversation_id")

        with self._connection() as connection:
            exists = connection.execute(
                "SELECT 1 FROM conversations WHERE session_id = ? AND conversation_id = ?",
                (session_id, conversation_id),
            ).fetchone()
            if not exists:
                return False

            connection.execute(
                "DELETE FROM messages WHERE session_id = ? AND conversation_id = ?",
                (session_id, conversation_id),
            )
            connection.execute(
                "DELETE FROM conversation_state WHERE session_id = ? AND conversation_id = ?",
                (session_id, conversation_id),
            )
            cursor = connection.execute(
                "DELETE FROM conversations WHERE session_id = ? AND conversation_id = ?",
                (session_id, conversation_id),
            )
            return cursor.rowcount > 0
