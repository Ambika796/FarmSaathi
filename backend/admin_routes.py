"""Admin dashboard endpoints for FarmSaathi analytics, ratings, and knowledge."""

import json
import logging
import os
from pathlib import Path
import secrets
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from pydantic import BaseModel, Field

from conversation_store import ConversationStore
from session_routes import get_conversation_store
import knowledge_base as kb

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/admin", tags=["Admin Dashboard"])

def verify_admin_access(
    x_admin_key: str | None = Header(None, alias="X-Admin-Key"),
    authorization: str | None = Header(None),
) -> bool:
    """Verify administrator credentials via constant-time comparison.

    Requires ADMIN_API_KEY from environment variables. If not configured,
    admin access fails securely.
    """
    expected_key = (os.getenv("ADMIN_API_KEY") or "").strip()
    if not expected_key:
        logger.error("ADMIN_API_KEY is not configured in backend environment variables. Admin access disabled.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Admin access is disabled. Server administrator key is not configured.",
        )

    token: str | None = None

    if x_admin_key:
        token = x_admin_key.strip()
    elif authorization:
        parts = authorization.strip().split()
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()
        elif len(parts) == 1:
            token = parts[0].strip()

    if not token or not secrets.compare_digest(token, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Admin authentication required. Invalid or missing admin credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return True


class KnowledgeEntryCreate(BaseModel):
    topic: str = Field(..., min_length=2, max_length=100)
    language: str = Field(..., min_length=2, max_length=50)
    text: str = Field(..., min_length=10, max_length=2000)
    source: str = Field("Admin Curated Guidance", max_length=200)
    source_url: str | None = None
    crop: str | None = None


@router.get("/analytics", summary="System usage analytics")
async def get_admin_analytics(
    authenticated: bool = Depends(verify_admin_access),
    store: ConversationStore = Depends(get_conversation_store),
) -> dict[str, Any]:
    """Return aggregated system usage metrics from SQLite."""
    with store._connection() as connection:
        session_count = connection.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
        conversation_count = connection.execute("SELECT COUNT(*) FROM conversations").fetchone()[0]
        total_messages = connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
        user_queries = connection.execute("SELECT COUNT(*) FROM messages WHERE role='user'").fetchone()[0]

        lang_rows = connection.execute(
            "SELECT language, COUNT(*) FROM messages WHERE role='user' GROUP BY language"
        ).fetchall()
        languages = {row[0] or "Unknown": row[1] for row in lang_rows}

        fb_rows = connection.execute(
            "SELECT rating, COUNT(*) FROM feedback GROUP BY rating"
        ).fetchall()
        feedback_summary = {row[0]: row[1] for row in fb_rows}

    total_fb = sum(feedback_summary.values())
    helpful_fb = int(feedback_summary.get("helpful", 0) + feedback_summary.get("positive", 0))
    satisfaction_rate = round((helpful_fb / total_fb * 100), 1) if total_fb > 0 else 100.0

    return {
        "total_sessions": session_count,
        "total_conversations": conversation_count,
        "total_messages": total_messages,
        "total_user_queries": user_queries,
        "languages": languages,
        "feedback_counts": feedback_summary,
        "satisfaction_rate_percent": satisfaction_rate,
    }


@router.get("/unanswered", summary="Unanswered or low-confidence queries")
async def get_unanswered_queries(
    limit: int = Query(50, ge=1, le=200),
    authenticated: bool = Depends(verify_admin_access),
    store: ConversationStore = Depends(get_conversation_store),
) -> dict[str, Any]:
    """Return recent queries that required follow-up or were categorized as general."""
    with store._connection() as connection:
        rows = connection.execute(
            """
            SELECT id, conversation_id, content, language, intent, created_at
            FROM messages
            WHERE role = 'user' AND (intent = 'general' OR intent IS NULL)
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    queries = [
        {
            "message_id": row[0],
            "conversation_id": row[1],
            "query": row[2],
            "language": row[3],
            "intent": row[4] or "unclassified",
            "created_at": row[5],
        }
        for row in rows
    ]
    return {"total": len(queries), "queries": queries}


@router.get("/satisfaction", summary="Farmer satisfaction ratings and comments")
async def get_satisfaction_ratings(
    limit: int = Query(50, ge=1, le=200),
    authenticated: bool = Depends(verify_admin_access),
    store: ConversationStore = Depends(get_conversation_store),
) -> dict[str, Any]:
    """Return recent feedback ratings and comments."""
    with store._connection() as connection:
        rows = connection.execute(
            """
            SELECT feedback_id, session_id, conversation_id, message_id, rating, comment, created_at
            FROM feedback
            ORDER BY created_at DESC, feedback_id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    items = [
        {
            "feedback_id": row[0],
            "session_id": row[1],
            "conversation_id": row[2],
            "message_id": row[3],
            "rating": row[4],
            "comment": row[5],
            "created_at": row[6],
        }
        for row in rows
    ]
    helpful_count = sum(1 for i in items if i["rating"] in ("helpful", "positive"))
    rate = round((helpful_count / len(items) * 100), 1) if items else 100.0

    return {
        "total_feedback": len(items),
        "satisfaction_percent": rate,
        "items": items,
    }


@router.get("/knowledge", summary="List knowledge base entries")
async def list_knowledge_entries(
    authenticated: bool = Depends(verify_admin_access),
) -> dict[str, Any]:
    """Return active curated knowledge base entries."""
    entries = getattr(kb, "KNOWLEDGE_BASE", [])
    return {"total": len(entries), "entries": entries}


@router.post("/knowledge", status_code=status.HTTP_201_CREATED, summary="Add knowledge base entry")
async def add_knowledge_entry(
    entry: KnowledgeEntryCreate,
    authenticated: bool = Depends(verify_admin_access),
) -> dict[str, Any]:
    """Add a new curated agricultural entry to the live knowledge base."""
    new_record = {
        "topic": entry.topic.strip(),
        "language": entry.language.strip(),
        "text": entry.text.strip(),
        "source": entry.source.strip(),
        "source_url": entry.source_url.strip() if entry.source_url else None,
        "crop": entry.crop.strip().casefold() if entry.crop else None,
    }

    if hasattr(kb, "KNOWLEDGE_BASE") and isinstance(kb.KNOWLEDGE_BASE, list):
        kb.KNOWLEDGE_BASE.append(new_record)

    json_file = Path(__file__).resolve().parent / "knowledge_base.json"
    try:
        if json_file.exists():
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                data.append(new_record)
                with open(json_file, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
    except Exception as err:
        logger.warning("Could not persist new knowledge entry to json file: %s", err)

    return {"status": "success", "message": "Knowledge entry added.", "entry": new_record}
