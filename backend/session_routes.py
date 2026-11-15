"""FastAPI REST routes for session management and conversation history."""

from datetime import datetime, timezone
import logging
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from conversation_store import ConversationStore
from security import validate_identifier

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Sessions & Conversations"])


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def get_conversation_store() -> ConversationStore:
    """Dependency that retrieves the active ConversationStore instance."""
    import main

    store = getattr(main, "conversation_store", None)
    if store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Conversation storage is currently unavailable.",
        )
    return store


def verify_session_credentials(
    token: str | None,
    session_id: str | None,
    store: ConversationStore,
) -> str | None:
    """Return the session bound to valid credentials, or None."""
    if not isinstance(token, str) or not token.strip():
        return None
    if session_id is not None and not isinstance(session_id, str):
        return None
    return store.verify_session(token.strip(), session_id=session_id)


async def get_authenticated_session(
    authorization: str | None = Header(None),
    x_session_token: str | None = Header(None, alias="X-Session-Token"),
    x_session_id: str | None = Header(None, alias="X-Session-ID"),
    store: ConversationStore = Depends(get_conversation_store),
) -> str:
    """Dependency enforcing session authentication.

    Accepts credentials via:
      - Authorization: Bearer <session_token>
      - X-Session-Token: <session_token>
    Optionally validates that the token matches X-Session-ID.
    Returns the authenticated session_id, or raises HTTP 401.
    """
    token: str | None = None
    if authorization:
        parts = authorization.strip().split()
        if len(parts) == 2 and parts[0].lower() == "bearer":
            token = parts[1].strip()
        elif len(parts) == 1:
            token = parts[0].strip()

    if not token and x_session_token:
        token = x_session_token.strip()

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session credentials required. Please provide a valid session token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    session_id = verify_session_credentials(token, x_session_id, store)
    if not session_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return session_id


# ==========================================
# Pydantic Schemas
# ==========================================


class SessionResponse(BaseModel):
    session_id: str = Field(..., description="Server-generated unpredictable session identifier")
    session_token: str = Field(..., description="High-entropy bearer token for authenticating history operations")
    created_at: str = Field(..., description="ISO 8601 creation timestamp")


class ConversationSummary(BaseModel):
    conversation_id: str
    title: str
    preview: str
    message_count: int
    created_at: str
    updated_at: str


class ConversationListResponse(BaseModel):
    session_id: str
    conversations: list[ConversationSummary]
    total: int
    limit: int
    offset: int


class MessageItem(BaseModel):
    id: int
    role: str
    content: str
    language: str
    intent: str | None = None
    created_at: str


class ConversationMessagesResponse(BaseModel):
    conversation_id: str
    messages: list[MessageItem]
    limit: int
    offset: int


class DeleteConversationResponse(BaseModel):
    success: bool
    message: str


# ==========================================
# Endpoints
# ==========================================


@router.post(
    "/sessions",
    response_model=SessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new secure session",
)
async def create_session(
    request: Request,
    store: ConversationStore = Depends(get_conversation_store),
):
    """Create a new session securely.

    Generates an unpredictable session identifier and a secure 256-bit token
    using Python's secrets module. Arbitrary client-provided ownership is not accepted.
    """
    session_id, session_token = store.create_session()
    return SessionResponse(
        session_id=session_id,
        session_token=session_token,
        created_at=_utc_now_iso(),
    )


@router.get(
    "/conversations",
    response_model=ConversationListResponse,
    summary="List conversations for the authenticated session",
)
async def list_conversations(
    limit: int = Query(50, ge=1, le=100, description="Max conversations to return (1-100)"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    session_id: str = Depends(get_authenticated_session),
    store: ConversationStore = Depends(get_conversation_store),
):
    """Return conversations belonging strictly to the authenticated session."""
    conversations = store.list_conversations(session_id, limit=limit, offset=offset)
    total = store.count_conversations(session_id)
    return ConversationListResponse(
        session_id=session_id,
        conversations=conversations,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/conversations/{conversation_id}/messages",
    response_model=ConversationMessagesResponse,
    summary="Get chronological messages for a conversation",
)
async def get_conversation_messages(
    conversation_id: str,
    limit: int = Query(100, ge=1, le=500, description="Max messages to return (1-500)"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    session_id: str = Depends(get_authenticated_session),
    store: ConversationStore = Depends(get_conversation_store),
):
    """Return messages for a conversation strictly owned by the authenticated session.

    Preserves chronological ordering. Returns 404 if the conversation does not exist
    or belongs to another session.
    """
    cleaned_conv_id, err = validate_identifier(conversation_id, "conversation_id")
    if err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=err,
        )

    messages = store.get_conversation_messages_paginated(
        session_id=session_id,
        conversation_id=cleaned_conv_id,
        limit=limit,
        offset=offset,
    )

    if messages is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )

    return ConversationMessagesResponse(
        conversation_id=cleaned_conv_id,
        messages=messages,
        limit=limit,
        offset=offset,
    )


@router.delete(
    "/conversations/{conversation_id}",
    response_model=DeleteConversationResponse,
    summary="Delete a conversation belonging to the authenticated session",
)
async def delete_conversation(
    conversation_id: str,
    session_id: str = Depends(get_authenticated_session),
    store: ConversationStore = Depends(get_conversation_store),
):
    """Delete only the specified conversation belonging to the authenticated session.

    Preserves foreign-session data and cascades to messages and state in a transaction.
    Returns 404 if the conversation does not exist or belongs to another session.
    """
    cleaned_conv_id, err = validate_identifier(conversation_id, "conversation_id")
    if err:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=err,
        )

    deleted = store.delete_conversation(session_id, cleaned_conv_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )

    return DeleteConversationResponse(
        success=True,
        message="Conversation deleted successfully.",
    )
