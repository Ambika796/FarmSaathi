"""FastAPI REST routes for farmer feedback and assistant response rating."""

import logging
from typing import Any, Literal
from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field, field_validator

from conversation_store import ConversationStore
from security import validate_identifier
from session_routes import get_authenticated_session, get_conversation_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["Feedback"])

VALID_RATINGS = {
    "helpful": "helpful",
    "thumbs_up": "helpful",
    "up": "helpful",
    "positive": "helpful",
    "1": "helpful",
    "true": "helpful",
    "not_helpful": "not_helpful",
    "thumbs_down": "not_helpful",
    "down": "not_helpful",
    "negative": "not_helpful",
    "0": "not_helpful",
    "false": "not_helpful",
}


# ==========================================
# Pydantic Schemas
# ==========================================


class FeedbackSubmitRequest(BaseModel):
    conversation_id: str = Field(..., description="ID of the conversation being rated")
    message_id: int | str = Field(..., description="ID of the assistant message being rated")
    rating: str = Field(
        ...,
        description="Rating: 'helpful' (thumbs up) or 'not_helpful' (thumbs down)",
        examples=["helpful", "not_helpful"],
    )
    comment: str | None = Field(
        None,
        max_length=1000,
        description="Optional farmer feedback comment or clarification",
    )

    @field_validator("rating")
    @classmethod
    def validate_rating_value(cls, value: str) -> str:
        if not value or not isinstance(value, str):
            raise ValueError("Rating must be a non-empty string.")
        normalized = value.strip().lower()
        if normalized not in VALID_RATINGS:
            raise ValueError(
                "Invalid rating. Must be 'helpful' (thumbs up) or 'not_helpful' (thumbs down)."
            )
        return VALID_RATINGS[normalized]


class FeedbackItem(BaseModel):
    feedback_id: str
    session_id: str | None = None
    conversation_id: str
    message_id: str | None = None
    rating: str
    comment: str | None = None
    created_at: str
    updated: bool = False


class FeedbackListResponse(BaseModel):
    session_id: str
    feedback: list[FeedbackItem]
    total: int
    limit: int
    offset: int


# ==========================================
# Endpoints
# ==========================================


@router.post(
    "/feedback",
    response_model=FeedbackItem,
    status_code=status.HTTP_200_OK,
    summary="Submit or update feedback for an assistant response",
)
async def submit_feedback(
    payload: FeedbackSubmitRequest,
    session_id: str = Depends(get_authenticated_session),
    store: ConversationStore = Depends(get_conversation_store),
):
    """Submit a rating for an assistant response.

    Verifies that the conversation and message belong to the authenticated session,
    rejects attempts to rate user messages, and updates existing ratings in place.
    """
    clean_conv_id, conv_err = validate_identifier(payload.conversation_id, "conversation_id")
    if conv_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=conv_err)

    # 1. Verify message exists and belongs strictly to this session and conversation
    message = store.get_message(
        session_id=session_id,
        conversation_id=clean_conv_id,
        message_id=payload.message_id,
    )

    if message is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message or conversation not found in your session.",
        )

    # 2. Verify that only assistant responses can be rated (farmers cannot rate their own prompts)
    if message.get("role") != "assistant":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only assistant responses can be rated.",
        )

    # 3. Record or update rating
    result = store.record_feedback(
        conversation_id=clean_conv_id,
        rating=payload.rating,
        message_id=payload.message_id,
        comment=payload.comment,
        session_id=session_id,
    )

    return FeedbackItem(
        feedback_id=result["feedback_id"],
        session_id=session_id,
        conversation_id=clean_conv_id,
        message_id=result["message_id"],
        rating=payload.rating,  # Return friendly 'helpful' / 'not_helpful'
        comment=result["comment"],
        created_at=result["created_at"],
        updated=result.get("updated", False),
    )


@router.get(
    "/feedback",
    response_model=FeedbackListResponse,
    summary="List feedback submitted by the authenticated session",
)
async def list_feedback(
    conversation_id: str | None = Query(None, description="Optional conversation filter"),
    limit: int = Query(50, ge=1, le=100, description="Max records to return"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    session_id: str = Depends(get_authenticated_session),
    store: ConversationStore = Depends(get_conversation_store),
):
    """Retrieve feedback records submitted by the authenticated session."""
    clean_conv_id = None
    if conversation_id:
        clean_conv_id, conv_err = validate_identifier(conversation_id, "conversation_id")
        if conv_err:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=conv_err)

    records = store.get_feedback(
        session_id=session_id,
        conversation_id=clean_conv_id,
        limit=limit,
        offset=offset,
    )
    total = store.count_feedback(
        session_id=session_id,
        conversation_id=clean_conv_id,
    )

    items = []
    for r in records:
        canonical_rating = "helpful" if r["rating"] == "positive" else "not_helpful"
        items.append(
            FeedbackItem(
                feedback_id=r["feedback_id"],
                session_id=r["session_id"],
                conversation_id=r["conversation_id"],
                message_id=r["message_id"],
                rating=canonical_rating,
                comment=r["comment"],
                created_at=r["created_at"],
                updated=False,
            )
        )

    return FeedbackListResponse(
        session_id=session_id,
        feedback=items,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/conversations/{conversation_id}/feedback",
    response_model=FeedbackListResponse,
    summary="List feedback for a specific conversation of the authenticated session",
)
async def list_conversation_feedback(
    conversation_id: str,
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    session_id: str = Depends(get_authenticated_session),
    store: ConversationStore = Depends(get_conversation_store),
):
    """Retrieve feedback records for a specific conversation strictly owned by the session."""
    clean_conv_id, conv_err = validate_identifier(conversation_id, "conversation_id")
    if conv_err:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=conv_err)

    records = store.get_feedback(
        session_id=session_id,
        conversation_id=clean_conv_id,
        limit=limit,
        offset=offset,
    )
    total = store.count_feedback(
        session_id=session_id,
        conversation_id=clean_conv_id,
    )

    items = []
    for r in records:
        canonical_rating = "helpful" if r["rating"] == "positive" else "not_helpful"
        items.append(
            FeedbackItem(
                feedback_id=r["feedback_id"],
                session_id=r["session_id"],
                conversation_id=r["conversation_id"],
                message_id=r["message_id"],
                rating=canonical_rating,
                comment=r["comment"],
                created_at=r["created_at"],
                updated=False,
            )
        )

    return FeedbackListResponse(
        session_id=session_id,
        feedback=items,
        total=total,
        limit=limit,
        offset=offset,
    )
