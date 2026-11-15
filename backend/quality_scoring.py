"""Transparent response-quality scoring and a bounded local review queue."""

from collections import deque
from datetime import datetime, timezone
import os
import threading
import uuid
from typing import Any


REVIEW_THRESHOLD = 0.55
_review_items: deque[dict[str, Any]] = deque(maxlen=200)
_review_lock = threading.Lock()


def _configured_review_threshold() -> float:
    raw = os.getenv("FARMSAATHI_REVIEW_THRESHOLD")
    if raw is None:
        return REVIEW_THRESHOLD
    try:
        threshold = float(raw)
    except ValueError as error:
        raise ValueError(
            "FARMSAATHI_REVIEW_THRESHOLD must be a number from 0 to 1."
        ) from error
    if not 0 <= threshold <= 1:
        raise ValueError(
            "FARMSAATHI_REVIEW_THRESHOLD must be a number from 0 to 1."
        )
    return threshold


def score_response(
    evidence: list[dict[str, Any]],
    language: str,
    intent: str,
    live_status: str | None = None,
    crop: str | None = None,
) -> dict[str, Any]:
    best = evidence[0] if evidence else {}
    relevance = max(0.0, min(1.0, float(best.get("similarity", 0.0) or 0.0)))
    live_succeeded = live_status == "success"
    if live_succeeded:
        relevance = max(relevance, 0.8)

    source_found = bool(best.get("source")) or live_succeeded
    evidence_found = bool(evidence) or live_succeeded
    language_match = (
        str(best.get("language", "")).casefold() == language.casefold()
        if evidence
        else live_succeeded
    )
    intent_match = (
        best.get("topic") == intent
        or intent in (best.get("intents") or ())
        if evidence
        else live_succeeded
    )

    crop_requested = bool(isinstance(crop, str) and crop.strip())
    req_crop_normalized = str(crop).strip().casefold() if crop_requested else ""
    evidence_crop = str(best.get("crop") or "").strip().casefold() if evidence else ""
    if not crop_requested or live_succeeded:
        crop_match = True
    elif evidence_crop:
        crop_match = evidence_crop == req_crop_normalized
    else:
        title = str(best.get("title") or "").casefold()
        keywords = str(best.get("keywords") or "").casefold()
        crop_match = (req_crop_normalized in title) or (req_crop_normalized in keywords)

    factors = [
        (0.30 if live_status is not None else 0.40, relevance),
        (0.20, float(evidence_found)),
        (0.10, float(source_found)),
        (0.10 if live_status is not None else 0.15, float(language_match)),
        (0.10 if live_status is not None else 0.15, float(intent_match)),
    ]
    if live_status is not None:
        factors.append((0.20, float(live_succeeded)))
    total_weight = sum(weight for weight, _ in factors)
    score = sum(weight * value for weight, value in factors) / total_weight
    review_threshold = _configured_review_threshold()

    if not crop_match:
        score = min(score * 0.6, max(0.0, review_threshold - 0.05))

    live_data_unavailable = (
        intent in ("market_prices", "weather")
        and live_status == "unconfigured"
    )

    level = (
        "low"
        if live_data_unavailable
        else "high"
        if score >= 0.80 and crop_match
        else "moderate"
        if score >= review_threshold and crop_match
        else "low"
    )
    review_required = (
        live_data_unavailable
        or (score < review_threshold)
        or (not crop_match)
    )
    return {
        "score": round(score, 3),
        "level": level,
        "review_required": review_required,
        "review_threshold": review_threshold,
        "factors": {
            "retrieval_relevance": round(relevance, 3),
            "suitable_evidence": evidence_found,
            "source_available": source_found,
            "language_match": language_match,
            "intent_match": intent_match,
            "crop_match": crop_match,
            "live_data_status": live_status,
        },
    }


def enqueue_review(intent: str, language: str, score: float) -> dict[str, Any]:
    item = {
        "review_id": str(uuid.uuid4()),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "intent": intent,
        "language": language,
        "confidence_score": round(score, 3),
        "status": "pending",
    }
    with _review_lock:
        _review_items.append(item)
    return dict(item)


def get_review_queue() -> list[dict[str, Any]]:
    with _review_lock:
        return [dict(item) for item in _review_items]
