"""Security, input validation, and rate-limiting utilities for FarmSaathi."""

from datetime import datetime, timezone
import logging
import os
import re
import threading
import time
from typing import Any

from fastapi import HTTPException, Request, status

logger = logging.getLogger(__name__)

MAX_QUESTION_LENGTH = 1000
MAX_IDENTIFIER_LENGTH = 200

# Prohibited characters in identifiers (prevent path traversal, SQL injection fragments, XSS tags)
DISALLOWED_IDENTIFIER_CHARS = set("/\\<>;'\"%`")


def validate_and_clean_question(text: Any) -> tuple[str | None, str | None]:
    """Validate and clean user farming questions safely.

    Returns:
        (cleaned_text, None) on success.
        (None, error_message) on validation failure.
    """
    if text is None or not isinstance(text, str):
        return None, "Please enter a farming question as text."

    # Raw length check before strip (prevent processing giant payloads)
    if len(text) > MAX_QUESTION_LENGTH:
        return (
            None,
            f"Question is too long (maximum {MAX_QUESTION_LENGTH} characters).",
        )

    # Check for unsafe control characters (characters < 32 except tab, newline, carriage return, and 127/DEL)
    if any(
        (ord(c) < 32 and c not in ("\n", "\t", "\r")) or ord(c) == 127
        for c in text
    ):
        return None, "Question contains invalid control characters."

    # Normalize whitespace safely: collapses whitespace/newlines to single space, strips ends
    cleaned = re.sub(r"\s+", " ", text).strip()

    if not cleaned:
        return None, "Please enter a farming question."

    if len(cleaned) > MAX_QUESTION_LENGTH:
        return (
            None,
            f"Question is too long (maximum {MAX_QUESTION_LENGTH} characters).",
        )

    return cleaned, None


def validate_identifier(value: Any, name: str) -> tuple[str | None, str | None]:
    """Validate a session_id or conversation_id string.

    Returns:
        (cleaned_id, None) on success.
        (None, error_message) on validation failure.
    """
    if value is None or not isinstance(value, str):
        return None, f"Invalid {name}; value must be a string."

    cleaned = value.strip()
    if not cleaned or len(cleaned) > MAX_IDENTIFIER_LENGTH:
        return (
            None,
            f"Invalid {name}; must contain between 1 and {MAX_IDENTIFIER_LENGTH} characters.",
        )

    if any(ord(c) < 32 or ord(c) == 127 for c in cleaned):
        return None, f"Invalid {name}; must not contain control characters."

    if any(c in DISALLOWED_IDENTIFIER_CHARS for c in cleaned):
        return None, f"Invalid {name}; contains disallowed characters."

    if ".." in cleaned:
        return None, f"Invalid {name}; path traversal sequences are not allowed."

    return cleaned, None


class SlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter by client identifier."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: int,
        name: str = "rate_limiter",
    ) -> None:
        self.max_requests = max(1, max_requests)
        self.window_seconds = max(1, window_seconds)
        self.name = name
        self._history: dict[str, list[float]] = {}
        self._lock = threading.Lock()
        self._last_cleanup = time.monotonic()

    def is_allowed(self, key: str) -> tuple[bool, int]:
        """Check if request for key is allowed.

        Returns (allowed: bool, retry_after_seconds: int).
        """
        now = time.monotonic()
        with self._lock:
            # Periodic cleanup of keys older than window
            if now - self._last_cleanup > max(60, self.window_seconds * 2):
                cutoff = now - self.window_seconds
                stale_keys = [
                    k
                    for k, timestamps in self._history.items()
                    if not timestamps or timestamps[-1] < cutoff
                ]
                for k in stale_keys:
                    self._history.pop(k, None)
                self._last_cleanup = now

            timestamps = self._history.setdefault(key, [])
            cutoff = now - self.window_seconds

            # Filter out timestamps outside window
            while timestamps and timestamps[0] <= cutoff:
                timestamps.pop(0)

            if len(timestamps) >= self.max_requests:
                oldest_in_window = timestamps[0]
                retry_after = max(1, int(self.window_seconds - (now - oldest_in_window)) + 1)
                return False, retry_after

            timestamps.append(now)
            return True, 0

    def reset(self) -> None:
        """Reset all tracked history (useful in tests)."""
        with self._lock:
            self._history.clear()
            self._last_cleanup = time.monotonic()


def _get_client_ip(request: Request) -> str:
    """Extract client IP safely from request or proxy headers."""
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        # First IP in X-Forwarded-For is the originating client
        return forwarded.split(",")[0].strip()
    real_ip = request.headers.get("x-real-ip")
    if real_ip:
        return real_ip.strip()
    if request.client and request.client.host:
        return request.client.host
    return "127.0.0.1"


def parse_rate_limit(env_value: str, default_max: int, default_window: int) -> tuple[int, int]:
    """Parse 'X/minute' or 'X/second' or 'X' format into (max_requests, window_seconds)."""
    if not env_value or not env_value.strip():
        return default_max, default_window
    raw = env_value.strip().lower()
    if "/" in raw:
        parts = raw.split("/", 1)
        try:
            reqs = int(parts[0].strip())
            unit = parts[1].strip()
            if unit in ("s", "sec", "second"):
                window = 1
            elif unit in ("m", "min", "minute"):
                window = 60
            elif unit in ("h", "hr", "hour"):
                window = 3600
            else:
                window = int(unit)
            return max(1, reqs), max(1, window)
        except (ValueError, IndexError):
            logger.warning("Invalid rate limit configuration '%s'; using default.", env_value)
            return default_max, default_window
    try:
        reqs = int(raw)
        return max(1, reqs), default_window
    except ValueError:
        return default_max, default_window


# Configurable Rate Limiters initialized from environment
_voice_reqs, _voice_window = parse_rate_limit(
    os.getenv("FARMSAATHI_RATE_LIMIT_VOICE", "20/minute"),
    default_max=20,
    default_window=60,
)
voice_rate_limiter = SlidingWindowRateLimiter(
    max_requests=_voice_reqs,
    window_seconds=_voice_window,
    name="voice_rate_limiter",
)

_ws_msg_reqs, _ws_msg_window = parse_rate_limit(
    os.getenv("FARMSAATHI_RATE_LIMIT_WS_MESSAGE", "60/minute"),
    default_max=60,
    default_window=60,
)
ws_message_rate_limiter = SlidingWindowRateLimiter(
    max_requests=_ws_msg_reqs,
    window_seconds=_ws_msg_window,
    name="ws_message_rate_limiter",
)

_ws_conn_reqs, _ws_conn_window = parse_rate_limit(
    os.getenv("FARMSAATHI_RATE_LIMIT_WS_CONNECT", "30/minute"),
    default_max=30,
    default_window=60,
)
ws_connect_rate_limiter = SlidingWindowRateLimiter(
    max_requests=_ws_conn_reqs,
    window_seconds=_ws_conn_window,
    name="ws_connect_rate_limiter",
)


async def check_voice_rate_limit(request: Request) -> None:
    """Dependency that enforces rate limiting on HTTP voice endpoints."""
    ip = _get_client_ip(request)
    allowed, retry_after = voice_rate_limiter.is_allowed(ip)
    if not allowed:
        logger.warning("Voice rate limit exceeded for client %s.", ip)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many voice requests. Please wait a moment before trying again.",
            headers={"Retry-After": str(retry_after)},
        )
