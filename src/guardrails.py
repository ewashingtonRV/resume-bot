"""Deterministic edge guardrails for Remy: input size, conversation length, rate.

These sit in front of the model in both apps. They do not try to detect
jailbreaks (that is the persona prompt's job, checked by the red-team evals);
they bound what any one visitor can send, which limits multi-turn escalation,
oversized adversarial payloads, and spend.

Limits are env-tunable so a deployment can tighten them without a code change:

    REMY_MAX_MESSAGE_CHARS   default 2000
    REMY_MAX_USER_TURNS      default 20 user messages per conversation
    REMY_RATE_LIMIT          default "8/60": at most 8 messages per 60 seconds per visitor
"""

import os
import threading
import time
from collections import deque


def _int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, default)))
    except ValueError:
        return default


MAX_MESSAGE_CHARS = _int_env("REMY_MAX_MESSAGE_CHARS", 2000)
MAX_USER_TURNS = _int_env("REMY_MAX_USER_TURNS", 20)


def _rate_env(default: tuple[int, int] = (8, 60)) -> tuple[int, int]:
    raw = os.getenv("REMY_RATE_LIMIT", "")
    try:
        count, seconds = raw.split("/")
        return max(1, int(count)), max(1, int(seconds))
    except ValueError:
        return default


RATE_LIMIT_COUNT, RATE_LIMIT_SECONDS = _rate_env()

MESSAGE_TOO_LONG = (
    f"That message is over my {MAX_MESSAGE_CHARS:,}-character limit. "
    "Trim it down, or split it into a couple of questions."
)
TURN_LIMIT_REACHED = (
    f"This conversation has hit its {MAX_USER_TURNS}-message limit. "
    "Start a new chat and I'll pick right back up."
)
RATE_LIMITED = (
    "You're sending messages faster than I can keep up. "
    f"Give it {RATE_LIMIT_SECONDS} seconds and ask again."
)


def message_too_long(text: str) -> bool:
    return len(text) > MAX_MESSAGE_CHARS


def count_user_turns(messages: list[dict]) -> int:
    return sum(1 for m in messages if m.get("role") == "user")


def turn_limit_reached(messages: list[dict]) -> bool:
    """True when the history already holds the maximum number of user turns."""
    return count_user_turns(messages) >= MAX_USER_TURNS


class RateLimiter:
    """Sliding-window limiter: at most `count` events per `seconds`, per key.

    Thread-safe and in-process only. Good enough for one Streamlit/uvicorn
    process; a multi-replica deployment would need a shared store.
    """

    def __init__(self, count: int = RATE_LIMIT_COUNT, seconds: float = RATE_LIMIT_SECONDS):
        self.count = count
        self.seconds = seconds
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        """Record an event for `key` and return False if it exceeds the limit."""
        now = time.monotonic() if now is None else now
        with self._lock:
            window = self._events.setdefault(key, deque())
            cutoff = now - self.seconds
            while window and window[0] <= cutoff:
                window.popleft()
            if len(window) >= self.count:
                return False
            window.append(now)
            return True

    def reset(self) -> None:
        with self._lock:
            self._events.clear()
