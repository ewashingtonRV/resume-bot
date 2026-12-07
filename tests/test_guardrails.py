"""Edge guardrails: message size, conversation length, per-visitor rate."""

from src import guardrails
from src.guardrails import RateLimiter


def test_message_length_bound():
    assert guardrails.message_too_long("x" * guardrails.MAX_MESSAGE_CHARS) is False
    assert guardrails.message_too_long("x" * (guardrails.MAX_MESSAGE_CHARS + 1)) is True


def test_turn_limit_counts_only_user_messages():
    history = []
    for _ in range(guardrails.MAX_USER_TURNS - 1):
        history += [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    assert guardrails.count_user_turns(history) == guardrails.MAX_USER_TURNS - 1
    assert guardrails.turn_limit_reached(history) is False
    history.append({"role": "user", "content": "one more"})
    assert guardrails.turn_limit_reached(history) is True


def test_rate_limiter_sliding_window():
    limiter = RateLimiter(count=3, seconds=10)
    assert [limiter.allow("a", now=t) for t in (0, 1, 2)] == [True, True, True]
    assert limiter.allow("a", now=3) is False          # 4th inside the window
    assert limiter.allow("b", now=3) is True           # other visitors unaffected
    assert limiter.allow("a", now=10.01) is True       # first event aged out
    assert limiter.allow("a", now=10.02) is False      # still 3 in the last 10s


def test_rate_limiter_reset():
    limiter = RateLimiter(count=1, seconds=60)
    assert limiter.allow("a", now=0) is True
    assert limiter.allow("a", now=1) is False
    limiter.reset()
    assert limiter.allow("a", now=2) is True


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("REMY_RATE_LIMIT", "2/30")
    assert guardrails._rate_env() == (2, 30)
    monkeypatch.setenv("REMY_RATE_LIMIT", "garbage")
    assert guardrails._rate_env() == (8, 60)
    monkeypatch.setenv("REMY_MAX_USER_TURNS", "0")
    assert guardrails._int_env("REMY_MAX_USER_TURNS", 20) == 1  # floor of 1
