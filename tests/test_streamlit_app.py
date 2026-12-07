"""Streamlit UI tests via streamlit.testing.v1.AppTest.

The script is re-executed by AppTest on every run, so `respond` is patched at
its source (src.chat) rather than on apps.streamlit_app. The autouse
fixture_content fixture points the content store at tests/fixtures/content.
"""

from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from apps import streamlit_app
from apps.streamlit_app import TOPICS, best_pr_window, github_activity_blurb
from src import guardrails

APP = "apps/streamlit_app.py"
MOCK_ANSWER = "Mock answer from Remy."


@pytest.fixture
def mock_respond():
    # Don't patch time.sleep: AppTest's wait loop uses it, and a no-op
    # sleep turns that loop into a GIL-hogging spin that starves the script.
    with patch("src.chat.respond", return_value=MOCK_ANSWER) as m:
        yield m


def run_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert not at.exception
    return at


def topic_buttons(at: AppTest):
    return [b for b in at.sidebar.button if b.key and b.key.startswith("topic-")]


def test_sidebar_has_profile_and_topics(mock_respond):
    at = run_app()
    buttons = topic_buttons(at)
    assert len(buttons) == len(TOPICS)
    labels = " ".join(b.label for b in buttons)
    for topic in TOPICS:
        assert topic.label in labels
    assert at.chat_input[0].placeholder == "Message Remy"
    # Greeting shows when there is no history.
    assert len(at.chat_message) == 1
    assert at.chat_message[0].name == "assistant"
    assert at.session_state["messages"] == []


def test_topic_click_seeds_chat(mock_respond):
    at = run_app()
    at.sidebar.button(key=TOPICS[0].key).click().run()
    assert not at.exception

    messages = at.session_state["messages"]
    assert messages[0] == {"role": "user", "content": TOPICS[0].question}
    assert messages[1] == {"role": "assistant", "content": MOCK_ANSWER}
    mock_respond.assert_called_once()
    history_arg = mock_respond.call_args.args[0]
    assert history_arg[0]["content"] == TOPICS[0].question
    # Each conversation is traced under the session's thread id.
    assert mock_respond.call_args.kwargs["thread_id"] == at.session_state["thread_id"]
    assert mock_respond.call_args.kwargs["metadata"] == {"surface": "streamlit"}


def test_chat_input_round_trip(mock_respond):
    at = run_app()
    at.chat_input[0].set_value("What is RaaS?").run()
    assert not at.exception

    messages = at.session_state["messages"]
    assert messages == [
        {"role": "user", "content": "What is RaaS?"},
        {"role": "assistant", "content": MOCK_ANSWER},
    ]
    mock_respond.assert_called_once()


def test_new_chat_clears_history(mock_respond):
    at = run_app()
    at.chat_input[0].set_value("Hello").run()
    assert len(at.session_state["messages"]) == 2

    first_thread = at.session_state["thread_id"]
    assert len(first_thread) == 36  # UUID

    at.button(key="new_chat").click().run()
    assert not at.exception
    assert at.session_state["messages"] == []
    # Back to the greeting, with a fresh thread id so traces don't merge.
    assert len(at.chat_message) == 1
    assert at.session_state["thread_id"] != first_thread


def test_debug_expander_only_with_flag(mock_respond, monkeypatch):
    monkeypatch.delenv("REMY_DEBUG", raising=False)
    at = run_app()
    assert len(at.sidebar.expander) == 0

    monkeypatch.setenv("REMY_DEBUG", "1")
    at = run_app()
    assert len(at.sidebar.expander) == 1


# --- GitHub subtitle: the window with the most PRs per day ---

SNAPSHOT_ROWS = [
    {"as_of_date": "2026-12-05", "lookback_days": 7, "total_commits": 36, "total_pull_requests": 15},
    {"as_of_date": "2026-12-05", "lookback_days": 30, "total_commits": 79, "total_pull_requests": 31},
    {"as_of_date": "2026-12-05", "lookback_days": 90, "total_commits": 266, "total_pull_requests": 120},
    {"as_of_date": "2026-12-05", "lookback_days": 365, "total_commits": 902, "total_pull_requests": 434},
]


def test_best_pr_window_picks_highest_per_day_rate():
    assert best_pr_window(SNAPSHOT_ROWS)["lookback_days"] == 7  # 15/7 beats 120/90 and 434/365
    assert best_pr_window([]) is None


def test_github_blurb_reads_snapshot(monkeypatch):
    monkeypatch.setenv("GITHUB_STATS_BUCKET", "test-bucket")
    with patch("src.stats_provider.CachedGitHubStats") as cls:
        cls.return_value.get_user_stats.side_effect = lambda lookback_days: next(
            r for r in SNAPSHOT_ROWS if r["lookback_days"] == lookback_days
        )
        assert github_activity_blurb() == "15 PRs in the last 7 days"


def test_github_blurb_falls_back_when_stats_unavailable(monkeypatch):
    monkeypatch.setenv("GITHUB_STATS_BUCKET", "test-bucket")
    with patch("src.stats_provider.CachedGitHubStats") as cls:
        cls.return_value.get_user_stats.side_effect = RuntimeError("snapshot missing")
        assert github_activity_blurb() == "live"


def test_github_topic_label_uses_live_blurb(mock_respond, monkeypatch):
    monkeypatch.setenv("GITHUB_STATS_BUCKET", "test-bucket")
    with patch("src.stats_provider.CachedGitHubStats") as cls:
        cls.return_value.get_user_stats.side_effect = lambda lookback_days: next(
            r for r in SNAPSHOT_ROWS if r["lookback_days"] == lookback_days
        )
        at = run_app()
    github = [b for b in topic_buttons(at) if "GitHub" in b.label][0]
    assert "15 PRs in the last 7 days" in github.label


# --- Guardrails in the UI ---

def _full_history():
    history = []
    for i in range(guardrails.MAX_USER_TURNS):
        history += [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "a"}]
    return history


def test_turn_cap_disables_input_and_blocks_model(mock_respond):
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["messages"] = _full_history()
    at.session_state["thread_id"] = "t"
    at.run()
    assert not at.exception
    assert at.chat_input[0].disabled is True
    assert "new chat" in at.chat_input[0].placeholder.lower()

    # A topic click still routes through handle_user_turn and must be refused.
    at.sidebar.button(key=TOPICS[0].key).click().run()
    assert not at.exception
    mock_respond.assert_not_called()
    assert len(at.session_state["messages"]) == 2 * guardrails.MAX_USER_TURNS
    assert any("limit" in w.value for w in at.warning)


def test_chat_input_enforces_max_chars(mock_respond):
    at = run_app()
    assert at.chat_input[0].max_chars == guardrails.MAX_MESSAGE_CHARS


def test_rate_limit_blocks_without_touching_history(mock_respond):
    streamlit_app.rate_limiter.clear()
    with patch.object(guardrails.RateLimiter, "allow", return_value=False):
        at = run_app()
        at.chat_input[0].set_value("Hello").run()
    assert not at.exception
    mock_respond.assert_not_called()
    assert at.session_state["messages"] == []
    assert any("faster" in w.value for w in at.warning)
