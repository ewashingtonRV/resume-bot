"""LangSmith tracing: one remy_turn run per chat turn, shaped for evals.

Runs are built with tracing_context(enabled="local") under a test-owned root
run, so the full tree can be inspected without any network. The Anthropic
client is mocked with real anthropic.types objects because the LangSmith
wrapper serialises the response.
"""

from unittest.mock import MagicMock, patch

import pytest
from anthropic.types import Message, TextBlock, ToolUseBlock, Usage
from langsmith.run_helpers import tracing_context
from langsmith.run_trees import RunTree

from src import tracing
from src.chat import FALLBACK_MESSAGE, respond
from src.tracing import (
    LLM_RUN_NAME,
    SYSTEM_PROMPT_PLACEHOLDER,
    TURN_RUN_NAME,
    prompt_fingerprint,
    redact_system_prompt,
    wrap_client,
)

SYSTEM_PROMPT = "You are Remy.\n\n===== vault/index.md =====\n..."


def _message(content, stop_reason="end_turn"):
    return Message(
        id="msg_1", type="message", role="assistant", model="claude-test",
        content=content, stop_reason=stop_reason, stop_sequence=None,
        usage=Usage(input_tokens=10, output_tokens=3),
    )


def _text(text):
    return TextBlock(type="text", text=text)


def _tool_use(block_id, name, arguments):
    return ToolUseBlock(type="tool_use", id=block_id, name=name, input=arguments)


@pytest.fixture
def mock_anthropic():
    with patch("src.chat.Anthropic") as mock_cls:
        yield mock_cls.return_value


@pytest.fixture
def mock_github():
    with patch("src.chat.CachedGitHubStats") as mock_cls:
        yield mock_cls


@pytest.fixture
def fixed_system_prompt():
    with patch("src.chat.get_system_prompt", return_value=SYSTEM_PROMPT):
        yield


def traced_respond(*args, **kwargs) -> RunTree:
    """Call respond() inside a local-only trace; return the remy_turn run."""
    root = RunTree(name="test_root", run_type="chain", inputs={}, ls_client=MagicMock())
    with tracing_context(enabled="local", parent=root, client=root.ls_client):
        respond(*args, **kwargs)
    (turn,) = root.child_runs
    return turn


# --- Switches ---

def test_disabled_by_default_in_tests_and_client_left_unwrapped():
    assert tracing.tracing_enabled() is False
    client = object()
    assert wrap_client(client) is client


def test_wraps_client_when_tracing_is_on():
    client = MagicMock()
    with patch("src.tracing.wrap_anthropic", return_value="wrapped") as wrap:
        with tracing_context(enabled="local"):
            assert wrap_client(client) == "wrapped"
    assert wrap.call_args.kwargs["chat_name"] == LLM_RUN_NAME


def test_is_local_testing_parses_env(monkeypatch):
    monkeypatch.setenv("IS_LOCAL_TESTING", "True")
    assert tracing.is_local_testing() is True
    monkeypatch.delenv("IS_LOCAL_TESTING")
    assert tracing.is_local_testing() is False


# --- System prompt redaction ---

def test_redact_system_prompt_replaces_only_the_system_message():
    inputs = {
        "model": "claude-test",
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT,
                                             "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": "Tell me about RaaS"},
        ],
    }
    out = redact_system_prompt(inputs)
    fp = prompt_fingerprint(SYSTEM_PROMPT)
    assert out["messages"][0]["content"] == SYSTEM_PROMPT_PLACEHOLDER.format(
        sha=fp["system_prompt_sha256"], chars=fp["system_prompt_chars"]
    )
    assert out["messages"][1] == inputs["messages"][1]
    assert out["model"] == "claude-test"
    # Input is not mutated: the same dict is still sent to Anthropic.
    assert inputs["messages"][0]["content"][0]["text"] == SYSTEM_PROMPT


def test_redact_system_prompt_handles_plain_string_and_no_system():
    out = redact_system_prompt({"messages": [{"role": "system", "content": "abc"}]})
    assert "sha256=" in out["messages"][0]["content"] and "chars=3" in out["messages"][0]["content"]

    untouched = {"messages": [{"role": "user", "content": "hi"}]}
    assert redact_system_prompt(untouched) == untouched
    assert redact_system_prompt({"foo": 1}) == {"foo": 1}


# --- Turn trace shape ---

def test_turn_run_records_question_answer_and_metadata(
    mock_anthropic, fixed_system_prompt, monkeypatch
):
    # The apps load .env on import; pin what the metadata reads from the env.
    monkeypatch.delenv("IS_LOCAL_TESTING", raising=False)
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    mock_anthropic.messages.create.return_value = _message([_text("Eric built RaaS.")])
    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "Tell me about RaaS"},
    ]

    turn = traced_respond(
        history, api_key="sk-ant-secret", thread_id="thread-1", metadata={"surface": "streamlit"}
    )

    assert turn.name == TURN_RUN_NAME and turn.run_type == "chain"
    assert turn.inputs == {"question": "Tell me about RaaS", "messages": history}
    assert "api_key" not in turn.inputs and "sk-ant-secret" not in str(turn.inputs)
    assert turn.outputs == {
        "answer": "Eric built RaaS.",
        "tool_calls": [],
        "model_calls": 1,
        "stop_reason": "end_turn",
        "fallback": False,
        "wiki_links_removed": 0,
    }
    md = turn.metadata
    assert md["thread_id"] == md["session_id"] == "thread-1"
    assert md["surface"] == "streamlit"
    assert md["turn_index"] == 2
    assert md["model"] == "claude-opus-4-8"
    assert md["is_local_testing"] is False
    assert md["system_prompt_sha256"] == prompt_fingerprint(SYSTEM_PROMPT)["system_prompt_sha256"]
    assert md["system_prompt_chars"] == len(SYSTEM_PROMPT)
    assert turn.tags == ["remy", "streamlit"]
    assert turn.error is None


def test_llm_child_run_has_usage_and_system_prompt(mock_anthropic, fixed_system_prompt):
    mock_anthropic.messages.create.return_value = _message([_text("ok")])

    turn = traced_respond([{"role": "user", "content": "hi"}])

    (llm,) = [c for c in turn.child_runs if c.run_type == "llm"]
    assert llm.name == LLM_RUN_NAME
    # The wrapper records `system` as a leading system message; the client's
    # hide_inputs hook (redact_system_prompt) trims it at send time.
    assert llm.inputs["messages"][0]["role"] == "system"
    assert llm.inputs["messages"][1] == {"role": "user", "content": "hi"}
    assert llm.outputs["usage_metadata"]["total_tokens"] == 13


def test_tool_round_trip_is_traced_as_tool_runs(mock_anthropic, mock_github, fixed_system_prompt):
    mock_anthropic.messages.create.side_effect = [
        _message([_tool_use("toolu_1", "github_user_stats", {"lookback_days": 30})], "tool_use"),
        _message([_text("12 commits in the last 30 days.")]),
    ]
    mock_github.return_value.get_user_stats.return_value = {"total_commits": 12}

    turn = traced_respond([{"role": "user", "content": "GitHub activity?"}])

    assert turn.outputs["answer"] == "12 commits in the last 30 days."
    assert turn.outputs["model_calls"] == 2
    assert turn.outputs["tool_calls"] == [
        {"name": "github_user_stats", "input": {"lookback_days": 30}, "is_error": False}
    ]
    kinds = [(c.name, c.run_type) for c in turn.child_runs]
    assert kinds == [
        (LLM_RUN_NAME, "llm"),
        ("github_user_stats", "tool"),
        (LLM_RUN_NAME, "llm"),
    ]
    tool_run = turn.child_runs[1]
    assert tool_run.inputs == {"name": "github_user_stats", "arguments": {"lookback_days": 30}}
    assert tool_run.outputs == {"content": '{"total_commits": 12}', "is_error": False}


def test_tool_failure_is_visible_in_trace(mock_anthropic, mock_github, fixed_system_prompt):
    mock_anthropic.messages.create.side_effect = [
        _message([_tool_use("toolu_2", "github_user_stats", {})], "tool_use"),
        _message([_text("Stats are unavailable right now.")]),
    ]
    mock_github.side_effect = ValueError("GITHUB_STATS_BUCKET not set")

    turn = traced_respond([{"role": "user", "content": "GitHub stats?"}])

    assert turn.outputs["tool_calls"][0]["is_error"] is True
    tool_run = turn.child_runs[1]
    assert tool_run.outputs["is_error"] is True
    assert "GITHUB_STATS_BUCKET" in tool_run.outputs["content"]


def test_api_failure_marks_run_as_error_and_still_falls_back(mock_anthropic, fixed_system_prompt):
    mock_anthropic.messages.create.side_effect = RuntimeError("api down")

    root = RunTree(name="test_root", run_type="chain", inputs={}, ls_client=MagicMock())
    with tracing_context(enabled="local", parent=root, client=root.ls_client):
        answer = respond([{"role": "user", "content": "hi"}])

    assert answer == FALLBACK_MESSAGE
    (turn,) = root.child_runs
    assert turn.error and "api down" in turn.error
    assert not (turn.outputs or {}).get("answer")


def test_empty_model_answer_is_flagged_as_fallback(mock_anthropic, fixed_system_prompt):
    mock_anthropic.messages.create.return_value = _message([])

    turn = traced_respond([{"role": "user", "content": "hi"}])

    assert turn.outputs["answer"] == FALLBACK_MESSAGE
    assert turn.outputs["fallback"] is True
