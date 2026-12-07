"""LangSmith tracing for Remy.

One trace per chat turn, shaped for the eval loop (look at traces, open-code
failure modes, build judges):

    remy_turn (chain)                 inputs: question + full history
    ├── anthropic.messages (llm)      the Claude call(s), with token usage
    ├── github_user_stats (tool)      any tool round-trips
    └── anthropic.messages (llm)

    outputs: answer, tool_calls, model_calls, stop_reason, fallback
    metadata: thread_id, turn_index, surface, model, is_local_testing,
              system_prompt_sha256, system_prompt_chars

Tracing is switched on by LANGSMITH_TRACING=true (plus LANGSMITH_API_KEY and
LANGSMITH_PROJECT) and is a no-op otherwise. It never affects the answer: the
SDK posts runs from a background thread and swallows its own failures.

The system prompt (persona + entire vault) would otherwise be copied into
every LLM run, so by default it is replaced with a sha256 fingerprint. Set
REMY_TRACE_SYSTEM_PROMPT=1 to keep the full text in traces.
"""

import hashlib
import logging
import os
from functools import lru_cache

from langsmith import Client
from langsmith import utils as ls_utils
from langsmith.wrappers import wrap_anthropic

logger = logging.getLogger(__name__)

TURN_RUN_NAME = "remy_turn"
LLM_RUN_NAME = "anthropic.messages"
SYSTEM_PROMPT_PLACEHOLDER = "<system prompt omitted: sha256={sha} chars={chars}>"


def tracing_enabled() -> bool:
    """True when LangSmith will record runs (env var or an active tracing_context)."""
    return bool(ls_utils.tracing_is_enabled())


def is_local_testing() -> bool:
    """IS_LOCAL_TESTING=true marks traces from a dev machine so evals can filter them."""
    return os.getenv("IS_LOCAL_TESTING", "").strip().lower() in {"1", "true", "yes"}


def prompt_fingerprint(text: str) -> dict:
    """Stable identifier for a system prompt version, for grouping traces by prompt."""
    return {
        "system_prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "system_prompt_chars": len(text),
    }


def _trace_full_system_prompt() -> bool:
    return os.getenv("REMY_TRACE_SYSTEM_PROMPT", "").strip() == "1"


def _text_of(content) -> str:
    """Flatten Anthropic message content (str or list of text blocks) to text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n\n".join(
            block.get("text", "") for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)


def redact_system_prompt(inputs: dict) -> dict:
    """LangSmith hide_inputs hook: swap the system message for its fingerprint.

    The Anthropic wrapper records `system` as a leading {"role": "system"}
    message. Everything else (history, tools, params) is left untouched.
    """
    messages = inputs.get("messages")
    if not isinstance(messages, list) or not messages:
        return inputs
    first = messages[0]
    if not isinstance(first, dict) or first.get("role") != "system":
        return inputs
    fp = prompt_fingerprint(_text_of(first.get("content")))
    placeholder = SYSTEM_PROMPT_PLACEHOLDER.format(
        sha=fp["system_prompt_sha256"], chars=fp["system_prompt_chars"]
    )
    redacted_first = {**first, "content": placeholder}
    return {**inputs, "messages": [redacted_first, *messages[1:]]}


@lru_cache(maxsize=1)
def get_client() -> Client:
    """Process-wide LangSmith client. Reads LANGSMITH_* from the environment."""
    hide = None if _trace_full_system_prompt() else redact_system_prompt
    return Client(hide_inputs=hide)


def tracing_extra() -> dict:
    """Per-call `langsmith_extra` entries shared by every traced function.

    The client is attached only when runs will actually be sent, so unit tests
    and `tracing_context(enabled="local")` never touch the network.
    """
    return {"client": get_client()} if ls_utils.tracing_is_enabled() is True else {}


def wrap_client(client):
    """Make an Anthropic client emit an LLM run per messages.create call."""
    if not tracing_enabled():
        return client
    return wrap_anthropic(client, chat_name=LLM_RUN_NAME, tracing_extra=tracing_extra())
