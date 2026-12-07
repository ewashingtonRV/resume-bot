"""Single-call chat interface for Remy.

Builds one system prompt (persona + full vault wiki) and answers each user
turn with a single Claude (Anthropic) message, plus an optional tool
round-trip for GitHub stats questions.
"""

import json
import logging
import os
import re
from functools import lru_cache

from anthropic import Anthropic
from langsmith import traceable

from src import tracing
from src.content_store import get_soul, get_vault_pages, reload_content
from src.stats_provider import CachedGitHubStats

# Order in which vault directories are appended after index.md and the
# top-level eric-washington.md page.
VAULT_DIR_ORDER = ["projects", "skills", "tools", "outcomes", "qa", "reading"]
VAULT_TOP_PAGES = ["vault/index.md", "vault/eric-washington.md"]

# Never sent to the model: immutable raw sources, the append-only log, and
# pages that exist only for the maintainer (open-gap checklists).
EXCLUDED_DIRS = {"sources"}
EXCLUDED_FILES = {"log.md"}
EXCLUDED_KEYS = {"vault/qa/automango-gap-report.md"}

DEFAULT_MODEL = "claude-opus-4-8"
MAX_TOKENS = 16000
MAX_TOOL_ITERATIONS = 3

FALLBACK_MESSAGE = (
    "Hm, I hit a snag reaching my brain (the model API) just now. "
    "Give it another shot in a moment — or reach out to Eric Washington directly."
)


def _is_allowed(key: str) -> bool:
    """Guardrail: vault/sources/, vault/log.md and maintainer-only pages never reach the model."""
    if key in EXCLUDED_KEYS:
        return False
    parts = key.split("/")
    return parts[-1] not in EXCLUDED_FILES and EXCLUDED_DIRS.isdisjoint(parts[1:-1])


def list_vault_files() -> list[str]:
    """Return the vault page keys included in the prompt, in prompt order.

    Keys look like 'vault/projects/raas.md' whether the content came from
    S3 or local disk. Only top-level pages and flat files directly inside
    VAULT_DIR_ORDER directories are included (no nested subfolders).
    """
    pages = get_vault_pages()
    keys = [k for k in VAULT_TOP_PAGES if k in pages]
    for dir_name in VAULT_DIR_ORDER:
        dir_prefix = f"vault/{dir_name}/"
        keys.extend(sorted(
            k for k in pages
            if k.startswith(dir_prefix) and "/" not in k[len(dir_prefix):]
        ))
    return [k for k in keys if _is_allowed(k)]


# Maintainer-only text that must not reach the model. TODO(gap) lines are
# open items for Eric; "(present these honestly)"-style asides are editorial
# directives that the model otherwise mirrors as volunteered caveats.
MAINTAINER_LINE_RE = re.compile(r"^.*TODO\(gap\).*\n?", re.MULTILINE)
EDITORIAL_ASIDE_RE = re.compile(
    r"\s*\((?:present these honestly|present this honestly|don't embellish|do not embellish|cite the resume as the source[^)]*)\)",
    re.IGNORECASE,
)


def prompt_page_text(text: str) -> str:
    """The page as the model sees it: no open-gap markers or editorial asides."""
    text = MAINTAINER_LINE_RE.sub("", text)
    text = EDITORIAL_ASIDE_RE.sub("", text)
    return text.strip()


def build_system_prompt() -> str:
    """Assemble the full system prompt: persona (soul.md) + entire vault wiki.

    Deterministic output (stable file order) so the prompt is a constant
    prefix and provider-side prompt caching applies. Swappable: replace this
    function to move from full-context stuffing to retrieval later.
    """
    pages = get_vault_pages()
    sections = [get_soul()]
    sections.append(
        "\n---\n\nBelow is Eric Washington's full knowledge base (the vault wiki). "
        "Each page is preceded by a header with its vault path so you know "
        "which page a fact comes from. The paths and the [[wiki links]] inside "
        "pages are internal plumbing: never write them in an answer. Refer to "
        "projects, tools and outcomes by their plain names. Sections marked "
        "\"Flags\", \"Caveats\" or \"Provenance\" are maintainer notes: use them "
        "to answer precisely when asked about evidence, never as material to "
        "volunteer."
    )
    sections.extend(
        f"===== {key} =====\n{prompt_page_text(pages[key])}" for key in list_vault_files()
    )
    return "\n\n".join(sections)


@lru_cache(maxsize=1)
def get_system_prompt() -> str:
    """Cached system prompt. Call rebuild_system_prompt() to refresh."""
    return build_system_prompt()


def rebuild_system_prompt() -> str:
    """Re-read content (S3 or disk) and rebuild the cached system prompt."""
    reload_content()
    get_system_prompt.cache_clear()
    _page_titles.cache_clear()
    return get_system_prompt()


GITHUB_CATEGORIES = [
    "automango", "raas", "medical taxonomy", "end-of-section-links",
    "recommendation models", "smart links", "article tagging",
]

# Precomputed snapshot windows — must match the --windows used when running
# scripts/collect_github_stats.py.
GITHUB_LOOKBACK_WINDOWS = [7, 30, 90, 365]

TOOL_DEFINITIONS = [
    {
        "name": "github_user_stats",
        "description": (
            "Retrieves Eric Washington's overall GitHub statistics (commits, "
            "pull requests) across his tracked project repos for a time period. "
            "Call this when the user asks about Eric's overall coding or "
            "GitHub activity. Stats come from a periodically refreshed "
            "snapshot; the result includes an as_of_date. Always tell the "
            "user the lookback period and the as-of date the stats cover."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "lookback_days": {
                    "type": "integer",
                    "enum": GITHUB_LOOKBACK_WINDOWS,
                    "description": "Days to look back. Only these precomputed windows exist. Defaults to 365.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "github_repo_stats",
        "description": (
            "Retrieves Eric Washington's GitHub statistics (commits, pull "
            "requests, code changes) for the repositories of a specific "
            "project category. Call this when the user asks about Eric's "
            "coding activity on a specific project. Stats come from a "
            "periodically refreshed snapshot; the result includes an "
            "as_of_date. Always tell the user the lookback period and the "
            "as-of date the stats cover. A repo_name containing a slash "
            "(e.g. automango/services/rfi-assistant) is a view into one "
            "folder of that monorepo; its numbers are a subset of the "
            "parent repo's row, not additional activity."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "intent_category_name": {
                    "type": "string",
                    "description": "Project category to get repo stats for.",
                    "enum": GITHUB_CATEGORIES,
                },
                "lookback_days": {
                    "type": "integer",
                    "enum": GITHUB_LOOKBACK_WINDOWS,
                    "description": "Days to look back. Only these precomputed windows exist. Defaults to 365.",
                },
            },
            "required": ["intent_category_name"],
        },
    },
]


@traceable(
    run_type="tool",
    process_outputs=lambda out: {"content": out[0], "is_error": out[1]},
)
def _execute_tool(name: str, arguments: dict) -> tuple[str, bool]:
    """Run one GitHub stats tool; return (result_text, is_error).

    Failures are reported as text (not raised) so the model can respond
    gracefully. Traced as a tool run named after the tool (see respond).
    """
    try:
        stats = CachedGitHubStats()  # lazy: raises here if GITHUB_STATS_BUCKET is missing
        if name == "github_user_stats":
            result = stats.get_user_stats(**arguments)
        elif name == "github_repo_stats":
            result = stats.get_repo_stats(**arguments)
        else:
            return f"Error: unknown tool '{name}'.", True
        return json.dumps(result), False
    except Exception as e:
        logging.error(f"Tool {name} failed: {e}")
        return (
            f"Error: the {name} tool failed ({e}). "
            "Let the user know the stats are unavailable right now.",
            True,
        )


def _extract_text(response) -> str:
    return "\n\n".join(
        block.text for block in response.content if block.type == "text"
    ).strip()


# [[dir/slug]] or [[dir/slug|Alias]], optionally wrapped as a parenthetical
# citation such as " ([[outcomes/sdapi-lift]])".
WIKI_LINK_RE = re.compile(r"\[\[([^\]|]+?)(?:\|([^\]]+?))?\]\]")
WIKI_CITATION_RE = re.compile(r"\s*\(\s*" + WIKI_LINK_RE.pattern + r"\s*\)")
MAX_INLINE_TITLE_CHARS = 40


@lru_cache(maxsize=1)
def _page_titles() -> dict[str, str]:
    """vault slug ('projects/raas') -> the page's H1, for rendering bare links."""
    titles = {}
    for key, text in get_vault_pages().items():
        match = re.search(r"^# (.+)$", text, flags=re.MULTILINE)
        if match:
            slug = key.removeprefix("vault/").removesuffix(".md")
            titles[slug] = match.group(1).strip()
    return titles


def _link_display(target: str, alias: str | None, followed_by_paren: bool = False) -> str:
    if alias:
        return alias.strip()
    slug = target.strip()
    title = _page_titles().get(slug)
    if title and len(title) <= MAX_INLINE_TITLE_CHARS:
        if followed_by_paren:
            # "[[projects/decision-api]] (S-DAPI)" would otherwise render as
            # "Supervised Decision API (S-DAPI) (S-DAPI)".
            title = re.sub(r"\s*\([^()]*\)$", "", title)
        return title
    return slug.rsplit("/", 1)[-1].replace("-", " ")


def _render_link(match: re.Match) -> str:
    rest = match.string[match.end():]
    return _link_display(match.group(1), match.group(2), followed_by_paren=rest.lstrip().startswith("("))


def strip_wiki_links(text: str) -> tuple[str, int]:
    """Remove vault wiki-link syntax from an answer; return (clean_text, count).

    Parenthetical citations like "(…) ([[outcomes/x]])" are dropped entirely;
    aliased links keep their alias; bare links become the page title (or the
    slug as words when the title is long or unknown). The model is told not
    to emit these, but this guarantees a reader never sees the plumbing.
    """
    count = len(WIKI_LINK_RE.findall(text))
    if not count:
        return text, 0
    text = WIKI_CITATION_RE.sub("", text)
    text = WIKI_LINK_RE.sub(_render_link, text)
    return text, count


def _describe_key(key: str | None) -> str:
    """Masked summary of the API key for auth-failure logs (never the key itself)."""
    if not key:
        return "unset"
    flags = []
    if key != key.strip():
        flags.append("has-surrounding-whitespace")
    if key[0] in "\"'" or key[-1] in "\"'":
        flags.append("has-quotes")
    if key.lstrip().startswith("{"):
        flags.append("looks-like-json")
    summary = f"len={len(key)} ends=...{key[-4:]}"
    return summary + (" " + ",".join(flags) if flags else "")


def _last_user_text(messages: list[dict]) -> str | None:
    for message in reversed(messages):
        if message.get("role") == "user" and isinstance(message.get("content"), str):
            return message["content"]
    return None


def _turn_inputs(inputs: dict) -> dict:
    """What the remy_turn trace records as inputs. Never the API key."""
    messages = inputs.get("messages", [])
    return {"question": _last_user_text(messages), "messages": messages}


@traceable(name=tracing.TURN_RUN_NAME, run_type="chain", process_inputs=_turn_inputs)
def _run_turn(messages: list[dict], *, model: str, api_key: str | None) -> dict:
    """One chat turn: Claude call(s) plus the tool loop. Raises on API failure.

    Returns a dict so the trace carries more than the answer text:
    which tools ran, how many model calls it took, and whether the
    fallback message was used.
    """
    client = tracing.wrap_client(Anthropic(api_key=api_key))
    # Static system prompt with a cache breakpoint so Anthropic's prompt
    # caching serves the persona + vault prefix at ~0.1x cost.
    system = [{
        "type": "text",
        "text": get_system_prompt(),
        "cache_control": {"type": "ephemeral"},
    }]
    request_messages = list(messages)
    tool_calls: list[dict] = []

    for iteration in range(MAX_TOOL_ITERATIONS + 1):
        # Last pass: forbid tools so the model must produce a text answer.
        tool_choice = (
            {"type": "none"} if iteration == MAX_TOOL_ITERATIONS else {"type": "auto"}
        )
        response = client.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            thinking={"type": "adaptive"},
            system=system,
            messages=request_messages,
            tools=TOOL_DEFINITIONS,
            tool_choice=tool_choice,
        )

        tool_uses = [b for b in response.content if b.type == "tool_use"]
        if response.stop_reason != "tool_use" or not tool_uses:
            text, links_removed = strip_wiki_links(_extract_text(response))
            return {
                "answer": text or FALLBACK_MESSAGE,
                "tool_calls": tool_calls,
                "model_calls": iteration + 1,
                "stop_reason": response.stop_reason,
                "fallback": not text,
                # The raw model text stays on the LLM child run; this counts
                # how often the model ignored the no-wiki-links instruction.
                "wiki_links_removed": links_removed,
            }

        # Echo the assistant turn (thinking + tool_use blocks) unchanged,
        # then answer every tool call in a single user message.
        request_messages.append({"role": "assistant", "content": response.content})
        tool_results = []
        for tool_use in tool_uses:
            arguments = dict(tool_use.input)
            content, is_error = _execute_tool(
                tool_use.name, arguments, langsmith_extra={"name": tool_use.name}
            )
            tool_calls.append({"name": tool_use.name, "input": arguments, "is_error": is_error})
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_use.id,
                "content": content,
                "is_error": is_error,
            })
        request_messages.append({"role": "user", "content": tool_results})

    return {
        "answer": FALLBACK_MESSAGE,
        "tool_calls": tool_calls,
        "model_calls": MAX_TOOL_ITERATIONS + 1,
        "stop_reason": "max_tool_iterations",
        "fallback": True,
        "wiki_links_removed": 0,
    }


def _turn_trace_extra(
    messages: list[dict], *, model: str, thread_id: str | None, metadata: dict | None
) -> dict:
    """`langsmith_extra` for the remy_turn run: metadata, tags, client."""
    run_metadata = {
        "model": model,
        "is_local_testing": tracing.is_local_testing(),
        "turn_index": sum(1 for m in messages if m.get("role") == "user"),
        **tracing.prompt_fingerprint(get_system_prompt()),
        **(metadata or {}),
    }
    if thread_id:
        # LangSmith's Threads view groups runs on thread_id/session_id.
        run_metadata["thread_id"] = thread_id
        run_metadata["session_id"] = thread_id
    tags = ["remy"]
    if run_metadata.get("surface"):
        tags.append(str(run_metadata["surface"]))
    return {"metadata": run_metadata, "tags": tags, **tracing.tracing_extra()}


def respond(
    messages: list[dict],
    api_key: str | None = None,
    thread_id: str | None = None,
    metadata: dict | None = None,
) -> str:
    """Answer the conversation with one model call plus an optional tool loop.

    Args:
        messages: full chat history as {"role", "content"} dicts.
        api_key: runtime Anthropic key; falls back to ANTHROPIC_API_KEY env var.
        thread_id: conversation id; groups this turn's trace with earlier turns.
        metadata: extra trace metadata, e.g. {"surface": "streamlit"}.
    """
    model = os.getenv("ANTHROPIC_MODEL", DEFAULT_MODEL)
    resolved_key = api_key or os.getenv("ANTHROPIC_API_KEY")
    try:
        result = _run_turn(
            messages,
            model=model,
            api_key=resolved_key,
            langsmith_extra=_turn_trace_extra(
                messages, model=model, thread_id=thread_id, metadata=metadata
            ),
        )
        return result["answer"]
    except Exception as e:
        logging.error(
            f"Anthropic call failed: {e} (model={model}, key={_describe_key(resolved_key)})"
        )
        return FALLBACK_MESSAGE
