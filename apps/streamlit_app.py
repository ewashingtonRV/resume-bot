"""Streamlit chat UI for Remy, Eric Washington's résumé assistant.

Layout ("profile + chat"): the sidebar is Eric's profile card with a résumé
download, LinkedIn, and topic buttons that seed the chat; the main area is a
slim header plus the conversation. Theme lives in .streamlit/config.toml.
"""

import logging
import os
import re
import time
import uuid
from typing import Callable, NamedTuple

import streamlit as st
from dotenv import load_dotenv

# Local dev: pick up ANTHROPIC_* and LANGSMITH_* from .env. No-op in the
# container, which has no .env and gets its config from the task definition.
load_dotenv()

from src import guardrails, stats_provider
from src.chat import GITHUB_LOOKBACK_WINDOWS, get_system_prompt, respond
from src.content_store import get_resume, get_resume_pdf

# Configure logging
logging.basicConfig(level=logging.INFO)


# --------------------------------------------------------------------------
# Profile content and styling constants.
# Hardcoded on purpose: the deployed image has no vault on disk, and these
# facts change rarely. Metrics mirror vault/index.md outcomes.
# --------------------------------------------------------------------------

NAVY = "#1B2A4A"
TEXT = "#1A1D23"
MUTED = "#6B7280"
BORDER = "#E5E7EB"

PROFILE = {
    "name": "Eric Washington",
    "initials": "EW",
    "title": "Director of Data Science",
    "company": "RVO Health",
    "location": "Durham, North Carolina",
    "summary": (
        "Leads a Forward Deployed Engineering team automating internal "
        "operations, and owns the company's ML models while still writing "
        "production code."
    ),
}
LINKEDIN_URL = "https://www.linkedin.com/in/eric-washington-111a935a/"


class Topic(NamedTuple):
    label: str
    metric: str
    question: str
    metric_fn: Callable[[], str] | None = None  # live subtitle; `metric` is the fallback

    @property
    def key(self) -> str:
        """Widget key; also becomes a `st-key-topic-<slug>` CSS class."""
        slug = re.sub(r"[^a-z0-9]+", "-", self.label.lower()).strip("-")
        return f"topic-{slug}"


TOPICS = [
    Topic(
        "Forward Deployed Engineering",
        "RFPs: fully manual process → 2/3 automated",
        "Tell me about the Forward Deployed Engineering team Eric leads. How did they take the sales RFP process from fully manual to mostly automated, and how did the people needed per RFP change?",
    ),
    Topic(
        "Article recommendations",
        "two-tower model optimized for monetization",
        "How does the Read Next recommendation system work, and how does the two-tower model that's served in pure NumPy fit in?",
    ),
    Topic(
        "End-of-section links",
        "clinical tagging of every section",
        "How does the end-of-section linking service tag each Healthline section clinically, and how does that tagging drive the links it picks?",
    ),
    Topic(
        "Decision API (S-DAPI)",
        "+36% CTR, +50% RPV on Healthline",
        "How does S-DAPI's bandit-plus-model approach work, and what did the Healthline tests show?",
    ),
    Topic(
        "Recent GitHub activity",
        "live",
        "What has Eric been working on in GitHub over the last 30 days?",
        metric_fn=lambda: github_activity_blurb(),
    ),
    Topic(
        "What Eric's been reading",
        "favorites and current read",
        "What has Eric been reading lately, and does he have any favorites?",
    ),
]

def best_pr_window(rows: list[dict]) -> dict | None:
    """The lookback window with the most pull requests per day."""
    usable = [r for r in rows if int(r.get("lookback_days", 0)) > 0]
    if not usable:
        return None
    return max(usable, key=lambda r: int(r["total_pull_requests"]) / int(r["lookback_days"]))


def _github_user_rows() -> list[dict]:
    """All user-stats windows from the snapshot (S3 in prod, data/github_stats/ locally)."""
    try:
        stats = stats_provider.CachedGitHubStats()
    except ValueError:  # no snapshot anywhere
        return []
    return [stats.get_user_stats(lookback_days=d) for d in GITHUB_LOOKBACK_WINDOWS]


def github_activity_blurb(fallback: str = "live") -> str:
    """Sidebar subtitle like '15 PRs in the last 7 days'; `fallback` if stats are unavailable."""
    try:
        best = best_pr_window(_github_user_rows())
    except Exception as e:  # never let a stats hiccup break the sidebar
        logging.warning(f"GitHub blurb unavailable: {e}")
        return fallback
    if not best:
        return fallback
    prs, days = int(best["total_pull_requests"]), int(best["lookback_days"])
    return f"{prs} PRs in the last {days} days"


GREETING = (
    "Hi, I'm Remy, Eric's résumé assistant. Ask me about anything he's "
    "built, the stack behind it, or the results it moved. The topics in the "
    "side panel are good places to start."
)
FOOTER_NOTE = (
    "Remy answers from Eric's knowledge base and can look up his recent "
    "GitHub activity. It won't speculate beyond what's documented."
)


def _initials_svg(text: str, bg: str, fg: str = "#FFFFFF", size: int = 32) -> str:
    """Round initials badge as an inline SVG string (accepted by st.chat_message avatar)."""
    font_size = 15 if len(text) == 1 else 11
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 32 32">'
        f'<circle cx="16" cy="16" r="16" fill="{bg}"/>'
        f'<text x="16" y="16" dy="0.35em" text-anchor="middle" '
        f'font-family="Inter, Helvetica, Arial, sans-serif" font-size="{font_size}" '
        f'font-weight="600" fill="{fg}">{text}</text></svg>'
    )


REMY_AVATAR = _initials_svg("R", NAVY)
USER_AVATAR = _initials_svg("You", BORDER, fg=TEXT)

CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* Desktop only: a wider sidebar so the profile card and topic list breathe.
   On phones Streamlit turns the sidebar into a full-width drawer; forcing a
   width there leaves it half-open over the chat, so the rule is scoped. */
@media (min-width: 768px) {{
    section[data-testid="stSidebar"] {{
        width: 340px !important;
        min-width: 340px !important;
    }}
}}

/* Mobile Safari sizes 100vh to include the area behind its toolbars, so the
   bottom-pinned chat input can sit under the toolbar and never be seen.
   dvh tracks the visible viewport; on desktop it equals vh. */
@supports (height: 100dvh) {{
    .stApp,
    [data-testid="stAppViewContainer"] {{
        height: 100dvh !important;
    }}
}}

/* iOS only (-webkit-touch-callout exists on no other engine): Safari's
   bottom toolbar, and the in-app Safari view opened from Messages, overlay
   the last ~80px of the page even when dvh is honoured. Lift the pinned
   chat input above that band so it is always reachable. */
@supports (-webkit-touch-callout: none) {{
    @media (max-width: 767px) {{
        [data-testid="stBottom"] {{
            padding-bottom: calc(80px + env(safe-area-inset-bottom, 0px)) !important;
        }}
        [data-testid="stBottom"] > div {{
            background: inherit;
        }}
    }}
}}

/* Phones: the open drawer takes most of the screen so the topic cards read
   as a list, and the chat column runs edge to edge. */
@media (max-width: 767px) {{
    section[data-testid="stSidebar"][aria-expanded="true"] {{
        width: min(86vw, 360px) !important;
        min-width: min(86vw, 360px) !important;
    }}
    .block-container {{
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }}
    .remy-avatar-lg {{ width: 52px; height: 52px; border-radius: 26px; font-size: 18px; }}
    .remy-name {{ font-size: 1.2rem; }}
}}

/* Topic buttons read as a list: left-aligned label + muted metric.
   They are the only keyed (st-key-topic-*) buttons in the sidebar, and the
   only ones with a help tooltip wrapper. */
section[data-testid="stSidebar"] [class*="st-key-topic-"] button,
section[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] > button {{
    justify-content: flex-start !important;
    text-align: left !important;
}}
section[data-testid="stSidebar"] [class*="st-key-topic-"] button [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] [class*="st-key-topic-"] button p,
section[data-testid="stSidebar"] [data-testid="stTooltipHoverTarget"] > button p {{
    text-align: left !important;
    width: 100%;
}}
/* The :gray[] metric sits on its own line under the label. */
section[data-testid="stSidebar"] [class*="st-key-topic-"] button .stMarkdownColoredText {{
    display: block;
    margin-top: 0.1rem;
}}

.remy-eyebrow {{
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {MUTED};
    margin: 0.5rem 0 0.25rem;
}}
.remy-profile {{
    display: flex;
    flex-direction: column;
    gap: 0.75rem;
    margin-bottom: 0.25rem;
}}
.remy-avatar-lg {{
    width: 64px; height: 64px; border-radius: 32px;
    background: {NAVY}; color: #FFFFFF;
    display: flex; align-items: center; justify-content: center;
    font-size: 22px; font-weight: 600; letter-spacing: 0.02em;
}}
.remy-name {{ font-size: 1.35rem; font-weight: 700; letter-spacing: -0.01em; line-height: 1.25; }}
.remy-title {{ font-size: 0.9rem; color: #4B5563; }}
.remy-location {{ font-size: 0.82rem; color: {MUTED}; display: flex; align-items: center; gap: 0.35rem; }}

.remy-header {{ display: flex; align-items: center; gap: 0.75rem; }}
.remy-mark {{
    width: 36px; height: 36px; border-radius: 10px;
    background: #E8ECF3; color: {NAVY};
    display: flex; align-items: center; justify-content: center;
    font-weight: 700; font-size: 15px;
}}
.remy-header-name {{ font-size: 0.95rem; font-weight: 600; line-height: 1.2; }}
.remy-header-sub {{ font-size: 0.78rem; color: {MUTED}; }}
"""

PIN_ICON = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" aria-hidden="true"><path d="M12 22s7-6.5 7-12a7 7 0 1 0-14 0c0 5.5 7 12 7 12z"/>'
    '<circle cx="12" cy="10" r="2.5"/></svg>'
)


# --------------------------------------------------------------------------
# Chat plumbing (unchanged behavior).
# --------------------------------------------------------------------------

def response_generator(response):
    """Generator that yields chunks of text while preserving markdown formatting."""
    # Split by sentences or logical chunks instead of words to preserve formatting

    # Split by sentences but keep the delimiters
    sentences = re.split(r'(\n\n|\n|\.|\!|\?)', response)

    current_chunk = ""
    for part in sentences:
        current_chunk += part
        # Yield on sentence endings or line breaks
        if part in ['\n\n', '\n'] or (part in ['.', '!', '?'] and len(current_chunk.strip()) > 20):
            yield current_chunk
            current_chunk = ""
            time.sleep(0.1)  # Slower for better readability

    # Yield any remaining content
    if current_chunk.strip():
        yield current_chunk


def start_new_thread():
    """Reset the conversation and mint a new thread id for tracing."""
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid.uuid4())


@st.cache_resource
def rate_limiter() -> guardrails.RateLimiter:
    """One limiter per process; keyed by session so visitors don't share a budget."""
    return guardrails.RateLimiter()


def session_key() -> str:
    """Stable per-browser-session key for rate limiting (survives New chat)."""
    if "session_key" not in st.session_state:
        st.session_state.session_key = str(uuid.uuid4())
    return st.session_state.session_key


def guard_user_turn(text: str) -> str | None:
    """Return a notice if this turn must not reach the model, else None.

    Order matters: the turn cap is checked before the rate limiter so a
    capped conversation never consumes rate budget.
    """
    if guardrails.turn_limit_reached(st.session_state.messages):
        return guardrails.TURN_LIMIT_REACHED
    if guardrails.message_too_long(text):
        return guardrails.MESSAGE_TOO_LONG
    if not rate_limiter().allow(session_key()):
        return guardrails.RATE_LIMITED
    return None


def initialize_session_state():
    """Initialize session state variables."""
    if "messages" not in st.session_state or "thread_id" not in st.session_state:
        start_new_thread()


def get_response(question: str) -> str | None:
    """Get Remy's answer for the current conversation."""
    try:
        answer = respond(
            st.session_state.messages,
            api_key=st.session_state.get("anthropic_api_key"),
            thread_id=st.session_state.thread_id,
            metadata={"surface": "streamlit"},
        )
        st.session_state.messages.append({"role": "assistant", "content": answer})
        return answer
    except Exception as e:
        st.error(f"Error generating response: {str(e)}")
        logging.error(f"Response error: {str(e)}")
        return None


@st.cache_resource(show_spinner="Loading Remy's knowledge base...")
def load_knowledge_base() -> str:
    """Load persona + vault (from S3 when CONTENT_BUCKET is set) once per process."""
    return get_system_prompt()


# --------------------------------------------------------------------------
# UI pieces.
# --------------------------------------------------------------------------

def inject_css():
    st.html(f"<style>{CSS}</style>")


def _topic_label(topic: Topic) -> str:
    metric = topic.metric_fn() if topic.metric_fn else topic.metric
    return f"{topic.label}  :small[:gray[{metric}]]"


def _resume_download() -> tuple[bytes | str, str, str] | None:
    """(data, file name, mime) for the résumé: the PDF, falling back to the
    markdown when no PDF has been published. None if neither exists."""
    pdf = get_resume_pdf()
    if pdf:
        return pdf, "Eric_Washington_Resume.pdf", "application/pdf"
    text = get_resume()
    if text:
        return text, "Eric_Washington_Resume.md", "text/markdown"
    return None


def render_sidebar(resume: tuple[bytes | str, str, str] | None) -> str | None:
    """Eric's profile card. Returns the question of a clicked topic, else None."""
    chosen: str | None = None
    with st.sidebar:
        st.html(
            f'<div class="remy-profile">'
            f'<div class="remy-avatar-lg">{PROFILE["initials"]}</div>'
            f'<div>'
            f'<div class="remy-name">{PROFILE["name"]}</div>'
            f'<div class="remy-title">{PROFILE["title"]} · {PROFILE["company"]}</div>'
            f'<div class="remy-location">{PIN_ICON}<span>{PROFILE["location"]}</span></div>'
            f'</div></div>'
        )
        st.markdown(PROFILE["summary"])

        if resume:
            data, file_name, mime = resume
            st.download_button(
                label="Download résumé",
                data=data,
                file_name=file_name,
                mime=mime,
                type="primary",
                use_container_width=True,
                icon=":material/download:",
            )
        st.link_button(
            "LinkedIn",
            LINKEDIN_URL,
            use_container_width=True,
            icon=":material/open_in_new:",
        )

        st.html('<div class="remy-eyebrow">Ask Remy about</div>')
        for topic in TOPICS:
            if st.button(
                _topic_label(topic),
                key=topic.key,
                help=topic.question,
                use_container_width=True,
            ):
                chosen = topic.question

        st.caption(FOOTER_NOTE)

        if os.getenv("REMY_DEBUG") == "1":
            with st.expander("Debug"):
                st.text(f"Total messages: {len(st.session_state.messages)}")
                st.json(st.session_state.messages)
    return chosen


def render_header():
    """Slim header: Remy mark + name on the left, New chat on the right."""
    left, right = st.columns([3, 1], vertical_alignment="center")
    with left:
        st.html(
            '<div class="remy-header">'
            '<div class="remy-mark">R</div>'
            '<div><div class="remy-header-name">Remy</div>'
            '<div class="remy-header-sub">Eric\'s résumé assistant</div></div>'
            '</div>'
        )
    with right:
        if st.button(
            "New chat",
            key="new_chat",
            icon=":material/add_comment:",
            use_container_width=True,
        ):
            start_new_thread()


def display_chat_history(show_greeting: bool = True):
    """Display the existing chat history, or the greeting when empty."""
    if not st.session_state.messages:
        if show_greeting:
            with st.chat_message("assistant", avatar=REMY_AVATAR):
                st.markdown(GREETING)
        return
    for message in st.session_state.messages:
        avatar = REMY_AVATAR if message["role"] == "assistant" else USER_AVATAR
        with st.chat_message(message["role"], avatar=avatar):
            st.markdown(message["content"])


def handle_user_turn(text: str):
    """Append the user's message, call Remy, and stream the answer."""
    notice = guard_user_turn(text)
    if notice:
        # Not persisted to history: the blocked turn never happened as far as
        # the model is concerned, and the notice vanishes on the next rerun.
        with st.chat_message("assistant", avatar=REMY_AVATAR):
            st.warning(notice)
        return

    st.session_state.messages.append({"role": "user", "content": text})

    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(text)

    with st.chat_message("assistant", avatar=REMY_AVATAR):
        with st.spinner("Thinking..."):
            response = get_response(text)

        if response:
            response_placeholder = st.empty()
            full_response = ""
            for chunk in response_generator(response):
                full_response += chunk
                response_placeholder.markdown(full_response + "▌")
            response_placeholder.markdown(full_response)
        else:
            st.error("Sorry, I encountered an error processing your question.")


def main():
    st.set_page_config(
        page_title="Remy · Eric's résumé assistant",
        page_icon=":material/chat:",
        layout="centered",
        # "auto": open on desktop, collapsed into a drawer on phones.
        initial_sidebar_state="auto",
    )
    inject_css()

    try:
        load_knowledge_base()
    except Exception as e:
        logging.error(f"Knowledge base failed to load: {e}")
        st.error("Remy couldn't load his knowledge base. Please try again shortly.")
        st.stop()

    initialize_session_state()

    # Sidebar first so a topic click is known before the thread renders.
    topic_question = render_sidebar(_resume_download())
    render_header()

    # chat_input is pinned to the bottom regardless of call order, so read it
    # before rendering history: a pending turn hides the empty-state greeting.
    at_turn_cap = guardrails.turn_limit_reached(st.session_state.messages)
    typed = st.chat_input(
        "Start a new chat to continue" if at_turn_cap else "Message Remy",
        max_chars=guardrails.MAX_MESSAGE_CHARS,
        disabled=at_turn_cap,
    )
    text = typed or topic_question

    display_chat_history(show_greeting=not text)
    if text:
        handle_user_turn(text)


if __name__ == "__main__":
    main()
