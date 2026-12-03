"""Shared test setup.

The real vault, resume and persona live only in S3 / on Eric's machine (not
in git), so tests run against a small fixture tree in tests/fixtures/content
that mirrors the same layout. This keeps CI self-contained.
"""

from pathlib import Path

import pytest

from src import chat, content_store

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "content"


@pytest.fixture(autouse=True)
def fixture_content(monkeypatch):
    """Point the content store at the fixture tree and never at S3."""
    monkeypatch.delenv("CONTENT_BUCKET", raising=False)
    monkeypatch.setattr(content_store, "LOCAL_PATHS", {
        content_store.SOUL_KEY: FIXTURE_ROOT / "soul.md",
        content_store.RESUME_KEY: FIXTURE_ROOT / "resume.md",
    })
    monkeypatch.setattr(content_store, "LOCAL_VAULT_DIR", FIXTURE_ROOT / "vault")
    content_store.load_content.cache_clear()
    chat.get_system_prompt.cache_clear()
    yield
    content_store.load_content.cache_clear()
    chat.get_system_prompt.cache_clear()
