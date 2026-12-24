"""Shared test setup.

The real vault, resume and persona live only in S3 / on Eric's machine (not
in git), so tests run against a small fixture tree in tests/fixtures/content
that mirrors the same layout. This keeps CI self-contained.
"""

import os
from pathlib import Path

import pytest
from langsmith import utils as ls_utils

from src import chat, content_store

# Unit tests never send traces. LangSmith caches its env lookups, so set this
# before anything reads it and drop the cache in case something already has.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ.pop("LANGSMITH_API_KEY", None)
ls_utils.get_env_var.cache_clear()

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "content"


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch):
    """Keep tracing off per test: src/tools.py and the apps load .env on import,
    which would otherwise switch it on with Eric's real key mid-collection."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    ls_utils.get_env_var.cache_clear()
    yield
    ls_utils.get_env_var.cache_clear()


@pytest.fixture(autouse=True)
def fixture_content(monkeypatch):
    """Point the content store at the fixture tree and never at S3."""
    monkeypatch.delenv("CONTENT_BUCKET", raising=False)
    monkeypatch.setattr(content_store, "LOCAL_PATHS", {
        content_store.SOUL_KEY: FIXTURE_ROOT / "soul.md",
        content_store.RESUME_KEY: FIXTURE_ROOT / "resume.md",
    })
    monkeypatch.setattr(content_store, "LOCAL_ASSET_PATHS", {
        content_store.RESUME_PDF_KEY: FIXTURE_ROOT / "resume.pdf",
    })
    monkeypatch.setattr(content_store, "LOCAL_VAULT_DIR", FIXTURE_ROOT / "vault")
    content_store.load_content.cache_clear()
    content_store.load_assets.cache_clear()
    chat.get_system_prompt.cache_clear()
    yield
    content_store.load_content.cache_clear()
    content_store.load_assets.cache_clear()
    chat.get_system_prompt.cache_clear()
