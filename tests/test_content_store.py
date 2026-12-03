from unittest.mock import MagicMock, patch

import pytest

from src import chat, content_store


@pytest.fixture(autouse=True)
def clear_caches():
    content_store.load_content.cache_clear()
    chat.get_system_prompt.cache_clear()
    yield
    content_store.load_content.cache_clear()
    chat.get_system_prompt.cache_clear()


def _fake_s3(objects: dict[str, str]):
    """Minimal boto3 S3 client stub: list_objects_v2 paginator + get_object."""
    s3 = MagicMock()
    paginator = MagicMock()
    paginator.paginate.side_effect = lambda Bucket, Prefix: [{
        "Contents": [{"Key": k} for k in objects if k.startswith(Prefix)]
    }]
    s3.get_paginator.return_value = paginator

    def get_object(Bucket, Key):
        body = MagicMock()
        body.read.return_value = objects[Key].encode("utf-8")
        return {"Body": body}

    s3.get_object.side_effect = get_object
    return s3


S3_OBJECTS = {
    "rb/soul.md": "I am Remy.",
    "rb/resume.md": "# Eric's resume",
    "rb/vault/index.md": "index page",
    "rb/vault/log.md": "SECRET LOG",
    "rb/vault/projects/raas.md": "raas page",
    "rb/vault/sources/raw.md": "SECRET SOURCE",
    "rb/vault/qa/q1.md": "qa page",
    "rb/notes.txt": "ignored, not markdown",
}


def test_loads_from_s3_when_bucket_set(monkeypatch):
    monkeypatch.setenv("CONTENT_BUCKET", "my-bucket")
    monkeypatch.setenv("CONTENT_PREFIX", "rb")  # trailing slash added
    with patch("src.content_store.boto3.client", return_value=_fake_s3(S3_OBJECTS)):
        docs = content_store.load_content()
        prompt = chat.build_system_prompt()

    assert docs["soul.md"] == "I am Remy."
    assert content_store.get_resume() == "# Eric's resume"
    assert "notes.txt" not in docs
    assert prompt.startswith("I am Remy.")
    assert "===== vault/projects/raas.md =====\nraas page" in prompt
    assert "===== vault/qa/q1.md =====" in prompt
    # Guardrail holds for S3 content too
    assert "SECRET LOG" not in prompt
    assert "SECRET SOURCE" not in prompt


def test_s3_missing_soul_raises(monkeypatch):
    monkeypatch.setenv("CONTENT_BUCKET", "my-bucket")
    monkeypatch.setenv("CONTENT_PREFIX", "rb/")
    objects = {"rb/vault/index.md": "index"}
    with patch("src.content_store.boto3.client", return_value=_fake_s3(objects)):
        with pytest.raises(RuntimeError, match="soul.md"):
            content_store.load_content()


def test_local_fallback_when_no_bucket(monkeypatch):
    monkeypatch.delenv("CONTENT_BUCKET", raising=False)
    with patch("src.content_store.boto3.client") as client:
        docs = content_store.load_content()
    client.assert_not_called()
    assert "soul.md" in docs
    assert any(k.startswith("vault/projects/") for k in docs)
