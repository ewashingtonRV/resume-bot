from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import ClientError

from src import chat, content_store

# Cache clearing and the local fixture tree are handled in tests/conftest.py.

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
    assert docs["soul.md"].startswith("# Remy (test persona)")
    assert content_store.get_resume().startswith("# Test Resume")
    assert "vault/projects/raas.md" in docs


def test_resume_pdf_loads_from_local_disk(monkeypatch):
    monkeypatch.delenv("CONTENT_BUCKET", raising=False)
    assert content_store.get_resume_pdf().startswith(b"%PDF")


def test_resume_pdf_loads_from_s3(monkeypatch):
    monkeypatch.setenv("CONTENT_BUCKET", "my-bucket")
    monkeypatch.setenv("CONTENT_PREFIX", "rb/")
    s3 = _fake_s3({**S3_OBJECTS, "rb/resume.pdf": "%PDF-1.4 from s3"})
    with patch("src.content_store.boto3.client", return_value=s3):
        assert content_store.get_resume_pdf() == b"%PDF-1.4 from s3"
        # The PDF is an asset, never a document fed to the model.
        assert "resume.pdf" not in content_store.load_content()


def test_missing_resume_pdf_in_s3_is_not_fatal(monkeypatch):
    monkeypatch.setenv("CONTENT_BUCKET", "my-bucket")
    monkeypatch.setenv("CONTENT_PREFIX", "rb/")
    s3 = _fake_s3(S3_OBJECTS)
    s3.get_object.side_effect = ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
    with patch("src.content_store.boto3.client", return_value=s3):
        assert content_store.get_resume_pdf() is None
