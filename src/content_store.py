"""Load Remy's content (persona, vault wiki, resume) from S3 or local disk.

Deployed: set CONTENT_BUCKET (and optionally CONTENT_PREFIX) and every
document is read from S3 once per process at startup. Local dev: leave
CONTENT_BUCKET unset and files are read from the repo.

Documents are keyed by a logical path, identical for both backends:

    soul.md                 <- .claude/soul.md        | s3://{bucket}/{prefix}soul.md
    resume.md               <- data/resume.md         | s3://{bucket}/{prefix}resume.md
    vault/<dir>/<page>.md   <- vault/<dir>/<page>.md  | s3://{bucket}/{prefix}vault/<dir>/<page>.md
    resume.pdf              <- data/resume.pdf        | s3://{bucket}/{prefix}resume.pdf

resume.pdf is an asset: bytes handed to the browser as a download, never read
as text or fed to the model. Assets load lazily, separately from the documents.

scripts/upload_content.py publishes the local files to that S3 layout.
"""

import logging
import os
from functools import lru_cache
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

REPO_ROOT = Path(__file__).parent.parent

SOUL_KEY = "soul.md"
RESUME_KEY = "resume.md"
RESUME_PDF_KEY = "resume.pdf"
VAULT_KEY_PREFIX = "vault/"

# Logical key -> local path, for the non-vault documents.
LOCAL_PATHS = {
    SOUL_KEY: REPO_ROOT / ".claude" / "soul.md",
    RESUME_KEY: REPO_ROOT / "data" / "resume.md",
}
LOCAL_VAULT_DIR = REPO_ROOT / "vault"

# Logical key -> local path, for the binary assets.
LOCAL_ASSET_PATHS = {
    RESUME_PDF_KEY: REPO_ROOT / "data" / "resume.pdf",
}

DEFAULT_PREFIX = "resume-bot/"


def _normalize_prefix(prefix: str) -> str:
    return prefix if not prefix or prefix.endswith("/") else prefix + "/"


def _load_local() -> dict[str, str]:
    docs = {}
    for key, path in LOCAL_PATHS.items():
        if path.is_file():
            docs[key] = path.read_text(encoding="utf-8")
    if LOCAL_VAULT_DIR.is_dir():
        for path in sorted(LOCAL_VAULT_DIR.rglob("*.md")):
            rel = path.relative_to(LOCAL_VAULT_DIR).as_posix()
            docs[VAULT_KEY_PREFIX + rel] = path.read_text(encoding="utf-8")
    return docs


def _load_s3(bucket: str, prefix: str) -> dict[str, str]:
    s3 = boto3.client("s3")
    docs = {}
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".md"):
                continue
            body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
            docs[key[len(prefix):]] = body.decode("utf-8")
    if SOUL_KEY not in docs:
        raise RuntimeError(
            f"No {SOUL_KEY} found at s3://{bucket}/{prefix}. "
            "Run scripts/upload_content.py to publish the content."
        )
    return docs


@lru_cache(maxsize=1)
def load_content() -> dict[str, str]:
    """All documents keyed by logical path. Loaded once per process."""
    bucket = os.getenv("CONTENT_BUCKET")
    if bucket:
        prefix = _normalize_prefix(os.getenv("CONTENT_PREFIX", DEFAULT_PREFIX))
        docs = _load_s3(bucket, prefix)
        logging.info(f"Loaded {len(docs)} documents from s3://{bucket}/{prefix}")
    else:
        docs = _load_local()
        logging.info(f"Loaded {len(docs)} documents from local disk")
    return docs


def _load_s3_assets(bucket: str, prefix: str) -> dict[str, bytes]:
    s3 = boto3.client("s3")
    assets = {}
    for key in LOCAL_ASSET_PATHS:
        try:
            assets[key] = s3.get_object(Bucket=bucket, Key=prefix + key)["Body"].read()
        except ClientError as e:
            logging.warning(f"No {key} at s3://{bucket}/{prefix}: {e}")
    return assets


@lru_cache(maxsize=1)
def load_assets() -> dict[str, bytes]:
    """All binary assets keyed by logical path. Loaded once per process."""
    bucket = os.getenv("CONTENT_BUCKET")
    if bucket:
        prefix = _normalize_prefix(os.getenv("CONTENT_PREFIX", DEFAULT_PREFIX))
        assets = _load_s3_assets(bucket, prefix)
        logging.info(f"Loaded {len(assets)} assets from s3://{bucket}/{prefix}")
    else:
        assets = {
            key: path.read_bytes()
            for key, path in LOCAL_ASSET_PATHS.items()
            if path.is_file()
        }
        logging.info(f"Loaded {len(assets)} assets from local disk")
    return assets


def reload_content() -> dict[str, str]:
    """Drop the cache and re-read (e.g. after uploading new vault pages)."""
    load_content.cache_clear()
    load_assets.cache_clear()
    return load_content()


def get_document(key: str) -> str:
    docs = load_content()
    if key not in docs:
        raise KeyError(f"Document '{key}' not found in content store")
    return docs[key]


def get_soul() -> str:
    return get_document(SOUL_KEY)


def get_resume() -> str | None:
    """Resume markdown, or None if it hasn't been published."""
    return load_content().get(RESUME_KEY)


def get_resume_pdf() -> bytes | None:
    """Resume PDF bytes, or None if it hasn't been published."""
    return load_assets().get(RESUME_PDF_KEY)


def get_vault_pages() -> dict[str, str]:
    """Vault pages only, keyed like 'vault/projects/raas.md'."""
    return {k: v for k, v in load_content().items() if k.startswith(VAULT_KEY_PREFIX)}
