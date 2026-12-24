"""Publish Remy's content (soul.md, resume.md, resume.pdf, vault wiki) to S3.

The deployed Streamlit app reads these at startup (see src/content_store.py).
vault/sources/ and vault/log.md are never uploaded — they must not reach
the model. With --delete, S3 objects under the prefix that no longer exist
locally are removed, so S3 mirrors the local vault exactly.

AWS credentials come from the default boto3 chain (env vars, ~/.aws, SSO).

Usage:
    uv run python scripts/upload_content.py --bucket <name> [--prefix resume-bot/] [--delete] [--dry-run]

After uploading, restart the ECS service (Update service -> Force new
deployment) so running tasks pick up the new content.
"""

import argparse
import os
import sys
from pathlib import Path

import boto3
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.content_store import (  # noqa: E402
    DEFAULT_PREFIX,
    LOCAL_ASSET_PATHS,
    LOCAL_PATHS,
    LOCAL_VAULT_DIR,
    VAULT_KEY_PREFIX,
)

EXCLUDED_VAULT_DIRS = {"sources"}
EXCLUDED_VAULT_FILES = {"log.md"}
CONTENT_TYPES = {
    ".md": "text/markdown; charset=utf-8",
    ".pdf": "application/pdf",
}


def collect_local_files() -> dict[str, Path]:
    """Logical key -> local path for everything that should be published."""
    files = {
        key: path
        for key, path in {**LOCAL_PATHS, **LOCAL_ASSET_PATHS}.items()
        if path.is_file()
    }
    for path in sorted(LOCAL_VAULT_DIR.rglob("*.md")):
        rel = path.relative_to(LOCAL_VAULT_DIR)
        if path.name in EXCLUDED_VAULT_FILES or EXCLUDED_VAULT_DIRS & set(rel.parts[:-1]):
            continue
        files[VAULT_KEY_PREFIX + rel.as_posix()] = path
    return files


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bucket", default=os.getenv("CONTENT_BUCKET"))
    parser.add_argument("--prefix", default=os.getenv("CONTENT_PREFIX", DEFAULT_PREFIX))
    parser.add_argument("--delete", action="store_true", help="remove S3 objects not present locally")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.bucket:
        raise SystemExit("No bucket given: pass --bucket or set CONTENT_BUCKET in .env")
    prefix = args.prefix if not args.prefix or args.prefix.endswith("/") else args.prefix + "/"

    files = collect_local_files()
    if "soul.md" not in files:
        raise SystemExit(f"Missing {LOCAL_PATHS['soul.md']} — the app cannot start without it.")

    s3 = boto3.client("s3")
    for key, path in files.items():
        s3_key = prefix + key
        if not args.dry_run:
            s3.put_object(
                Bucket=args.bucket,
                Key=s3_key,
                Body=path.read_bytes(),
                ContentType=CONTENT_TYPES[path.suffix],
            )
        print(f"{'would upload' if args.dry_run else 'uploaded'} s3://{args.bucket}/{s3_key}")

    if args.delete:
        wanted = {prefix + k for k in files}
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=args.bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith(tuple(CONTENT_TYPES)) and obj["Key"] not in wanted:
                    if not args.dry_run:
                        s3.delete_object(Bucket=args.bucket, Key=obj["Key"])
                    print(f"{'would delete' if args.dry_run else 'deleted'} s3://{args.bucket}/{obj['Key']}")

    print(f"\n{len(files)} documents {'checked' if args.dry_run else 'published'}.")


if __name__ == "__main__":
    main()
