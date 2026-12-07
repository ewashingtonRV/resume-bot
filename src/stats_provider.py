"""Serve GitHub stats from the CSV snapshot instead of the live API.

The deployed app holds no GitHub token: scripts/collect_github_stats.py and
scripts/upload_github_stats.py produce the snapshot locally, and this module
reads it back with the same method signatures GitHubStats exposed, so
src/chat.py's tool dispatch is unchanged.

Source selection mirrors src/content_store.py: when GITHUB_STATS_BUCKET is
set the snapshot is read from S3; otherwise the CSVs written by the collect
script into data/github_stats/ are used, so local development needs no AWS
access. If neither exists the provider raises.
"""

import csv
import io
import os
from functools import lru_cache
from pathlib import Path

import boto3

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_STATS_DIR = REPO_ROOT / "data" / "github_stats"

REPO_STATS_KEY = "github_repo_stats.csv"
USER_STATS_KEY = "github_user_stats.csv"

_USER_INT_COLUMNS = ["lookback_days", "total_commits", "total_pull_requests"]
_REPO_INT_COLUMNS = ["lookback_days", "commits", "pull_requests", "total_code_changes"]


def _parse_rows(body: str, int_columns: list[str], where: str) -> list[dict]:
    rows = list(csv.DictReader(io.StringIO(body)))
    if not rows:
        raise RuntimeError(f"GitHub stats snapshot is empty ({where})")
    for row in rows:
        for column in int_columns:
            row[column] = int(row[column])
    return rows


def _fetch_rows(s3, bucket: str, key: str, int_columns: list[str]) -> list[dict]:
    where = f"s3://{bucket}/{key}"
    try:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8")
    except Exception as e:
        raise RuntimeError(f"GitHub stats snapshot unavailable ({where}): {e}") from e
    return _parse_rows(body, int_columns, where)


@lru_cache(maxsize=1)
def _load_stats(bucket: str, prefix: str) -> tuple[tuple[dict, ...], tuple[dict, ...]]:
    """Fetch and parse both CSVs from S3 once per process; failures are not cached."""
    s3 = boto3.client("s3")
    user_rows = _fetch_rows(s3, bucket, prefix + USER_STATS_KEY, _USER_INT_COLUMNS)
    repo_rows = _fetch_rows(s3, bucket, prefix + REPO_STATS_KEY, _REPO_INT_COLUMNS)
    return tuple(user_rows), tuple(repo_rows)


def _local_files(stats_dir: Path) -> tuple[Path, Path]:
    return stats_dir / USER_STATS_KEY, stats_dir / REPO_STATS_KEY


def _has_local_snapshot(stats_dir: Path) -> bool:
    return all(p.is_file() for p in _local_files(stats_dir))


@lru_cache(maxsize=1)
def _load_local_stats(stats_dir: str) -> tuple[tuple[dict, ...], tuple[dict, ...]]:
    """Parse both CSVs from the local collect-script output once per process."""
    user_path, repo_path = _local_files(Path(stats_dir))
    user_rows = _parse_rows(user_path.read_text(), _USER_INT_COLUMNS, str(user_path))
    repo_rows = _parse_rows(repo_path.read_text(), _REPO_INT_COLUMNS, str(repo_path))
    return tuple(user_rows), tuple(repo_rows)


def _nearest_window(available: list[int], requested: int) -> int:
    # The tool schema enum should prevent unknown values; snap defensively
    # and report the window actually used rather than failing.
    return min(available, key=lambda w: abs(w - requested))


class CachedGitHubStats:
    """Drop-in replacement for GitHubStats backed by the CSV snapshot (S3 or local)."""

    def __init__(self):
        self.bucket = os.getenv("GITHUB_STATS_BUCKET")
        self.prefix = os.getenv("GITHUB_STATS_PREFIX", "github-stats/")
        self.local_dir = LOCAL_STATS_DIR
        if self.bucket:
            self.source = "s3"
        elif _has_local_snapshot(self.local_dir):
            self.source = "local"
        else:
            raise ValueError(
                "GITHUB_STATS_BUCKET not set and no local snapshot found in "
                f"{self.local_dir}. Point GITHUB_STATS_BUCKET at the S3 bucket holding "
                "the stats snapshot, or run scripts/collect_github_stats.py (see README)."
            )

    def _rows(self) -> tuple[tuple[dict, ...], tuple[dict, ...]]:
        if self.source == "s3":
            return _load_stats(self.bucket, self.prefix)
        return _load_local_stats(str(self.local_dir))

    def get_user_stats(self, lookback_days: int = 365) -> dict:
        user_rows, _ = self._rows()
        window = _nearest_window([r["lookback_days"] for r in user_rows], lookback_days)
        return dict(next(r for r in user_rows if r["lookback_days"] == window))

    def get_repo_stats(self, lookback_days: int = 365, intent_category_name: str = None) -> dict:
        _, repo_rows = self._rows()
        window = _nearest_window(
            sorted({r["lookback_days"] for r in repo_rows}), lookback_days
        )
        return {
            "as_of_date": repo_rows[0]["as_of_date"],
            "lookback_days": window,
            "repos": [
                {
                    "repo_name": r["repo_name"],
                    "commits": r["commits"],
                    "pull_requests": r["pull_requests"],
                    "total_code_changes": r["total_code_changes"],
                }
                for r in repo_rows
                if r["lookback_days"] == window
                and r["category"] == intent_category_name
            ],
        }
