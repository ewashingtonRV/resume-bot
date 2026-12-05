"""Offline tests for path-scoped repo entries (no network)."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
os.environ.setdefault("GITHUB_TOKEN", "test-token")

from src.tools import GitHubStats  # noqa: E402
from scripts.collect_github_stats import sum_user_stats  # noqa: E402


def test_normalize_bare_repo():
    assert GitHubStats.normalize_entry("automango") == ("automango", None, "automango")


def test_normalize_path_entry_strips_slashes_and_labels():
    repo, path, label = GitHubStats.normalize_entry({"repo": "automango", "path": "/services/rfi-assistant/"})
    assert (repo, path, label) == ("automango", "services/rfi-assistant", "automango/services/rfi-assistant")


def test_dict_entry_without_path_is_plain_repo():
    assert GitHubStats.normalize_entry({"repo": "automango"}) == ("automango", None, "automango")


def test_is_path_scoped():
    assert GitHubStats.is_path_scoped("automango/services/rfi-assistant")
    assert not GitHubStats.is_path_scoped("automango")


def test_every_configured_entry_normalizes_and_labels_are_unique_per_category():
    stats = GitHubStats()
    for category in stats.get_repos():
        labels = [GitHubStats.normalize_entry(e)[2] for e in category["repos"]]
        assert len(labels) == len(set(labels)), category["category_name"]


def test_user_totals_exclude_path_scoped_rows_and_dedupe_repos():
    rows = [
        {"repo_name": "automango", "commits": 10, "pull_requests": 4},
        {"repo_name": "automango/services/rfi-assistant", "commits": 6, "pull_requests": 2},
        {"repo_name": "automango/services/slide-selector", "commits": 3, "pull_requests": 1},
        {"repo_name": "healthline-smart-links", "commits": 5, "pull_requests": 2},
        {"repo_name": "healthline-smart-links", "commits": 5, "pull_requests": 2},  # second category
    ]
    assert sum_user_stats(rows) == {"total_commits": 15, "total_pull_requests": 6}
