import aiohttp
import asyncio
from datetime import datetime, timedelta
import os
from typing import Dict, Any, List, Tuple
from dotenv import load_dotenv
import logging
import ssl
import certifi
import nest_asyncio
# override=True: this module only runs locally (collect script), where the
# repo's .env must beat any stale GITHUB_TOKEN exported by the shell profile.
load_dotenv(override=True)

# Allow nested event loops where the loop supports patching. Under uvicorn
# the loop is uvloop, which nest_asyncio can't patch — that's fine, because
# the FastAPI endpoint runs sync (threadpool), where no loop is running.
try:
    nest_asyncio.apply()
except ValueError:
    pass

def run_async_safe(coro):
    """Safely run async code in both sync and async contexts."""
    try:
        # Try to get the current event loop
        loop = asyncio.get_running_loop()
        # If we're in an async context and nest_asyncio is applied, 
        # we can use asyncio.run() directly
        if loop.is_running():
            # Since nest_asyncio.apply() was called, this should work
            return asyncio.run(coro)
        else:
            # No running loop, safe to use asyncio.run()
            return asyncio.run(coro)
    except RuntimeError:
        # No event loop exists, safe to use asyncio.run()
        return asyncio.run(coro)
    except Exception as e:
        logging.error(f"Error in run_async_safe: {str(e)}")
        # Fallback: try to run the coroutine directly if possible
        try:
            return asyncio.run(coro)
        except Exception as e2:
            logging.error(f"Fallback also failed: {str(e2)}")
            return {}

class GitHubStats:
    def __init__(self):
        self.token = os.getenv('GITHUB_TOKEN')
        if not self.token:
            raise ValueError("GitHub token not found. Please set GITHUB_TOKEN in your .env file")
        
        self.headers = {
            'Authorization': f'token {self.token}',
            'Accept': 'application/vnd.github.v3+json',
            'Content-Type': 'application/json'
        }
        self.base_url = 'https://api.github.com'
        self.username = "ewashingtonRV"
        self.org_name = "rvohealth"
        self.org_id = "O_kgDOBtImFw"
        self.graphql_url = "https://api.github.com/graphql"
        # Count of fetch failures (404/403/5xx) that were logged and turned
        # into empty results. Callers that persist snapshots check this so a
        # rate-limited or partially failed run is never written as "complete".
        self.fetch_errors = 0

    def _create_ssl_session(self) -> aiohttp.ClientSession:
        """Create an aiohttp session with SSL configuration that works on macOS."""
        # certifi supplies the CA bundle macOS Python installs sometimes lack;
        # verification stays on so the token can't be intercepted in transit.
        ssl_context = ssl.create_default_context(cafile=certifi.where())
        connector = aiohttp.TCPConnector(ssl=ssl_context)
        return aiohttp.ClientSession(connector=connector)

    def get_repos(self) -> list[dict]:
        """Get repositories dictionary."""
        logging.info("Getting repository mappings")
        # Only repos granted to the fine-grained GITHUB_TOKEN. Category names
        # must stay in sync with GITHUB_CATEGORIES in src/chat.py.
        repos_lod = [
            {"category_name": "automango", "repos": [
                "automango", "tf-aws-automango", "msite-automation",
                # Path-scoped views into the automango monorepo. Each reports the
                # commits / PRs that touch that service's folder. They are
                # excluded from user-level totals (already counted under "automango").
                {"repo": "automango", "path": "services/rfi-assistant"},
                {"repo": "automango", "path": "services/rfp-automation"},
                {"repo": "automango", "path": "services/client-template-automation"},
                {"repo": "automango", "path": "services/slide-selector"},
            ]},
            {"category_name": "raas", "repos": ["raas-admin-console-ds-sidecar", "optum-now-raas-api-ds-sidecar", "raas-sdk",
                                                "raas-content-processing-lambdas", "dtp-content-processing-lambdas",
                                                "optum-now-traveler-api-ds-sidecar", "optum-now-traveler-ds-api",
                                                "traveler-ds-sdk", "traveler-ds-api-classes", "traveler-ltr-model",
                                                "traverler-v3-scratch", "unified-search-vespa-application",
                                                "unified-search-graphql-api", "unified-search-article-vespa-loader"]},
            {"category_name": "medical taxonomy", "repos": ["medical-taxonomy-enrichment-api"]},
            {"category_name": "end-of-section-links", "repos": ["eosl_v2"]},
            {"category_name": "recommendation models", "repos": ["rvo-sdapi-models", "tfe_databricks_datascience",
                                                                 "read-next-rec-model", "read-next-api"]},
            {"category_name": "smart links", "repos": ["healthline-smart-links", "end_of_section_links"]},
            {"category_name": "article tagging", "repos": ["healthline-kmeta-tagging", "healthline-smart-links",
                                                           "healthline-update-text-data", "healthline-write-content-app-data"]}
        ]
        logging.info(f"Found {len(repos_lod)} category mappings")
        return repos_lod

    @staticmethod
    def normalize_entry(entry) -> Tuple[str, str | None, str]:
        """Return (repo, path, label) for a repo-list entry.

        An entry is either a bare repo name ("automango") or a dict with a
        "repo" and a "path" scoping the stats to one folder of that repo.
        The label is what appears as repo_name in the output: the repo itself,
        or "repo/path" for a path-scoped entry.
        """
        if isinstance(entry, str):
            return entry, None, entry
        repo = entry["repo"]
        path = entry.get("path")
        if path:
            path = path.strip("/")
            return repo, path, f"{repo}/{path}"
        return repo, None, repo

    @staticmethod
    def is_path_scoped(label: str) -> bool:
        """True for labels produced from path-scoped entries ("repo/path")."""
        return "/" in label

    @staticmethod
    def calculate_date_range(lookback_days: int) -> Tuple[datetime, datetime]:
        """Calculate the date range for the lookback period."""
        end_date = datetime.now()
        if isinstance(lookback_days, str):
            lookback_days = int(lookback_days)
        start_date = end_date - timedelta(days=lookback_days)
        return start_date, end_date

    async def get_repos_commits_batch(self, entries: List, lookback_days: int) -> Dict[str, List[Dict]]:
        """Get commits for multiple repo-list entries in parallel, keyed by label.

        Path-scoped entries use the commits API's `path` filter, so only
        commits touching that folder are returned.
        """
        start_date, end_date = self.calculate_date_range(lookback_days)
        normalized = [self.normalize_entry(e) for e in entries]

        async with self._create_ssl_session() as session:
            tasks = []
            for repo, path, label in normalized:
                commits_url = f'{self.base_url}/repos/{self.org_name}/{repo}/commits'
                params = {
                    'author': self.username,
                    'since': start_date.isoformat(),
                    'until': end_date.isoformat()
                }
                if path:
                    params['path'] = path
                tasks.append(self._fetch_commits(session, label, commits_url, params))

            results = await asyncio.gather(*tasks, return_exceptions=True)

            commits_dict = {}
            for (repo, path, label), result in zip(normalized, results):
                if isinstance(result, Exception):
                    logging.error(f"Error getting commits for {label}: {str(result)}")
                    self.fetch_errors += 1
                    commits_dict[label] = []
                else:
                    commits_dict[label] = result
                    logging.info(f"Found {len(result)} commits for {label}")

            return commits_dict

    async def get_repos_prs_batch(self, entries: List, lookback_days: int) -> Dict[str, List[Dict]]:
        """Get PRs for multiple repo-list entries in parallel, keyed by label.

        The pulls API has no path filter, so PRs are fetched once per distinct
        repo and, for path-scoped entries, attributed by inspecting each PR's
        changed files (fetched once per PR and shared across that repo's
        sub-entries). A PR counts for a path if any changed file is under it.
        """
        start_date, end_date = self.calculate_date_range(lookback_days)
        normalized = [self.normalize_entry(e) for e in entries]
        repos = list(dict.fromkeys(repo for repo, _, _ in normalized))

        async with self._create_ssl_session() as session:
            tasks = [
                self._fetch_prs(session, repo, f'{self.base_url}/repos/{self.org_name}/{repo}/pulls', start_date, end_date)
                for repo in repos
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            prs_by_repo: Dict[str, List[Dict]] = {}
            for repo, result in zip(repos, results):
                if isinstance(result, Exception):
                    logging.error(f"Error getting PRs for repo {repo}: {str(result)}")
                    self.fetch_errors += 1
                    prs_by_repo[repo] = []
                else:
                    prs_by_repo[repo] = result
                    logging.info(f"Found {len(result)} PRs for repo {repo}")

            # File lists only for repos that have path-scoped entries.
            files_by_repo: Dict[str, Dict[int, List[str]]] = {}
            for repo in repos:
                if any(r == repo and path for r, path, _ in normalized) and prs_by_repo[repo]:
                    file_tasks = [
                        self._fetch_pr_files(session, repo, pr["number"]) for pr in prs_by_repo[repo]
                    ]
                    file_results = await asyncio.gather(*file_tasks, return_exceptions=True)
                    files_by_repo[repo] = {}
                    for pr, fr in zip(prs_by_repo[repo], file_results):
                        if isinstance(fr, Exception):
                            logging.error(f"Error getting files for {repo}#{pr['number']}: {str(fr)}")
                            self.fetch_errors += 1
                            files_by_repo[repo][pr["number"]] = []
                        else:
                            files_by_repo[repo][pr["number"]] = fr

            prs_dict: Dict[str, List[Dict]] = {}
            for repo, path, label in normalized:
                if not path:
                    prs_dict[label] = prs_by_repo[repo]
                    continue
                prefix = path + "/"
                files = files_by_repo.get(repo, {})
                prs_dict[label] = [
                    pr for pr in prs_by_repo[repo]
                    if any(f.startswith(prefix) or f == path for f in files.get(pr["number"], []))
                ]
                logging.info(f"Attributed {len(prs_dict[label])} PRs to {label}")

            return prs_dict

    async def _fetch_pr_files(self, session: aiohttp.ClientSession, repo_name: str, number: int) -> List[str]:
        """Return the changed file paths of one PR (all pages)."""
        url = f'{self.base_url}/repos/{self.org_name}/{repo_name}/pulls/{number}/files'
        filenames: List[str] = []
        try:
            for page in range(1, 31):  # GitHub caps PR file listings at 3000 files
                params = {'per_page': 100, 'page': page}
                async with session.get(url, headers=self.headers, params=params) as response:
                    response.raise_for_status()
                    batch = await response.json()
                filenames.extend(f["filename"] for f in batch)
                if len(batch) < 100:
                    break
            return filenames
        except Exception as e:
            raise Exception(f"Failed to fetch files for {repo_name}#{number}: {str(e)}")

    @staticmethod
    def _parse_github_timestamp(value: str) -> datetime:
        """Parse GitHub's ISO-8601 UTC timestamps to a naive datetime."""
        return datetime.fromisoformat(value.replace("Z", "+00:00")).replace(tzinfo=None)

    async def _fetch_commits(self, session: aiohttp.ClientSession, repo_name: str, url: str, params: dict) -> List[Dict]:
        """Fetch commits for a single repository (all pages)."""
        commits = []
        try:
            for page in range(1, 11):  # safety cap: 1000 commits per repo/window
                page_params = {**params, 'per_page': 100, 'page': page}
                async with session.get(url, headers=self.headers, params=page_params) as response:
                    response.raise_for_status()
                    batch = await response.json()
                commits.extend(batch)
                if len(batch) < 100:
                    break
            return commits
        except Exception as e:
            raise Exception(f"Failed to fetch commits for {repo_name}: {str(e)}")

    async def _fetch_prs(self, session: aiohttp.ClientSession, repo_name: str, url: str,
                         start_date: datetime, end_date: datetime) -> List[Dict]:
        """Fetch PRs authored by the user within the date range.

        The list-pulls endpoint has no creator/since/until filters, so fetch
        newest-first and filter client-side, stopping once a page dips past
        the window start.
        """
        prs = []
        try:
            for page in range(1, 11):  # safety cap: 1000 PRs per repo
                params = {'state': 'all', 'sort': 'created', 'direction': 'desc',
                          'per_page': 100, 'page': page}
                async with session.get(url, headers=self.headers, params=params) as response:
                    response.raise_for_status()
                    batch = await response.json()
                for pr in batch:
                    created = self._parse_github_timestamp(pr["created_at"])
                    if created < start_date:
                        return prs
                    if created <= end_date and (pr.get("user") or {}).get("login") == self.username:
                        prs.append(pr)
                if len(batch) < 100:
                    break
            return prs
        except Exception as e:
            raise Exception(f"Failed to fetch PRs for {repo_name}: {str(e)}")

    async def get_commit_stats_batch(self, repo_name: str, commit_shas: List[str]) -> List[Dict]:
        """Get commit stats for multiple commits in parallel."""
        async with self._create_ssl_session() as session:
            tasks = []
            for sha in commit_shas:
                commits_sha_url = f'{self.base_url}/repos/{self.org_name}/{repo_name}/commits/{sha}'
                tasks.append(self._fetch_commit_stats(session, sha, commits_sha_url))
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Process results
            stats_list = []
            for i, result in enumerate(results):
                sha = commit_shas[i]
                if isinstance(result, Exception):
                    logging.error(f"Error getting commit stats for {repo_name}/{sha}: {str(result)}")
                    self.fetch_errors += 1
                    stats_list.append({"total": 0})
                else:
                    stats_list.append(result)
            
            return stats_list

    async def _fetch_commit_stats(self, session: aiohttp.ClientSession, sha: str, url: str) -> Dict:
        """Fetch commit stats for a single commit."""
        try:
            async with session.get(url, headers=self.headers) as response:
                response.raise_for_status()
                commit_data = await response.json()
                return commit_data.get("stats", {"total": 0})
        except Exception as e:
            raise Exception(f"Failed to fetch commit stats for {sha}: {str(e)}")

    def get_repo_stats(self, lookback_days: int = 365, intent_category_name: str = None) -> List[Dict[str, Any]]:
        """Get GitHub statistics for contributions to repositories (sync wrapper)."""
        logging.info(f"get_repo_stats called with lookback_days={lookback_days}, intent_category_name={intent_category_name}")
        result = run_async_safe(self.get_repo_stats_async(lookback_days, intent_category_name))
        logging.info(f"get_repo_stats returning: {result}")
        return result

    async def get_repo_stats_async(self, lookback_days: int = 365, intent_category_name: str = None) -> List[Dict[str, Any]]:
        """Get GitHub statistics for contributions to repositories asynchronously."""
        logging.info(f"Getting repo stats for category '{intent_category_name}' over past {lookback_days} days")
        stats_lod = []
        
        try:
            repo_lod = self.get_repos()
            category_repo_lod = [repo for repo in repo_lod if repo["category_name"] == intent_category_name]
            if not category_repo_lod:
                logging.warning(f"No category found matching '{intent_category_name}'")
                return stats_lod
                
            category_repos = category_repo_lod[0]["repos"]
            logging.info(f"Found {len(category_repos)} repos for category {intent_category_name}: {category_repos}")

            # Fetch commits and PRs in parallel for all repos
            commits_dict, prs_dict = await asyncio.gather(
                self.get_repos_commits_batch(category_repos, lookback_days),
                self.get_repos_prs_batch(category_repos, lookback_days)
            )

            # Process results for each entry (labels are repo names, or repo/path)
            for entry in category_repos:
                repo, path, repo_name = self.normalize_entry(entry)
                commits = commits_dict.get(repo_name, [])
                prs = prs_dict.get(repo_name, [])

                if commits or prs:
                    # Get commit stats in parallel (URL uses the real repo, not the label)
                    sha_list = [commit["sha"] for commit in commits if commit.get("sha")]
                    if sha_list:
                        commit_stats = await self.get_commit_stats_batch(repo, sha_list)
                        total_code_changes = sum(stat.get("total", 0) for stat in commit_stats)
                    else:
                        total_code_changes = 0

                    stats_dict = {
                        'repo_name': repo_name,
                        'commits': len(commits),
                        'pull_requests': len(prs),
                        'total_code_changes': total_code_changes
                    }
                    stats_lod.append(stats_dict)

            logging.info(f"Final stats for {intent_category_name}: {stats_lod}")
            return stats_lod

        except Exception as e:
            logging.error(f"Error in get_repo_stats: {str(e)}", exc_info=True)
            raise

    def get_user_stats(self, lookback_days: int = 365) -> Dict[str, Any]:
        """Get GitHub statistics for the user (sync wrapper)."""
        logging.info(f"get_user_stats called with lookback_days={lookback_days}")
        result = run_async_safe(self.get_user_stats_async(lookback_days))
        logging.info(f"get_user_stats returning: {result}")
        return result

    async def get_user_stats_async(self, lookback_days: int = 365) -> Dict[str, Any]:
        """Get GitHub statistics for the user asynchronously."""
        logging.info(f"Getting user stats for past {lookback_days} days")
        start_date, end_date = self.calculate_date_range(lookback_days)
        query = f"""
            query {{
            user(login: "{self.username}") {{
                contributionsCollection(
                    organizationID: "{self.org_id}"
                    from: "{start_date.isoformat()}"
                    to: "{end_date.isoformat()}"
                ) {{
                    totalCommitContributions
                    totalPullRequestContributions
                    totalIssueContributions
                    }}
                }}
            }}
            """
        try:
            async with self._create_ssl_session() as session:
                async with session.post(self.graphql_url, json={"query": query}, headers=self.headers) as response:
                    response.raise_for_status()
                    return await response.json()
        except Exception as e:
            logging.error(f"Error getting user stats: {str(e)}")
            return {}
    

    
