#!/usr/bin/env python3
"""Fetch a Greenhouse-hosted job posting and write it verbatim as posting.md.

Company careers pages that embed Greenhouse (the `?gh_jid=` pattern) render the
job body client-side, so fetching the posting URL returns only the marketing
shell. Greenhouse's public board API returns the real thing as JSON, including
the application questions — which is what makes screener.md answerable with
actual fields instead of guesses.

Usage:
    python scripts/fetch_greenhouse.py <posting-url> --out applications/<slug>/posting.md
    python scripts/fetch_greenhouse.py <posting-url> --board servicetrade --out ...
    python scripts/fetch_greenhouse.py --board servicetrade --job-id 8231704003 --out ...

The board slug is usually in the URL. When the posting lives on the company's own
domain, only the job id is there, so the slug is guessed from the hostname and
tried against the API — cheap, and a wrong guess just 404s.

Sandbox note: this reaches boards-api.greenhouse.io, so run it with that host in
the Bash call's allowed_domains or it will fail with a network denial.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlparse

API = "https://boards-api.greenhouse.io/v1/boards/{board}/jobs/{job_id}?questions=true"


def parse_target(url: str) -> tuple[list[str], str | None]:
    """Return (candidate board slugs, job id) from any Greenhouse-ish URL."""
    parsed = urlparse(url)
    path = parsed.path
    host = parsed.netloc.lower().removeprefix("www.")

    job_id = None
    if m := re.search(r"/jobs/(\d+)", path):
        job_id = m.group(1)
    elif gh := parse_qs(parsed.query).get("gh_jid"):
        job_id = gh[0]
    elif m := re.search(r"/(\d{6,})", path):
        job_id = m.group(1)

    candidates: list[str] = []
    # greenhouse.io/<board>/jobs/<id> — the slug is the first path segment.
    if "greenhouse.io" in host:
        parts = [p for p in path.split("/") if p]
        if parts:
            candidates.append(parts[0])
    # <board>.greenhouse.io
    if host.endswith(".greenhouse.io"):
        candidates.append(host.split(".")[0])
    # Company's own domain: guess the slug from the second-level domain.
    label = host.split(".")[0] if host else ""
    if label and label not in candidates:
        candidates.append(label)
    bare = host.split(".")[-2] if host.count(".") >= 1 else ""
    if bare and bare not in candidates:
        candidates.append(bare)

    seen: set[str] = set()
    ordered = [c for c in candidates if c and not (c in seen or seen.add(c))]
    return ordered, job_id


def fetch(board: str, job_id: str) -> dict:
    req = urllib.request.Request(
        API.format(board=board, job_id=job_id),
        headers={"Accept": "application/json", "User-Agent": "job-application-skill"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def to_text(content_html: str) -> str:
    """Greenhouse stores the body as escaped HTML. Flatten it, keep the bullets."""
    t = html.unescape(content_html)
    t = re.sub(r"<(br|/p|/div|/li|/h\d)[^>]*>", "\n", t)
    t = re.sub(r"<li[^>]*>", "- ", t)
    t = re.sub(r"<[^>]+>", "", t)
    t = t.replace("\xa0", " ")
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return "\n".join(line.rstrip() for line in t.splitlines()).strip()


def render(job: dict, board: str, retrieved: str) -> str:
    loc = (job.get("location") or {}).get("name", "not stated")
    offices = ", ".join(o.get("name", "") for o in job.get("offices") or []) or "none listed"
    depts = ", ".join(d.get("name", "") for d in job.get("departments") or []) or "none listed"
    questions = job.get("questions") or []
    q_lines = "\n".join(
        f"- {q.get('label', '(unlabeled)')}"
        + ("  **(required)**" if q.get("required") else "  *(optional)*")
        for q in questions
    ) or "_The API returned no application questions._"

    return f"""# {job.get('title', 'Untitled')} — {job.get('company_name', board)}

**Source:** {job.get('absolute_url', 'n/a')}
**Greenhouse API:** https://boards-api.greenhouse.io/v1/boards/{board}/jobs/{job.get('id')}
**Retrieved:** {retrieved}
**Location:** {loc}  (office on file: {offices})
**Department:** {depts}
**Requisition:** {job.get('requisition_id', 'n/a')}
**First published:** {job.get('first_published', 'n/a')}
**Last updated:** {job.get('updated_at', 'n/a')}

> Fetched verbatim from the Greenhouse public API, because the company careers
> page renders the body client-side and a plain fetch returns only the shell.

---

{to_text(job.get('content', ''))}

---

## Application questions (from the Greenhouse form)

{q_lines}
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url", nargs="?", help="Posting URL (company page or greenhouse.io)")
    ap.add_argument("--board", help="Board slug, if the URL doesn't carry it or the guess is wrong")
    ap.add_argument("--job-id", help="Numeric Greenhouse job id")
    ap.add_argument("--out", type=Path, help="Where to write posting.md (default: stdout)")
    args = ap.parse_args()

    if not args.url and not (args.board and args.job_id):
        ap.error("give a posting URL, or both --board and --job-id")

    candidates, job_id = parse_target(args.url) if args.url else ([], None)
    if args.board:
        candidates = [args.board]
    job_id = args.job_id or job_id
    if not job_id:
        sys.exit("Could not find a numeric job id in that URL. Pass --job-id.")
    if not candidates:
        sys.exit("Could not infer a board slug. Pass --board.")

    job = None
    tried: list[str] = []
    for board in candidates:
        try:
            job = fetch(board, job_id)
            break
        except urllib.error.HTTPError as e:
            tried.append(f"{board} -> HTTP {e.code}")
        except urllib.error.URLError as e:
            sys.exit(
                f"Network error reaching boards-api.greenhouse.io ({e.reason}).\n"
                "If this is a sandbox denial, re-run with boards-api.greenhouse.io "
                "in the Bash call's allowed_domains."
            )
    if job is None:
        sys.exit("No board slug worked: " + "; ".join(tried) + "\nPass the right one with --board.")

    out = render(job, board, date.today().isoformat())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(out, encoding="utf-8")
        print(
            f"wrote {args.out} ({len(out):,} chars) — "
            f"{job.get('title')} / board={board} / {len(job.get('questions') or [])} application questions",
            file=sys.stderr,
        )
    else:
        print(out)


if __name__ == "__main__":
    main()
