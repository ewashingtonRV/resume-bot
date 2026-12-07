"""Build vault/reading/reading-list.md from a Literal.club library export.

Usage:
    uv run python scripts/build_reading_page.py                 # newest data/reading_data/*.json
    uv run python scripts/build_reading_page.py path/to/export.json [--out vault/reading/reading-list.md]

The export also carries account details (email, notification settings). Only
the `library`, `reviews` and `readDates` sections are read; nothing else from
the file reaches the generated page. Re-run whenever a new export is dropped
into data/reading_data/; the page is regenerated from scratch each time.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = REPO_ROOT / "data" / "reading_data"
DEFAULT_OUT = REPO_ROOT / "vault" / "reading" / "reading-list.md"

# The only parts of the export the page is built from.
SAFE_SECTIONS = ("library", "reviews", "readDates")

# Books whose export rows carry no author. Public bibliographic facts, filled by hand.
AUTHOR_FALLBACKS = {
    "Digital Fortress": "Dan Brown",
    "Between the World and Me": "Ta-Nehisi Coates",
}

# One-paragraph read on Eric's taste. Edit freely; it is copied verbatim.
SUMMARY = (
    "Mostly nonfiction about science, history, technology and how societies "
    "work, with a strand of literary fiction. Recent shelves mix AI engineering "
    "and the chip industry with narrative history and a few novels."
)


def latest_export(data_dir: Path) -> Path:
    files = sorted(data_dir.glob("*.json"))
    if not files:
        raise SystemExit(f"No Literal export (*.json) found in {data_dir}")
    return files[-1]


def _title(book: dict) -> str:
    return (book.get("title") or "").strip()


def _authors(book: dict) -> str:
    names = [a.get("name", "").strip() for a in book.get("authors", []) if a.get("name")]
    if names:
        return ", ".join(names)
    return AUTHOR_FALLBACKS.get(_title(book), "Unknown author")


def _stars(rating: float) -> str:
    full = int(rating)
    half = "½" if rating - full >= 0.5 else ""
    return "★" * full + half


def _month(iso: str | None) -> str | None:
    if not iso:
        return None
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).strftime("%b %Y")


def _sort_key(name: str) -> str:
    return name.split()[-1].lower() if name.strip() else ""


def build_page(export: dict, today: date, created: date | None = None, source_name: str = "Literal export") -> str:
    """Return the markdown page for one export. Reads only SAFE_SECTIONS."""
    library = export.get("library", [])
    reviews = export.get("reviews", [])
    read_dates = export.get("readDates", [])

    # One row per book: the export keeps status history, `latest` marks the current row.
    current = [e for e in library if e.get("latest")]
    by_status: dict[str, list[dict]] = defaultdict(list)
    for entry in current:
        by_status[entry["status"]].append(entry["book"])

    ratings = {r["book"]["id"]: float(r["rating"]) for r in reviews if r.get("rating") is not None}
    dates = {d["book"]["id"]: d for d in read_dates}

    # Shelf status is the source of truth for which section a book lands in.
    # readDates only decorate entries with dates: Literal logs a start date on
    # import, so an open start date does not mean a book is being read.
    finished = by_status.get("FINISHED", [])
    reading = by_status.get("IS_READING", [])
    wants = by_status.get("WANTS_TO_READ", [])
    shelf_total = len(finished) + len(reading) + len(wants)

    exported_at = (export.get("exportedAt") or "")[:10]
    created = created or today
    lines: list[str] = []
    w = lines.append

    w("---")
    w("type: reading")
    w("tags: [reading, books, personal-interests]")
    w(f"created: {created.isoformat()}")
    w(f"updated: {today.isoformat()}")
    w(f"source: {source_name}" + (f" (exported {exported_at})" if exported_at else ""))
    w("generated_by: scripts/build_reading_page.py")
    w("---")
    w("")
    w("# Eric's Reading List")
    w("")
    w(
        f"{shelf_total} books on the shelf, {len(finished)} finished. {SUMMARY} "
        "Personal-interest page: it tells you what Eric reads, not what he has built "
        "(for that start at [[eric-washington]])."
    )
    w("")

    rated = sorted(
        ((ratings[b["id"]], b) for b in finished if b["id"] in ratings),
        key=lambda t: (-t[0], _title(t[1])),
    )
    if rated:
        w("## Highest rated")
        w("")
        for rating, book in rated:
            w(f"- {_title(book)} — {_authors(book)} {_stars(rating)}")
        w("")

    if reading:
        w("## Reading now")
        w("")
        for book in reading:
            started = _month(dates.get(book["id"], {}).get("started"))
            suffix = f" (started {started})" if started else ""
            w(f"- {_title(book)} — {_authors(book)}{suffix}")
        w("")

    if wants:
        w("## Want to read")
        w("")
        for book in sorted(wants, key=_title):
            w(f"- {_title(book)} — {_authors(book)}")
        w("")

    w("## Finished, by author")
    w("")
    by_author: dict[str, list[str]] = defaultdict(list)
    for book in finished:
        label = _title(book)
        if book["id"] in ratings:
            label += f" {_stars(ratings[book['id']])}"
        fin = _month(dates.get(book["id"], {}).get("finished"))
        if fin:
            label += f" (finished {fin})"
        by_author[_authors(book)].append(label)
    for author in sorted(by_author, key=_sort_key):
        w(f"- {author} — " + "; ".join(sorted(by_author[author])))
    w("")

    # Honesty notes derived from the data itself.
    created_days = Counter((e.get("createdAt") or "")[:10] for e in library)
    bulk_day, bulk_count = created_days.most_common(1)[0] if created_days else ("", 0)
    dated_finished = sum(1 for b in finished if dates.get(b["id"], {}).get("finished"))
    w("## Notes for Remy")
    w("")
    w(
        f"- Only {dated_finished} finished book{'s' if dated_finished != 1 else ''} "
        f"{'have' if dated_finished != 1 else 'has'} a real finish date; {bulk_count} of "
        f"{len(library)} library rows were added on {bulk_day}, a bulk import. "
        "Don't guess when a book was read unless a date is shown above."
    )
    w(
        f"- Ratings exist for {len(rated)} books (0 to 5 stars); there are no written reviews. "
        "Say so if asked what Eric thought of a book that has no star rating."
    )
    w("- Genres are not in the data; the taste summary above is Eric's own framing, not derived from tags.")
    w("- Keep the register light: this is what he reads for pleasure and curiosity, not a credential.")
    w("")
    w("Related: [[eric-washington]]")
    return "\n".join(lines) + "\n"


def _existing_created(out_path: Path) -> date | None:
    if not out_path.exists():
        return None
    m = re.search(r"^created: (\d{4}-\d{2}-\d{2})$", out_path.read_text(), re.M)
    return date.fromisoformat(m.group(1)) if m else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", nargs="?", type=Path, help="Literal export JSON (default: newest in data/reading_data/)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    export_path = args.export or latest_export(DEFAULT_DATA_DIR)
    raw = json.loads(export_path.read_text())
    export = {k: raw.get(k, []) for k in SAFE_SECTIONS} | {"exportedAt": raw.get("exportedAt")}

    page = build_page(export, today=date.today(), created=_existing_created(args.out), source_name=export_path.name)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page)
    print(f"Wrote {args.out.relative_to(REPO_ROOT) if args.out.is_relative_to(REPO_ROOT) else args.out} from {export_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
