"""The reading-list page builder: safe sections only, one row per book."""

from datetime import date

from scripts.build_reading_page import SAFE_SECTIONS, build_page
from src.chat import list_vault_files

EMAIL = "private-address@example.com"


def _book(book_id, title, author):
    return {"id": book_id, "title": title, "authors": [{"name": author}]}


EXPORT = {
    "exportedAt": "2026-12-05T18:49:55.420Z",
    "account": {"email": EMAIL},
    "profile": {"handle": "ewash"},
    "library": [
        # Status history for one book: only the latest row counts.
        {"status": "WANTS_TO_READ", "latest": False, "createdAt": "2026-03-15T13:01:45Z", "book": _book("b1", "Chip War", "Chris Miller")},
        {"status": "FINISHED", "latest": True, "createdAt": "2026-03-15T13:01:45Z", "book": _book("b1", "Chip War", "Chris Miller")},
        {"status": "FINISHED", "latest": True, "createdAt": "2026-03-15T13:02:00Z", "book": _book("b2", "The Wager", "David Grann")},
        {"status": "IS_READING", "latest": True, "createdAt": "2026-11-12T10:00:00Z", "book": _book("b3", "How to Hide an Empire", "Daniel Immerwahr")},
        {"status": "WANTS_TO_READ", "latest": True, "createdAt": "2026-03-15T13:03:00Z", "book": _book("b4", "Nexus", "Yuval Noah Harari")},
        {"status": "NONE", "latest": True, "createdAt": "2026-03-15T13:04:00Z", "book": _book("b5", "Untracked Book", "Nobody")},
        {"status": "WANTS_TO_READ", "latest": True, "createdAt": "2026-03-15T13:05:00Z", "book": _book("b6", "James", "Percival Everett")},
        {"status": "FINISHED", "latest": True, "createdAt": "2026-03-15T13:06:00Z", "book": {"id": "b7", "title": "Digital Fortress ", "authors": []}},
    ],
    "reviews": [
        {"book": {"id": "b1"}, "rating": 4.5, "text": None},
        {"book": {"id": "b2"}, "rating": 4, "text": None},
    ],
    "readDates": [
        {"book": _book("b3", "How to Hide an Empire", "Daniel Immerwahr"), "started": "2026-11-12T00:00:00Z", "finished": None},
        {"book": _book("b2", "The Wager", "David Grann"), "started": "2026-05-01T00:00:00Z", "finished": "2026-05-10T00:00:00Z"},
        # Import-time start date on a want-to-read book: the shelf status wins.
        {"book": _book("b4", "Nexus", "Yuval Noah Harari"), "started": "2026-03-15T00:00:00Z", "finished": None},
    ],
}


def render():
    return build_page(EXPORT, today=date(2026, 12, 6), created=date(2026, 12, 6), source_name="literal-test.json")


def test_only_safe_sections_are_used():
    assert SAFE_SECTIONS == ("library", "reviews", "readDates")
    page = render()
    assert EMAIL not in page
    assert "ewash" not in page


def test_one_row_per_book_and_statuses_land_in_the_right_sections():
    page = render()
    assert page.count("Chip War") == 2  # once under Highest rated, once under Finished
    assert "## Reading now\n\n- How to Hide an Empire — Daniel Immerwahr (started Nov 2026)\n\n" in page
    assert "## Want to read\n\n- James — Percival Everett\n- Nexus — Yuval Noah Harari\n\n" in page
    assert page.count("Nexus") == 1
    assert "Untracked Book" not in page


def test_missing_authors_fall_back_and_titles_are_stripped():
    page = render()
    assert "- Dan Brown — Digital Fortress\n" in page
    assert "Digital Fortress " not in page
    assert "Unknown author" not in page


def test_ratings_render_as_stars_sorted_high_to_low():
    page = render()
    rated = page.split("## Highest rated\n\n")[1].split("\n\n")[0].splitlines()
    assert rated == [
        "- Chip War — Chris Miller ★★★★½",
        "- The Wager — David Grann ★★★★",
    ]


def test_finish_dates_only_where_present_and_notes_are_honest():
    page = render()
    assert "The Wager ★★★★ (finished May 2026)" in page
    assert "Only 1 finished book has a real finish date" in page
    assert "Ratings exist for 2 books" in page
    assert "Don't guess when a book was read" in page


def test_frontmatter_and_counts():
    page = render()
    assert page.startswith("---\ntype: reading\n")
    assert "source: literal-test.json (exported 2026-12-05)" in page
    assert "6 books on the shelf, 3 finished." in page


def test_reading_directory_is_in_the_prompt():
    assert "vault/reading/reading-list.md" in list_vault_files()
