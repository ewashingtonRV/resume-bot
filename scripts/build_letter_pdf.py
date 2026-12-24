"""Build a cover-letter PDF from an application's cover-letter.md.

The markdown holds three things: a heading, the letter itself between two `---`
rules, and a `## Notes` section written for Eric. Only the middle part is the
letter, so only the middle part is rendered — the notes are internal reasoning and
must never reach a recipient.

Typography deliberately matches scripts/build_resume_pdf.py (same Helvetica, ink,
accent and margins) so the resume and letter read as one set of documents.

Usage:
    uv run python scripts/build_letter_pdf.py applications/<slug>/cover-letter.md
    uv run python scripts/build_letter_pdf.py <in.md> --out <out.pdf> --date 2026-12-23

Paragraphs are separated by blank lines. A trailing line that is just a name is
treated as the sign-off and spaced accordingly. Unlike the résumé, a letter is
allowed to run to a second page rather than failing — but it warns, because a
cover letter over one page generally is not read.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from io import BytesIO
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    PageTemplate,
    Paragraph,
    Spacer,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

# Matched to build_resume_pdf.py so the two documents look like a pair.
INK = colors.HexColor("#1A1A1A")
MUTED = colors.HexColor("#555555")
RULE = colors.HexColor("#B0B0B0")
ACCENT = colors.HexColor("#1F4E79")

NAME = "Eric Washington"
CONTACT = "washe97@gmail.com  ·  linkedin.com/in/eric-washington-111a935a"

LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def letter_body(md: str) -> list[str]:
    """Return the letter's paragraphs: the text between the first two `---` rules."""
    lines = md.splitlines()
    rules = [i for i, ln in enumerate(lines) if ln.strip() == "---"]
    if len(rules) < 2:
        raise SystemExit(
            "Could not find the letter body. Expected it between two '---' lines, "
            "with the internal notes after the second."
        )
    chunk = "\n".join(lines[rules[0] + 1 : rules[1]]).strip()
    if not chunk:
        raise SystemExit("The letter body between the '---' rules is empty.")
    return [" ".join(p.split()) for p in re.split(r"\n\s*\n", chunk) if p.strip()]


def inline(text: str) -> str:
    out = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    out = LINK.sub(rf'<link href="\2" color="{ACCENT.hexval()}">\1</link>', out)
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    out = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", out)
    return out


def build(paragraphs: list[str], when: str) -> tuple[bytes, int]:
    margin = 0.9 * inch
    width = LETTER[0] - 2 * margin
    buf = BytesIO()
    doc = BaseDocTemplate(
        buf, pagesize=LETTER,
        leftMargin=margin, rightMargin=margin, topMargin=margin, bottomMargin=margin,
        title=f"{NAME} — Cover Letter", author=NAME,
    )
    frame = Frame(margin, margin, width, LETTER[1] - 2 * margin, id="body",
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    pages = 0

    def count(canvas, _doc) -> None:
        nonlocal pages
        pages = max(pages, canvas.getPageNumber())

    doc.addPageTemplates([PageTemplate(id="letter", frames=[frame], onPage=count)])

    st_name = ParagraphStyle("name", fontName="Helvetica-Bold", fontSize=20,
                             leading=23, textColor=INK)
    st_meta = ParagraphStyle("meta", fontName="Helvetica", fontSize=9.5,
                             leading=13, textColor=MUTED)
    st_body = ParagraphStyle("body", fontName="Helvetica", fontSize=10.5,
                             leading=15.2, textColor=INK, spaceAfter=10)
    st_sign = ParagraphStyle("sign", fontName="Helvetica", fontSize=10.5,
                             leading=15.2, textColor=INK)

    story = [
        Paragraph(NAME, st_name),
        Spacer(1, 3),
        Paragraph(CONTACT, st_meta),
        Spacer(1, 7),
        HRFlowable(width="100%", thickness=0.6, color=RULE, spaceAfter=13),
        Paragraph(when, st_meta),
        Spacer(1, 13),
    ]

    # A short final paragraph that is just the name is the sign-off.
    sign_off = None
    if paragraphs and len(paragraphs[-1].split()) <= 4 and paragraphs[-1].rstrip(".") == NAME:
        sign_off = paragraphs.pop()

    for para in paragraphs:
        story.append(Paragraph(inline(para), st_body))
    if sign_off:
        story.append(Spacer(1, 6))
        story.append(Paragraph(inline(sign_off), st_sign))

    doc.build(story)
    return buf.getvalue(), pages


STAMP_PREFIX = "*Build:"


def stamp_markdown(source: Path, words: int, pages: int, when: str) -> bool:
    """Write the build facts back into the markdown, so the pair cannot drift.

    Word count and page count are derived from the letter, and a derived number
    maintained by hand in two places will eventually disagree with itself. The
    builder is the authority, so it records them. Returns True if the file changed.
    """
    line = (f"{STAMP_PREFIX} {words} words, {pages} page{'s' if pages != 1 else ''}, "
            f"built {when}. Maintained by scripts/build_letter_pdf.py; do not edit by hand.*")
    lines = source.read_text(encoding="utf-8").splitlines()

    for i, existing in enumerate(lines):
        if existing.startswith(STAMP_PREFIX):
            if existing == line:
                return False
            lines[i] = line
            break
    else:
        # No stamp yet: place it just after the H1 title.
        at = next((i for i, l in enumerate(lines) if l.startswith("# ")), -1) + 1
        lines.insert(at, "")
        lines.insert(at + 1, line)

    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="Path to cover-letter.md")
    ap.add_argument("--out", type=Path, help="Output PDF (default: alongside the markdown)")
    ap.add_argument("--date", default=date.today().strftime("%B %-d, %Y"),
                    help="Date line on the letter")
    ap.add_argument("--no-stamp", action="store_true",
                    help="Don't write the word/page count back into the markdown")
    args = ap.parse_args()

    if not args.source.is_file():
        raise SystemExit(f"No cover letter at {args.source}")
    out = args.out or args.source.with_suffix(".pdf")

    paragraphs = letter_body(args.source.read_text(encoding="utf-8"))
    words = sum(len(p.split()) for p in paragraphs)
    pdf, pages = build(paragraphs, args.date)

    # Stamp the markdown first, then write the PDF, so the PDF is always the
    # newer file. Otherwise an mtime check reports the pair as out of sync every
    # time, which trains people to ignore it.
    stamped = False
    if not args.no_stamp:
        stamped = stamp_markdown(args.source, words, pages, date.today().isoformat())

    out.write_bytes(pdf)

    print(f"wrote {out} ({len(pdf):,} bytes, {pages} page{'s' if pages != 1 else ''}, "
          f"{words} words)", file=sys.stderr)
    if stamped:
        print(f"  updated {args.source} with the build stamp", file=sys.stderr)
    if pages > 1:
        print("  warning: a cover letter over one page generally does not get read — "
              "consider trimming.", file=sys.stderr)


if __name__ == "__main__":
    main()
