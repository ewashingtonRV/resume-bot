"""Build data/resume.pdf from data/resume.md — the PDF the Streamlit sidebar serves.

data/resume.md is the single source of truth: Remy reads the markdown, visitors
download the PDF, so the PDF is generated rather than hand-maintained. Re-run
after every resume.md edit, then publish with scripts/upload_content.py.

Usage:
    uv run python scripts/build_resume_pdf.py                  # -> data/resume.pdf
    uv run python scripts/build_resume_pdf.py --out /tmp/r.pdf [--remy-url URL]

REMY_LINK_PLACEHOLDER in the markdown becomes a live link to the deployed app,
so the model-facing copy never carries the URL. The résumé must stay one page:
the layout is rendered at successively tighter type sizes and the first size
that fits on a single page wins. If even the tightest misses, the build fails
rather than quietly shipping a two-page résumé.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    HRFlowable,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = REPO_ROOT / "data" / "resume.md"
DEFAULT_OUT = REPO_ROOT / "data" / "resume.pdf"

REMY_PLACEHOLDER = "REMY_LINK_PLACEHOLDER"
DEFAULT_REMY_URL = "https://re-5ca3fbe9b89443be83f6e4f42d4176a6.ecs.us-east-2.on.aws/"

INK = colors.HexColor("#1A1A1A")
MUTED = colors.HexColor("#555555")
RULE = colors.HexColor("#B0B0B0")
ACCENT = colors.HexColor("#1F4E79")

# Tried in order; the first that renders on one page is kept.
TYPE_SCALES = (
    {"body": 10.5, "lead": 13.2, "gap": 9.5},
    {"body": 10.0, "lead": 12.5, "gap": 8.0},
    {"body": 9.5, "lead": 11.8, "gap": 7.0},
    {"body": 9.2, "lead": 11.3, "gap": 6.0},
    {"body": 9.0, "lead": 10.9, "gap": 5.0},
    {"body": 8.6, "lead": 10.4, "gap": 4.0},
    {"body": 8.2, "lead": 9.9, "gap": 3.0},
)


# --------------------------------------------------------------------------
# Parsing resume.md.
# --------------------------------------------------------------------------

@dataclass
class Role:
    title: str = ""
    dates: str = ""
    bullets: list[str] = field(default_factory=list)


@dataclass
class Job:
    company: str = ""
    location: str = ""
    roles: list[Role] = field(default_factory=list)


@dataclass
class Resume:
    name: str = ""
    title: str = ""
    contact: list[str] = field(default_factory=list)
    summary: list[str] = field(default_factory=list)
    jobs: list[Job] = field(default_factory=list)
    education: list[tuple[str, str]] = field(default_factory=list)
    generic: dict[str, list[str]] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)


SUMMARY, EXPERIENCE, EDUCATION = "PROFESSIONAL SUMMARY", "EXPERIENCE", "EDUCATION"
LAID_OUT = (SUMMARY, EXPERIENCE, EDUCATION)


BOLD_LINE = re.compile(r"^\*\*(.+?)\*\*$")
ITALIC_LINE = re.compile(r"^\*(.+?)\*$")
LEADING_SYMBOL = re.compile(r"^[^\w\[*]+\s*")


def _strip_symbol(text: str) -> str:
    """Drop a leading emoji — Helvetica has no glyph for one."""
    return LEADING_SYMBOL.sub("", text)


def parse_resume(md: str) -> Resume:
    lines = [ln.rstrip() for ln in md.splitlines()]
    resume = Resume()
    section = ""

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line == "---":
            continue

        if line.startswith("## "):
            resume.title = line[3:].strip()
            continue
        if line.startswith("# "):
            resume.name = line[2:].strip()
            continue

        bold = BOLD_LINE.match(line)
        if bold and bold.group(1).isupper():
            section = bold.group(1)
            if section not in resume.order:
                resume.order.append(section)
            if section not in LAID_OUT:
                resume.generic.setdefault(section, [])
            continue

        if section == SUMMARY:
            resume.summary.append(_strip_symbol(line))
        elif section == EXPERIENCE:
            if bold:
                # A company is the bold line followed by its *location*; a role
                # is the bold line followed by its dates.
                nxt = lines[i].strip() if i < len(lines) else ""
                if ITALIC_LINE.match(nxt):
                    resume.jobs.append(Job(company=bold.group(1), location=ITALIC_LINE.match(nxt).group(1)))
                    i += 1
                else:
                    resume.jobs[-1].roles.append(Role(title=bold.group(1), dates=nxt))
                    i += 1
            elif line.startswith("- "):
                resume.jobs[-1].roles[-1].bullets.append(line[2:].strip())
        elif section == EDUCATION:
            if bold:
                degree = lines[i].strip() if i < len(lines) else ""
                resume.education.append((bold.group(1), degree))
                i += 1
        elif section in resume.generic:
            resume.generic[section].append(line[2:].strip() if line.startswith("- ") else line)
        elif not section:
            resume.contact.append(_strip_symbol(line))

    return resume


# --------------------------------------------------------------------------
# Markdown inline -> ReportLab markup.
# --------------------------------------------------------------------------

LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def inline(text: str, remy_url: str) -> str:
    text = text.replace(REMY_PLACEHOLDER, f"[{remy_url}]({remy_url})")
    out = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    out = LINK.sub(rf'<link href="\2" color="{ACCENT.hexval()}">\1</link>', out)
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    out = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", out)
    return out


# --------------------------------------------------------------------------
# Layout.
# --------------------------------------------------------------------------

def _styles(scale: dict[str, float]) -> dict[str, ParagraphStyle]:
    body, lead = scale["body"], scale["lead"]
    return {
        "name": ParagraphStyle("name", fontName="Helvetica-Bold", fontSize=body + 10.5,
                               leading=body + 12, textColor=INK),
        "role_head": ParagraphStyle("role_head", fontName="Helvetica", fontSize=body + 1.5,
                                    leading=body + 12, textColor=MUTED, alignment=2),
        "contact": ParagraphStyle("contact", fontName="Helvetica", fontSize=body - 0.5,
                                  leading=lead, textColor=MUTED),
        "section": ParagraphStyle("section", fontName="Helvetica-Bold", fontSize=body,
                                  leading=lead, textColor=ACCENT, spaceAfter=1.5),
        "summary": ParagraphStyle("summary", fontName="Helvetica", fontSize=body,
                                  leading=lead, textColor=INK, alignment=TA_JUSTIFY),
        "note": ParagraphStyle("note", fontName="Helvetica", fontSize=body,
                               leading=lead, textColor=INK),
        "company": ParagraphStyle("company", fontName="Helvetica-Bold", fontSize=body + 0.5,
                                  leading=lead, textColor=INK),
        "place": ParagraphStyle("place", fontName="Helvetica", fontSize=body - 0.5,
                                leading=lead, textColor=MUTED, alignment=2),
        "job": ParagraphStyle("job", fontName="Helvetica-Bold", fontSize=body,
                              leading=lead, textColor=INK),
        "dates": ParagraphStyle("dates", fontName="Helvetica", fontSize=body - 0.5,
                                leading=lead, textColor=MUTED, alignment=2),
        "bullet": ParagraphStyle("bullet", fontName="Helvetica", fontSize=body, leading=lead,
                                 textColor=INK, bulletFontSize=body, bulletIndent=2,
                                 leftIndent=11, spaceAfter=0.8),
        "school": ParagraphStyle("school", fontName="Helvetica-Bold", fontSize=body,
                                 leading=lead, textColor=INK),
        "degree": ParagraphStyle("degree", fontName="Helvetica", fontSize=body,
                                 leading=lead, textColor=MUTED, alignment=2),
    }


def _two_column(left: Paragraph, right: Paragraph, width: float) -> Table:
    """One line of the résumé with a left label and a right-aligned detail."""
    table = Table([[left, right]], colWidths=[width * 0.63, width * 0.37])
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "BOTTOM"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    return table


def build_story(resume: Resume, scale: dict[str, float], width: float, remy_url: str) -> list:
    st = _styles(scale)
    gap = scale["gap"]
    md = lambda text: inline(text, remy_url)  # noqa: E731

    def section(heading: str) -> list:
        return [
            Spacer(1, gap),
            Paragraph(heading, st["section"]),
            HRFlowable(width="100%", thickness=0.6, color=RULE, spaceBefore=0, spaceAfter=gap * 0.5),
        ]

    story: list = [
        _two_column(Paragraph(resume.name, st["name"]),
                    Paragraph(md(resume.title), st["role_head"]), width),
        Spacer(1, 2),
        Paragraph("  |  ".join(md(c) for c in resume.contact), st["contact"]),
    ]

    for heading in resume.order:
        story += section(heading)

        if heading == SUMMARY:
            for n, para in enumerate(resume.summary):
                story.append(Paragraph(md(para), st["summary" if n == 0 else "note"]))
                story.append(Spacer(1, gap * 0.4))

        elif heading == EXPERIENCE:
            for n, job in enumerate(resume.jobs):
                if n:
                    story.append(Spacer(1, gap * 0.6))
                story.append(_two_column(Paragraph(md(job.company), st["company"]),
                                         Paragraph(md(job.location), st["place"]), width))
                for role in job.roles:
                    story.append(_two_column(Paragraph(md(role.title), st["job"]),
                                             Paragraph(md(role.dates), st["dates"]), width))
                    story.append(Spacer(1, 1.5))
                    for text in role.bullets:
                        story.append(Paragraph(md(text), st["bullet"], bulletText="\u2022"))

        elif heading == EDUCATION:
            for school, degree in resume.education:
                story.append(_two_column(Paragraph(md(school), st["school"]),
                                         Paragraph(md(degree), st["degree"]), width))

        else:
            for text in resume.generic[heading]:
                story.append(Paragraph(md(text), st["bullet"], bulletText="\u2022"))

    return story


def render(resume: Resume, scale: dict[str, float], remy_url: str) -> tuple[bytes, int]:
    """Render at one type scale. Returns the PDF bytes and the page count."""
    buf = BytesIO()
    margin = 0.5 * inch
    width = LETTER[0] - 2 * margin
    doc = BaseDocTemplate(
        buf, pagesize=LETTER,
        leftMargin=margin, rightMargin=margin, topMargin=margin, bottomMargin=margin,
        title=f"{resume.name} — Resume", author=resume.name,
    )
    frame = Frame(margin, margin, width, LETTER[1] - 2 * margin, id="body",
                  leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    pages = 0

    def count(canvas: pdfcanvas.Canvas, _doc) -> None:
        nonlocal pages
        pages = max(pages, canvas.getPageNumber())

    doc.addPageTemplates([PageTemplate(id="resume", frames=[frame], onPage=count)])
    doc.build(build_story(resume, scale, width, remy_url))
    return buf.getvalue(), pages


def build(source: Path, remy_url: str) -> tuple[bytes, dict[str, float]]:
    resume = parse_resume(source.read_text(encoding="utf-8"))
    for scale in TYPE_SCALES:
        pdf, pages = render(resume, scale, remy_url)
        if pages == 1:
            return pdf, scale
    raise SystemExit(
        f"{source} does not fit on one page even at {TYPE_SCALES[-1]['body']}pt — "
        "cut a bullet or tighten the copy."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", nargs="?", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--remy-url", default=os.getenv("REMY_APP_URL", DEFAULT_REMY_URL))
    args = parser.parse_args()

    if not args.source.is_file():
        raise SystemExit(f"No résumé markdown at {args.source}")

    pdf, scale = build(args.source, args.remy_url)
    args.out.write_bytes(pdf)
    print(f"wrote {args.out} ({len(pdf):,} bytes, 1 page, {scale['body']}pt body)", file=sys.stderr)


if __name__ == "__main__":
    main()
