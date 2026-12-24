---
name: job-application
description: Researches a company, then turns a job posting into a fit-and-gap analysis, a tailored one-page resume, a cover letter, screener answers and interview prep — every claim grounded either in Eric's vault/ career wiki or in a dated, sourced research finding. Use this whenever Eric mentions a job posting, a role he is considering, a company he wants to apply to or research, a recruiter who reached out, tailoring or rewriting his resume for a specific role, writing a cover letter, answering application or screener questions, preparing for a screen or interview, or asking whether he is a fit for something — even when he just pastes a URL or a block of job-description text with no instructions attached. Also use it in reverse: deciding whether a role is worth applying to at all, or working out which projects and outcomes to lead with for a particular company.
---

# Job Application

## What this is for

`vault/` is a provenance-tracked career wiki: every project, skill, tool and
outcome page records where its claims came from and how solid they are. Job
applications are exactly where that discipline tends to collapse — a bullet
quietly rounds "about 4 people per RFP" back down to 3, a cover letter asserts a
dollar figure the vault flags as resume-only, an enthusiastic paragraph invents a
technology Eric has never shipped. Any of those can surface in an interview as a
thing he cannot back up, which is worse than a weaker but true claim.

So the rule underneath everything here: **the vault is the only source of claims
about Eric, and its provenance markers are load-bearing.** Claims about the
*company* come from research, and carry the same burden — a URL and a date, or
they don't get written. When evidence is thin on either side, say so to Eric
rather than papering over it in the draft. He can decide what to stretch; you
should not decide for him.

Read `references/evidence-rules.md` before writing any prose for an application.
It covers how to read provenance, the standing editorial rules about Eric's
record, and what to do when a requirement has no backing.

## This skill does not apply to jobs

Everything here produces files on disk for Eric to read, edit and send himself.
Nothing in this skill submits an application, uploads a resume, fills an
application form, emails a recruiter, or logs into a job board or an applicant
tracking system. Pressing send is his decision every time, and he will often want
to edit the drafts first.

This needs saying because of `claude-in-chrome`, which this skill recommends for
reading postings stuck behind a bot wall. It drives Eric's real logged-in browser
and is perfectly capable of filling and submitting a form, so the limit has to be
explicit rather than inferred from context: **use it to read a page, never to
fill in or submit an application.** If getting at a posting appears to require
anything beyond loading and reading it — a login, a form, an "Apply" button —
stop and hand it back to Eric rather than clicking through on his behalf.

## Orientation

Start every application by reading `vault/index.md`. It is the catalog of every
page with a one-line summary each, which is the cheapest way to find the right
evidence without grepping blindly. From there, follow the wiki links that look
relevant — `[[projects/...]]` for what was built, `[[outcomes/...]]` for results
and their provenance, `[[skills/...]]` for how a discipline is framed,
`[[tools/...]]` to confirm he actually used a technology.

`vault/eric-washington.md` is the hub: timeline, education, certifications,
headline outcomes. `vault/qa/` holds answers to questions that have already been
asked about a project — often the best raw material for screener answers, because
the framing has been road-tested.

## Workflow

### 1. Get the posting onto disk

Eric will usually hand you a URL. Read `references/fetching-postings.md` — the
order you try things in matters a lot here, and the obvious approach is usually
the wrong one.

The short version: **if the URL contains `?gh_jid=`, it is Greenhouse**, however
company-branded the page looks, and the bundled script gets the real posting plus
the actual application questions in one call:

```bash
python .claude/skills/job-application/scripts/fetch_greenhouse.py \
  "<posting url>" --out applications/<slug>/posting.md
```

(It needs `boards-api.greenhouse.io` in the Bash call's `allowed_domains`.)

Otherwise try WebFetch, and check what came back: a careers page that renders the
job body client-side returns a shell with no requirements in it and still reports
success, so a fetch is only a success if you can see responsibilities and
qualifications. When a page that matters is walled off, `claude-in-chrome` drives
Eric's real logged-in Chrome — for reading the posting only, never for
interacting with an application form. Failing that, ask him to paste the text.

Do not reconstruct a posting from the company's careers index, a cached copy, an
aggregator's summary, or what the role title implies. A tailored application built
on a guessed posting is worse than no tailoring, because every judgment downstream
inherits the error and none of them look wrong.

Either way, save the posting verbatim to `posting.md` before doing anything else.
Postings get edited and pulled, so the saved copy is the only thing that makes a
later "why did we think this was a fit?" answerable.

### 2. Research the company

Read `references/company-research.md` and follow it. It produces `research.md`
and `interview-prep.md`, and it has a strict sourcing discipline because
confident error about a company is easier to commit and more embarrassing than
any resume slip.

This runs before the fit analysis for one reason: **to decide how to frame, not
whether to apply.** A company whose engineering blog is all retrieval and evals
should see different projects lead than one whose blog is all workflow
automation, and that call has to be made before step 4 picks its angles. The
verdict itself stays driven by requirements versus evidence — company news does
not vote on it.

### 3. Extract the requirements

Pull the posting apart into a list of discrete, checkable requirements. Keep the
posting's own wording for each one — paraphrasing early is how "10+ years leading
ML teams" becomes a comfortable "experience with ML teams."

Separate hard requirements from soft ones, and note which are explicitly marked
required vs. preferred. Years-of-experience numbers, specific degrees, named
technologies, management scope (team size, reporting level) and location/visa
terms are the ones most likely to be screened on mechanically, so they deserve
their own attention.

### 4. Map requirements to evidence

For each requirement, find the vault pages that speak to it and rate the match:

- **Strong** — a vault page directly demonstrates it, with specifics.
- **Partial** — adjacent or smaller-scale experience; real but a reach to claim flatly.
- **None** — nothing in the vault supports it.

Cite the actual page for every Strong and Partial, using the wiki-link form
(`[[outcomes/sdapi-lift]]`), so Eric can click through in Obsidian and check your
reasoning. A rating without a citation is an opinion, and he has his own.

Resist the pull toward grading generously. A map where everything is Strong tells
him nothing and will not survive a real screen. The gaps are the most useful
output here — they tell him what to prepare for, and sometimes that the role is
not worth the hour it takes to apply.

### 5. Write the outputs

**Nothing Eric sends names a weakness.** The résumé and the cover letter make the
positive case and stop: no gaps, no caveats, no pre-emptive honesty, not even as a
single qualifying clause. Gaps belong in `fit.md` and `interview-prep.md`, which
are internal and exist precisely so he is never caught out by one. Rate
requirements honestly there, including the ones rated None.

Produce all of these unless Eric asks for a subset. They build on each other: the
research decides the framing, the fit map decides which evidence the resume
reorders toward, and the resume's emphasis sets what the cover letter expands on.

- **`fit.md`** — the analysis. Template below.
- **`resume.md`** + **`resume.pdf`** — tailored, one page. See
  `references/resume-tailoring.md` for the format contract and build command; the
  markdown is parsed by a script, so the structure is not free-form.
- **`cover-letter.md`** + **`cover-letter.pdf`** — see
  `references/writing-voice.md` for the register, the paragraph shape, tone
  calibration by company type, and what to do when the fit is awkward (applying
  below his level, or changing function — both get worse when left for the
  interviewer to raise). Its first paragraph is where research earns its keep, and
  anything that reads like a prose version of a résumé bullet should be cut. Run
  the redundancy pass in that reference before building the PDF; first drafts
  reliably say the same two or three things in several different ways. Always render the PDF too; Eric sends the PDF, so a letter that exists
  only as markdown is unfinished:

  ```bash
  uv run python scripts/build_letter_pdf.py applications/<slug>/cover-letter.md
  ```
- **`screener.md`** — drafted answers to the posting's application questions. If
  the posting lists none, draft the ones this company will almost certainly ask
  (why this company, why leaving, the management-scope question, the
  hardest-technical-problem question) and label the file as anticipated rather
  than actual.
- **`interview-prep.md`** — produced in step 2, revisited here once the gaps from
  step 4 are known, so the "likely questions for him" section reflects them.

## Output location

Everything for one application goes in `applications/<company>-<role-slug>/`,
lowercase with hyphens — `applications/anthropic-forward-deployed-engineer/`. One
folder per application keeps the posting next to what was written from it, so a
later "what did I actually send Anthropic?" has an answer.

```
applications/<company>-<role-slug>/
├── posting.md         verbatim, fetched or pasted
├── research.md        findings, every one sourced and dated
├── fit.md             requirement map and verdict
├── resume.md          tailored
├── resume.pdf         built from resume.md
├── cover-letter.md    the letter; internal notes live below the second `---`
├── cover-letter.pdf   built from it, body only — notes never reach a recipient
├── screener.md
└── interview-prep.md
```

Create `applications/` if it does not exist. It is already gitignored — these
folders hold draft salary numbers and candid gap assessments, and this repo is
public.

**Markdown and PDF ship as a pair.** Every edit to `resume.md` or
`cover-letter.md` is followed by rebuilding its PDF, in the same turn. Eric sends
the PDF, so an edited markdown with a stale PDF means the change did not happen as
far as the application is concerned. The reverse too: never hand-edit a number in
the markdown that the builder computes.

`scripts/build_letter_pdf.py` writes a `*Build: N words, N page...*` line back into
the letter's markdown for exactly this reason. Word and page counts are derived
values, and a derived value maintained by hand in two places will eventually
disagree with itself. Leave that line to the script.

To check nothing has drifted:

```bash
python3 -c "
from pathlib import Path
for md in sorted(Path('applications').rglob('*.md')):
    pdf = md.with_suffix('.pdf')
    if pdf.exists() and pdf.stat().st_mtime < md.stat().st_mtime:
        print('STALE:', md)
"
```

Never write to `data/resume.md`. That file is the live source of truth Remy reads
and visitors download from the Streamlit sidebar; a tailored variant overwriting
it silently reshapes the public resume for one application. Tailored resumes live
in the application folder only.

## Fit analysis template

Use this structure. It front-loads the verdict because the most common reason to
run this skill is deciding whether to spend the evening applying.

```markdown
# Fit: <Role> at <Company>

**Posting:** <url>
**Assessed:** <YYYY-MM-DD>

## Verdict

<Two or three sentences: apply / apply with caveats / skip, and the single
biggest reason. Name the strongest angle and the most dangerous gap.>

## Requirement map

| Requirement (posting's words) | Evidence | Strength |
|---|---|---|
| "..." | [[projects/...]] — what specifically matches | Strong |
| "..." | [[skills/...]] — what matches, what doesn't | Partial |
| "..." | — | None |

## Gaps

<Each None and the weaker Partials. For each: whether it is a real gap or a
vocabulary mismatch, and what Eric could honestly say about it in a screen.>

## Angles to lead with

<The two or three pieces of evidence this particular company will care about
most, and why — tied to what the posting emphasizes and what the technical read
in research.md found, not to what is most impressive in general.>
```

## Judgment calls worth making

**Vocabulary mismatches are not gaps.** Postings ask for "LLMOps", "agentic
systems", "platform engineering", "solutions architecture" — all things the vault
documents under different names. Check what the work actually was before rating a
requirement None. `[[skills/forward-deployed-engineering]]` in particular covers
ground that postings label a dozen different ways.

**The headline depends on the company.** The same career reads as an ML/recsys
career, a clinical-NLP career, or a forward-deployed-engineering career depending
on which projects lead. Pick based on what the posting emphasizes and what
research found. `references/evidence-rules.md` has the standing guidance on how
Eric wants his record framed by default.

**Flag the mechanical screens early.** If the posting demands a specific degree
Eric does not have, a visa status, an onsite location, or a seniority band clearly
below or above his, say so in the verdict rather than burying it in the
requirement table. It changes whether the rest of the work is worth doing.

**One page, always.** The PDF builder fails rather than shipping two pages, so
tailoring is a zero-sum reordering: every bullet added means one cut. That
constraint is useful — it forces a real decision about what this company cares
about.
