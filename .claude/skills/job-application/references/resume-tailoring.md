# Resume tailoring

The tailored resume is markdown that a script parses into a PDF, so its
structure is a contract, not a style preference. Get the structure wrong and the
build either drops a section silently or crashes.

## Start from the current resume

Copy `data/resume.md` into the application folder and edit the copy:

```bash
cp data/resume.md applications/<slug>/resume.md
```

Never edit `data/resume.md` itself. It is the live source Remy reads and the file
visitors download from the Streamlit sidebar, so a tailored variant written back
into it quietly reshapes the public resume for the sake of one application.

## The format contract

`scripts/build_resume_pdf.py` parses the markdown line by line. What it expects:

| Markdown | Becomes |
|---|---|
| `# Eric Washington` | Name |
| `## Director of Data Science` | Title, top right |
| Lines before the first section | Contact block (a leading emoji is stripped — Helvetica has no glyph) |
| `**ALL CAPS**` on its own line | A section heading. Must be entirely uppercase or it is not recognized. |
| `**Company**` then `*Location*` | A new employer. The location line must be italic. |
| `**Role Title**` then a plain line | A role under the current employer; that next line is its dates and must **not** be italic. |
| `- text` | A bullet on the current role |
| `**School**` then a plain line | Education entry; the next line is the degree |

`PROFESSIONAL SUMMARY`, `EXPERIENCE` and `EDUCATION` get bespoke layouts. Any
other all-caps section (`CERTIFICATIONS`, and anything you add) renders as a
generic list, and sections appear in the order they appear in the markdown.

Inline markup that works: `**bold**`, `*italic*`, `[text](url)`. The literal
string `REMY_LINK_PLACEHOLDER` is replaced at build time with a live link to the
deployed app, which is why the markdown never carries the URL.

**The trap:** an employer is distinguished from a role purely by whether the next
line is italic. An italic dates line turns a role into a phantom company and
scrambles the Experience section; a plain-text location line attaches bullets to
the wrong employer. When a section comes out wrong, check this first.

## Build it

```bash
cd /Users/ewashington/Desktop/github/resume-bot
uv run python scripts/build_resume_pdf.py applications/<slug>/resume.md \
  --out applications/<slug>/resume.pdf
```

It prints the body size it settled on. A one-page fit at 10.5pt means there is
room to say more; 8.2pt means it is packed and the next addition will fail.

## One page is enforced

The builder renders at seven progressively tighter type scales and keeps the
first that fits on one page. If even 8.2pt spills, it exits with
`does not fit on one page even at 8.2pt — cut a bullet or tighten the copy`.

That makes tailoring zero-sum: every bullet you add, you pay for by cutting one.
Treat the failure as a signal rather than something to fight — it means the
tailoring never made a real choice about what this company cares about. Cut the
bullet that matters least to *this* posting, don't shave adjectives off five
bullets to buy a line. A resume squeezed to 8.2pt to fit one extra claim reads
worse to a human than a clean one at 10pt.

## What may change, and what may not

**Fair game:**
- Bullet order within a role — lead with what this posting emphasizes.
- Which bullets survive, within the one-page budget.
- Rewording a bullet to use the posting's vocabulary for work Eric actually did,
  as long as the substance and the numbers are unchanged.
- The professional summary, which should be rewritten for most applications.
- Adding a `SKILLS` or similar section when a posting is keyword-screened —
  drawn from `[[skills/...]]` and `[[tools/...]]` pages, never invented.

**Fixed:**
- Company names, titles, dates, locations, education, certifications. Not
  negotiable, and a mismatch against LinkedIn is a real problem.
- Any figure's value. "+124% monthly recommendation revenue" does not become
  "over 100%" or "more than doubled" to fit — those are different claims, and
  one of them invites a question the vault cannot answer.
- The Remy link line. It is the single most distinctive thing on the page: a
  resume bot the candidate built, which demonstrates the work instead of
  describing it. Keep it.

## Two tests before a figure goes in a bullet

A number can be documented, correctly attributed, and genuinely his, and still be
wrong for a résumé. Both of these have to pass.

### Test 1: does it mean the right thing cold?

A reader meets the figure with no setup and no chance to ask a follow-up. If it
needs a sentence of explanation to land correctly, it is a talking point.

- **"Judge cost per article cut 63%"** ([[outcomes/eosl-judge-cost-cut]]). The
  point is that the evaluation gate made a cheaper model safe to adopt. Without
  that, it reads as cost-cutting, and "judge cost per article" needs explaining
  before it means anything. It is also a cost figure rather than a value figure:
  nobody's outcome improved.
- **"18 of 19 known contract totals matched exactly"**
  ([[outcomes/pitch-extraction-validation]]). The interesting part is that the one
  mismatch was a real pre-existing error the extraction surfaced. Without that, a
  reader does the arithmetic, lands on 95%, and wonders about the failure.

### Test 2: does every number have a noun attached in the same clause?

A figure needs a referent the reader can see without reaching backwards. This one
is easy to miss because the figure itself is fine — it is the construction that
breaks.

- **"the services behind it ran 452, 401 and 331 times in their first year"**
  ([[outcomes/automango-2026-usage]]) failed on three counts: which services, what
  counts as a run, and three numbers sharing one vague plural subject. Cut from
  both a résumé bullet and a cover letter for that reason.
- The same figures work once each is bound to its noun: *"the RFP extraction ran
  452 times in its first year."*

**The smell that predicts a test-2 failure: two or three figures in a list sharing
one subject.** That is where it always happens, because compression drops the
labels first and the numbers last, leaving the data and none of the meaning.

### Why the figures that do work, work

`+124% monthly recommendation revenue`, `8–10 people per RFP to about 4`,
`80,000 articles coded`, `two-thirds automated` — none of these are self-evidently
clearer than the ones above. Each one is bound to its noun **in the same clause**.
That is the whole difference.

### When a figure fails test 2, in order of preference

1. **Label it.** One number with a referent, if there is room.
2. **Cut to one.** *"The analytics agent ran 331 times in a partial first season."*
   One labelled number beats three bare ones.
3. **Move it to `interview-prep.md`.** If neither fits, it is a talking point, and
   it is also a good Remy answer to a specific question.

Neither test is about provenance — every figure named here is documented. These
are judgments about what survives compression. `references/evidence-rules.md`
handles whether a claim is true; this handles whether it still communicates.

## Pulling better bullets from the vault

The resume's bullets are compressed to the point of losing specifics the vault
still has. When a posting cares about something a bullet mentions only in
passing, go to the project page and rebuild that bullet with the detail that
matters here.

The End-of-Section Links bullet is the clearest example: the resume lists the
clinical stack, while `[[projects/end-of-section-links]]` also has the Claude
judge on Bedrock, the four-tier candidate generation, the eval-gated Opus→Sonnet
swap that cut judge cost 63% (`[[outcomes/eosl-judge-cost-cut]]`), and ECS
Fargate deployment. For an LLM-infrastructure role, the cost-gated model swap is
a far better bullet than the entity-linking stack. Same project, different
evidence.

Check `[[outcomes/...]]` provenance before promoting a number into a bullet —
`references/evidence-rules.md` explains the markers. A bullet is the worst place
to debut a shaky figure, because it is the thing an interviewer reads aloud.
