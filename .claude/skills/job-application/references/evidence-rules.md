# Evidence rules

How to read the vault's provenance system, and what Eric's record may and may not
be made to say. Read this before writing any application prose.

## Why this matters more than it looks

Every number in the vault has a different kind of backing behind it. Some are
measured in a case study. Some appear only on the resume and nowhere else. Some
are Eric's own recollection with no calculation recorded. A reader of the vault
cannot tell these apart without the markers — which is precisely why the markers
exist, and why flattening them into one confident voice is the failure mode this
skill is built to avoid.

The practical test: **if a hiring manager asked "where does that number come
from?", could Eric answer without flinching?** If a claim would need a hedge or
an apology in that moment, it should not be stated flatly in a cover letter.

## The markers

**Frontmatter `status:` / `provenance:`**

| Value | What it means for an application |
|---|---|
| `documented` | A source on disk supports it. Safe to state plainly. |
| `documented-qualitative` | Real and sourced, but no number attached. State the outcome, don't attach a figure. |
| `documented-verbal` | Eric described it; a partial paper trail exists. Usable; don't present as measured. |
| `resume-only` | Appears on the resume and nowhere else. See below. |
| `active` / `in-progress` | Live work. Say "building" or "in production", check the page for which. |
| `stub` | Thin page. Go to `vault/sources/` or ask Eric before leaning on it. |

**`## ⚠️ Flags` sections** (the most common marker, on ~11 pages). Bulleted
caveats: which figures are Eric-attributed, where two conflicting designs are on
file, what is illustrative placeholder data, and what Eric's actual role was.
Read the whole section before writing about that project — these are where the
"don't describe the tracker as a sheet or a database without asking" class of
correction lives.

**`## Caveats`** — same purpose, used on outcome pages. The RFP pipeline page's
caveats are the ones most likely to matter, since that outcome is the resume's
headline.

**`Eric-attributed`** — his own estimate, no recorded calculation. The ~$250K/yr
ad-tag figure is the example. Usable in conversation as his estimate; do not
present as a measured result.

**`TODO(gap)`** — a known hole, on ten-odd pages. If one sits exactly where a
posting's requirement lands, that is worth telling Eric about directly.

**`sources:` frontmatter** — the actual files behind the page. When a claim is
load-bearing for an application, read the source, not just the wiki page.

## The resume-only problem

`[[outcomes/tagging-ad-sales-10m]]` — the ~$10M ad sales figure — is the clearest
case: the tagging product is thoroughly documented, the dollar attribution has no
source at all. Eric already puts it on his resume, so it is not yours to remove.
But it should not be amplified: don't make it the opening line of a cover letter,
don't build the fit verdict on it, and don't invent a sibling figure ("which drove
similar gains across...") beside it. Treat resume-only numbers as inherited, not
as ammunition.

## Standing editorial rules

These are Eric's decisions about his own record. They hold across every
application unless he says otherwise for a specific one.

- **Forward Deployed Engineering is the headline.** `[[skills/forward-deployed-engineering]]`
  is the framing he leads with: translating business problems into technical
  solutions, stakeholder discovery, scoping, thought partner between engineering
  and non-technical leadership. Unless a posting is explicitly and narrowly a
  research or modeling role, this is the spine of the story.
- **No hours-saved numbers for the RFP pipeline.** Earlier per-service estimates
  were retired from the wiki deliberately because they had no documented basis.
  The impact is stated as task automation and staffing per RFP — fully manual to
  two-thirds automated, 8–10 people to about 4 — never as hours or FTEs saved.
  (`[[outcomes/aq-hours-saved]]` is a separate, documented case and is fine.)
- **People per RFP is about 4, not 3.** The resume said 3 until December 2026.
  Four is correct.
- **Never call anything "Jarvis."** It is not the name of anything and he does
  not want the comparison.
- **RaaS and MTE stay de-emphasized.** Both are real and documented, but the
  business they served was cut before scale, so neither has business metrics.
  They are fine as evidence of platform and clinical-NLP depth; they are poor
  choices for a headline, because the obvious follow-up question has no good
  answer.
- **Two things are called "in-text links."** Smart Links (2023, dictionary-and-
  rules, pre-LLM, BSTS-measured) and End-of-Section Links (2026, clinical coding
  plus a Claude judge). Name which one you mean; conflating them reads as someone
  who does not know their own work.

## When a requirement has no evidence

Tell Eric. In `fit.md`, under Gaps, and in the verdict if it is disqualifying.

What not to do: fill the hole with adjacent experience stated as if it were the
thing asked for, or soften the posting's requirement until it matches what he
has. Both produce an application that gets a screen it then fails.

What helps instead: say whether it is a real gap or a vocabulary mismatch, and
give him the honest sentence he could say out loud in a screen — "I haven't run
a team that size, but I grew this one from myself to seven and the scaling
problems I hit were X" is a usable answer. A fabricated claim is not.
