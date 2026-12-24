# Company research

Runs before the fit analysis. Produces `research.md` (findings, sourced) and
`interview-prep.md` (what to read before a screen).

## What this is for, and what it is not for

Three jobs: an honest **technical read** on how the company builds, **quotable
material** for the cover letter's opening paragraph, and **interview prep**.

It is deliberately *not* a due-diligence pass. Don't go hunting for layoffs,
runway, down rounds or Glassdoor sentiment — that is a different research product
and Eric did not ask for it. The fit verdict stays driven by requirements versus
vault evidence, not by company news.

The one exception: if something material falls into your lap while scanning news
— an acquisition, a mass layoff, the team in the posting being publicly
restructured — say it once, plainly, in a `## Worth knowing` line at the end of
`research.md`. Dropping it silently because it was out of scope would be absurd.
Don't expand it into an investigation.

## Why it runs first

Not to decide whether to apply — to decide how to frame. A company whose
engineering blog is all retrieval and evals should see a different lead project
than one whose blog is all agent orchestration, and that choice has to be made
before the fit analysis picks its "angles to lead with." Research informs
emphasis; it does not override the requirement map.

## The provenance problem

This is the part most likely to go wrong, so read it before fetching anything.

The rest of this skill is built on never asserting a claim about Eric that
cannot be traced. Research introduces a second class of claims — about the
company, pulled from the open internet — where confident error is much easier.
"I saw you just launched X" lands as *less* prepared than saying nothing at all
when X shipped two years ago, was a different company, or never existed.

So company facts carry the same discipline as vault claims:

- **Every fact gets a URL and a retrieval date.** No exceptions, including facts
  that feel like common knowledge.
- **Every news item gets its publication date**, in the item itself. Undated news
  is unusable — drop it rather than guess.
- **Anything older than about 12 months is history, not news.** Label it that
  way. "Raised a Series B in 2023" is fine; "recently raised" is not.
- **Nothing enters the cover letter, screener answers or interview prep unless it
  appears in `research.md` with a source.** If you find yourself writing a
  company fact you cannot point at a line for, it is an invention. Cut it.
- **Separate what they say from what others report.** An About Us page and a
  newsroom are the company's own account; a trade-press article is not. They
  carry very different weight in a conversation, so keep them in different
  sections rather than blending them into one voice.

## Budget

Cap the whole step at roughly eight to ten fetches and searches. Research is the
most open-ended part of this skill and will happily consume an afternoon. Thin
findings honestly reported beat exhaustive findings nobody reads.

## Step 1: anchor on the domain

Before searching anything, establish the company's real domain, because name
collisions are the main source of garbage results. "Scale", "Apex", "Vista" and
"Nova" all return several companies, a ticker symbol and a town.

Get it from the posting URL. A posting on the company's own site gives it
directly (`careers.acme.com` → `acme.com`). An aggregator — `boards.greenhouse.io/acme`,
`jobs.lever.co/acme`, `acme.wd1.myworkdayjobs.com` — gives the slug but not the
domain, so confirm the real site with one search and check it matches the company
in the posting before trusting it.

From here, anchor searches on the domain or on the exact company name plus a
disambiguator from the posting, never the bare name.

## Step 2: what they say about themselves

Conventional paths cover most sites. Try in this order and stop at the first that
returns real content: `/about`, `/about-us`, `/company`, `/who-we-are`,
`/mission`. If all miss, one `site:acme.com about` search settles it.

Check that what came back is prose about the company and not a cookie banner, a
JavaScript shell or a nav-only page. A 200-byte "success" is a failure.

Temper expectations: About Us pages are marketing copy, and "transforming the
industry through innovation" is not a finding. Often the most informative page
about how a company actually operates is its own careers or engineering page,
or the posting itself. Record what is genuinely specific — what they build, who
for, scale, how they describe their own stage — and skip the rest rather than
transcribing slogans.

## Step 3: news

Prefer third-party coverage over the company's newsroom. A newsroom is PR by
construction; it will carry the launch and never the retraction.

Search with the domain anchored and the window narrow, for example
`"Acme" acme.com (raises OR launches OR acquires OR announces)` with the current
year. Take the three most substantive items, not the three most recent — a
product launch or a funding round outranks a conference booth announcement.

Each item needs a headline, a date, a source, and one line on why it matters to
*this application*. An item with nothing to say about the second part does not
belong in the three.

## Step 4: the technical read

Usually the most valuable section, and the most neglected. Look for:

- The **engineering blog** (`/blog`, `/engineering`, `blog.acme.com`) — what they
  chose and why, written by people who work there.
- **Public docs** — the shape of the product, and how carefully it is explained.
- The **GitHub org** — what is open, how active, what language and infrastructure.
- The **posting itself** — its named tools are the most reliable stack signal
  available, since someone on the team wrote it.
- **Conference talks** by their engineers, when the search turns them up cheaply.

What to produce: where their stack and problems genuinely overlap Eric's vault,
and where they diverge. This is what sharpens the fit analysis — a company deep
in retrieval and evals should see `[[skills/llm-evals]]`, `[[projects/end-of-section-links]]`
and `[[projects/raas]]` lead; one deep in workflow automation should see
`[[projects/automango]]` and `[[skills/forward-deployed-engineering]]`.

## Bot walls

Greenhouse, Workday, LinkedIn and plenty of marketing sites will block WebFetch
or return an empty shell. When that happens and the page matters, the
`claude-in-chrome` skill drives Eric's real logged-in Chrome and generally gets
through where a bare fetch cannot. Worth one attempt on a page that matters;
not worth it for a marketing About page.

Use it to read, and only to read. It is driving Eric's own browser session, so
reading a posting is in scope while logging in, filling a field or pressing
"Apply" is not — see "This skill does not apply to jobs" in SKILL.md.

Failing that, ask Eric to paste. Never reconstruct a page from what the company
"probably" says.

## When the trail is thin

Report it plainly and stop. "One substantive item in the last twelve months; no
engineering blog; GitHub org has three repos, last pushed 2024" is a real
finding and tells Eric something true about the company.

Do not pad to reach three news stories. Padding is the main failure mode here:
it produces confident-looking research that wastes Eric's reading time and, worse,
tempts a cover letter into quoting something irrelevant. A short honest
`research.md` is a success.

## research.md template

```markdown
# Research: <Company>

**Domain:** <acme.com>
**Researched:** <YYYY-MM-DD>

## In their words

<What the company says about itself — product, customers, stage, scale. Specifics
only. Source each claim.>

## Recent news

| Date | Item | Source | Why it matters here |
|---|---|---|---|
| 2026-11-14 | ... | <url> | ... |

<Or: "No substantive coverage found in the last 12 months." Say which.>

## Technical read

**Stack signals:** <what the posting, docs, blog and repos indicate>

**Overlap with Eric's record:** <specific, with [[wiki links]]>

**Divergence:** <where their problems are not ones he has solved>

## Worth knowing

<Only if something material surfaced incidentally. Otherwise omit.>

## Sources

| URL | Retrieved | What it gave |
|---|---|---|
```

## interview-prep.md template

Derived from `research.md` — synthesis, not new facts.

```markdown
# Interview prep: <Role> at <Company>

## Talking points

<Three or four: a specific thing about the company, paired with the piece of
Eric's record that speaks to it. Written as something he would actually say out
loud, not as bullet fragments.>

## Questions to ask them

<Four or five, earned from the research — questions that show he read the
engineering blog, not questions anyone could ask. Include at least one real one
about how the team works day to day.>

## Likely questions for him

<Drawn from the gaps in fit.md: what this company will probe, and the honest
answer from references/evidence-rules.md. No rehearsed scripts — the reasoning,
so he can say it in his own words.>
```

## What crosses into the application

Research earns its place in three specific spots:

1. **The cover letter's first paragraph** — the "why this company" that is
   otherwise the weakest thing in the letter. One specific, sourced, dated fact
   connected to work Eric has actually done beats any amount of enthusiasm.
2. **`fit.md`'s "angles to lead with"** — which evidence this company cares about.
3. **The tailored resume's emphasis** — the technical read decides which bullets
   survive the one-page budget.

Everything else stays in `research.md`. A cover letter that recites three news
stories reads like homework, not interest.
