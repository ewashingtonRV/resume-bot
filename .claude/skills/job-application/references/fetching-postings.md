# Fetching postings

Getting the posting text is the step most likely to burn calls for nothing, and a
posting you failed to really get is the one thing that invalidates everything
downstream. This is the ladder, cheapest and most reliable first.

## Why the obvious thing fails

Most company careers pages embed an applicant tracking system and render the job
body **client-side**. WebFetch gets the HTML shell — nav, footer, cookie banner,
marketing copy — and reports success, because a 200 with 40KB of page is not
obviously a failure. You can read the result, see plausible company prose, and not
notice that the requirements never appeared.

Two tells that you got the shell and not the job:

- No requirements, responsibilities or qualifications anywhere in the result.
- The content describes the company and its products generally, with nothing
  specific to a role.

Treat either as a failed fetch, not a thin posting.

## Greenhouse: use the API, verified

A URL containing **`?gh_jid=`** is Greenhouse, however company-branded the page
looks. Greenhouse's board API is public, needs no key, and returns the body as
JSON plus — the part that matters most — **the exact application questions**.
Those questions are what make `screener.md` real answers to real fields instead of
a guess at what the form might ask.

Use the bundled script:

```bash
python .claude/skills/job-application/scripts/fetch_greenhouse.py \
  "<posting url>" --out applications/<slug>/posting.md
```

It derives the board slug and job id from the URL, falls back to guessing the slug
from the hostname when the posting lives on the company's own domain, converts the
escaped HTML body to text, and writes `posting.md` with the metadata header and
the question list. Pass `--board` if the guess 404s, or `--board` plus `--job-id`
if the URL is unusual.

**Sandbox:** it reaches `boards-api.greenhouse.io`, so that host has to be in the
Bash call's `allowed_domains` or it fails with a network denial. The script says
so in its error.

The endpoint, if you ever need it by hand:

```
https://boards-api.greenhouse.io/v1/boards/<board-slug>/jobs/<job-id>?questions=true
```

Useful fields beyond `content`: `title`, `location.name`, `offices` (often reveals
a physical office a "Remote" posting doesn't mention), `departments` (tells you
whether a role is really engineering or product), `first_published` and
`updated_at` (how fresh the posting is), `requisition_id`, and `questions`.

**Don't bother with these — they loop.** `boards.greenhouse.io/<slug>/jobs/<id>`
301s to `job-boards.greenhouse.io`, which 302s straight back to the company's own
client-rendered careers page. Chasing that redirect chain costs three calls and
lands exactly where you started.

## Ashby: also an API, verified

A URL shaped `jobs.ashbyhq.com/<org>/<uuid>` is Ashby, and its job-board API is
public and needs no key:

```
https://api.ashbyhq.com/posting-api/job-board/<org>?includeCompensation=true
```

It returns every listed job on the board, so filter for the UUID from the URL
against each job's `id`. Useful fields: `descriptionPlain` (already flattened, no
HTML to strip), `title`, `location`, `workplaceType`, `isRemote`, `department`,
`team`, `publishedAt`, `applyUrl`, and `compensation`.

**The compensation block is the reason to prefer the API over the page.** It
carries `compensationTierSummary` plus structured `components` with `minValue`
and `maxValue`, which is how you can tell a real band from a single point — a
posting advertising "$185K" may have min and max both set to 185000, and that
changes the advice in `screener.md` from "pick a number" to "decide whether to
accept this one."

**What Ashby does not give you: the application form's questions.** Greenhouse
does; Ashby does not. So `screener.md` for an Ashby role is anticipated rather
than actual, and it should say so.

## Other systems

Not verified in practice, so confirm before trusting — but worth one attempt
before falling back to asking:

- **Lever** — `?lever-jobs=` or `jobs.lever.co/<company>/<id>`; a public posting
  API is documented to exist at `api.lever.co`.
- **Workday** — `*.myworkdayjobs.com`. A JSON endpoint exists but the path varies
  by tenant and is the least predictable of the group.

If a quick attempt doesn't resolve, stop and ask Eric to paste rather than
spending four calls proving it.

## The rest of the ladder

1. **The ATS API**, as above.
2. **WebFetch on the posting URL** — fine for postings served server-side, which
   plenty still are. Check for requirements before believing it.
3. **`claude-in-chrome`**, for reading only. It drives Eric's real logged-in
   browser and gets through bot walls, but see "This skill does not apply to jobs"
   in SKILL.md — reading the posting is in scope, touching the form is not.
4. **Ask Eric to paste it.**

What never belongs on this ladder: reconstructing a posting from the company's
careers index, a cached copy, a job aggregator's summary, or what the title
implies. A confident application aimed at a guessed posting is worse than no
tailoring, because every judgment downstream inherits the error and none of them
look wrong.

## Save it verbatim, always

Whatever rung worked, `posting.md` gets the posting as it actually was, plus where
it came from and when. Postings get edited and pulled — this one was updated the
day before it was read — so the saved copy is the only thing that makes a later
"why did we claim this was a fit?" answerable.
