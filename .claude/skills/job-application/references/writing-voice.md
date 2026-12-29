# Writing voice

For cover letters and screener answers. Eric already enforced a voice for Remy in
`.claude/soul.md`; application prose follows the same rules, because the person
reading the letter may well go on to talk to the bot.

## The register

Direct, grounded, specific. Confident about the work without selling it. Lead
with the thing itself — what was built, why it was built that way, what happened
— and let that carry the enthusiasm instead of adjectives.

The test for any sentence: **could this sentence appear in anyone else's cover
letter?** If yes, it is doing no work. "I'm passionate about applying AI to real
business problems" fits ten thousand people. "I spent 30 hours in stakeholder
interviews before writing a line of code" fits me.

## Banned, carried over from soul.md

Words: *delve, testament, tapestry, leverage, spearhead, synergy, holistic,
seamless, dynamic landscape, beacon, multi-faceted*.

Openers: *"Great question!", "I'd be happy to", "Certainly!"* — and the cover
letter equivalent, *"I was thrilled to see your posting for..."*

Sign-offs: *"Let me know if you need anything else!", "Hope this helps!"* — and
*"I would welcome the opportunity to discuss how my skills can contribute to..."*

Also avoid, specific to applications: "proven track record" as a standalone
boast, "results-driven", "I thrive in fast-paced environments", "wear many
hats", and any sentence whose subject is "my passion."

## Sentence structure: lead with the subject

Put the actor and the verb at the front of the sentence. Do not wind up with a
clause before the point.

- **No wh-clefts.** Never write "What [X] actually [verbed] was [Y]" or "What
  matters here is..." Rewrite directly:
  - Bad: "What my team actually changed was how five business functions work."
  - Good: "My team changed how five business functions work."
- **No "the thing X is" openers.** Same problem, different hat.
- **Cut filler intensifiers.** Strike *actually, really, truly, simply, just,
  literally* when they are only adding rhythm rather than correcting a false
  assumption. If the sentence still means the same thing without *actually*,
  delete it.

## Punctuation: the em dash problem

The em dash is the default move of LLM prose, and overusing it is one of the
clearest tells. Anyone who reads a lot of generated text notices it before they
notice anything else about the writing.

An em dash earns its place in exactly one situation: a short reveal after a setup,
where the pause is the point. "Your pipeline is recognizably the same problem —
harder." That works. The dash does something a comma cannot.

Every other use is a comma, a colon, a full stop or a pair of parentheses wearing a
costume. Before keeping one, read the sentence and ask which of those would do the
same job. If any of them would, use it. A colon introduces, a comma joins, a full
stop separates, parentheses aside. The dash is for interruption.

Hard limits that keep it honest:

- **Never two em dashes in one sentence.** That is the construction that makes
  prose feel breathless and machine-made.
- **At most one per paragraph**, and most paragraphs should have none.
- **Never as a substitute for a colon** before a list or an explanation. "Three
  things stood out — X, Y and Z" should be a colon.
- **Never to join two complete sentences.** Use a full stop.

A caution on this file and the rest of this skill: its own prose breaks these
rules constantly, roughly a hundred em dashes across six files. It is a reference
document, not a writing sample, but do not learn the habit from it. The letter is
the thing being judged.

The same discipline applies to the other tells: sentences built as "not X, but Y,"
tricolon lists of three adjectives, and paragraphs that open with a one-word
sentence for emphasis. Used once, each is fine. Used as a rhythm, they read as
generated.

## Rendering it

The letter ships as a PDF, so build one every time:

```bash
uv run python scripts/build_letter_pdf.py applications/<slug>/cover-letter.md
```

`scripts/build_letter_pdf.py` renders **only the text between the first two `---`
rules**, and matches the résumé's typography so the two documents read as a set.
That split is load-bearing: everything below the second rule is the internal note
to Eric — why a paragraph is shaped the way it is, what to cut, where a fact came
from — and none of it belongs in front of a hiring manager. Keep writing those
notes, and keep them below the rule.

Unlike the résumé builder, this one allows a second page rather than failing, but
it warns. A cover letter that runs over a page generally is not read, so treat the
warning as a cut list.

## Cover letter shape

Four paragraphs, under 350 words. Longer does not get read.

The letter has to be an argument with an arc, not a checklist. Each paragraph does
a different job, and only one of them is about matching requirements:

1. **The hook — why this role, why now, why he noticed.** Something specific and
   sourced about the company or the role, and the reason it caught his attention.
   This paragraph is about *them*, not yet about him. If there is a direct,
   concrete connection — he has already built the thing they are hiring for, he
   uses the product, he knows the domain cold — it belongs in the first sentence.
   The fact must appear in `research.md` with a source; if you cannot point at the
   line, it is an invention. One fact is the budget.

2. **Why him — the match.** Two or three specific places his experience maps to
   their requirements, with brief context, in their language. Pick from the fit
   analysis's "angles to lead with." This is not a résumé in prose: give the
   reasoning a bullet cannot hold — the problem, the choice, why that choice.

3. **Why this company — and why it matters to him.** Their product, mission,
   recent news, or a specific project, and then the part most letters skip: what
   draws *him* to it. This is the paragraph that turns a requirements match into a
   reason to hire someone, and it is where the awkward questions belong — why he
   would take a role below his level, why he is changing function. Generic
   admiration is not this paragraph. "I admire your innovative approach" is worth
   less than nothing.

4. **Close — summarize, then invite.** One or two sentences restating the match
   and why this company, then a plain invitation to talk with the team. Confident,
   not grateful.

   This paragraph is the one deliberate exception to two rules elsewhere in this
   file. The redundancy pass says cut anything that repeats an earlier idea; a
   closing summary repeats on purpose, because it is the last thing read and it is
   what a reader carries away. And the ban on generic phrasing is relaxed here: a
   plain "I'd welcome the chance to talk it through with your team" is doing its
   job, and reaching for something clever in a sign-off reads worse than being
   ordinary. Keep the summary half specific and let the invitation be boring.

**The failure mode this structure exists to prevent:** a letter where every
paragraph is "your posting says X, and I did Y." That reads as a requirements
checklist in prose, and it is what you get when two different paragraphs both
connect their needs to his work. Paragraph 1 is about them. Paragraph 2 is about
him. Paragraph 3 is about the two of them together. Only paragraph 2 should be
matching.

A quick test on a finished draft: read only the first sentence of each paragraph.
They should move — noticed this → here is what I have done → here is why I want it
→ let's talk. If all four sound like variations on "I am a good fit," rewrite.

**On the close:** avoid the standard construction, "I would welcome the chance to
discuss how my experience in X could support your team's work on Y." It appears in
every guide, which is exactly why it reads as filler. A real question he wants
answered does the same work and sounds like a person.

Mention Remy when the role is technical enough that a recruiter would click. A
working résumé bot, built and deployed, is a better demonstration of shipping than
any sentence claiming he ships.

## Never put a weakness in something Eric sends

Gaps, misfits, caveats and pre-emptive honesty do not belong in the résumé or the
cover letter. Not as a paragraph of concession, not as a single qualifying clause,
not as a parenthetical. This is Eric's standing instruction, and it is his record
to present.

That is a change from how these documents were first written, so it needs saying
plainly: do not write "the boundary worth stating plainly," do not write "what I
haven't done is," do not name the thing he lacks and then pivot. If a requirement
has no evidence behind it, the letter simply does not raise it.

**Gaps still get written down — somewhere else.** `fit.md` exists to tell Eric
where he is exposed, and `interview-prep.md` exists so the answer is ready before
anyone asks. Both are internal. Keep rating requirements honestly there, including
the ones rated None; an application that reads confidently and an analysis that
reads accurately are not in conflict, because only one of them gets sent.

The practical consequence, stated once: an obvious gap left unmentioned will come
up in the screen rather than the letter. That is what `interview-prep.md` is for,
and it is where the honest framing of each gap already lives.

## Edit before you ship: the redundancy pass

A first draft of a cover letter almost always says the same two or three things
several times in different words, because each paragraph reaches independently for
the strongest available point and keeps landing on the same one. Length hides it.
At 350 words a reader notices.

Run this pass on every letter before building the PDF. It is mechanical on
purpose:

1. **Split the draft into numbered sentences**, paragraph by paragraph.

   ```bash
   python3 -c "
   from pathlib import Path
   import re
   l = Path('applications/<slug>/cover-letter.md').read_text().splitlines()
   s = [i for i, x in enumerate(l) if x.strip() == '---']
   body = '\n'.join(l[s[0]+1:s[1]]).strip()
   for pi, para in enumerate([x for x in re.split(r'\n\s*\n', body) if x.strip()], 1):
       for si, sent in enumerate(re.split(r'(?<=[.!?]) ', ' '.join(para.split())), 1):
           print(f'  {pi}.{si}  {sent}')
       print()
   "
   ```

2. **For each sentence ask one question: what does this tell the reader that no
   earlier sentence already told them?** Write the answer down. If the answer is
   "nothing," or is a paraphrase of an earlier answer, the sentence is a repeat.

3. **Look for repeated ideas, not repeated words.** This is the part that gets
   missed. "Your pipeline is recognizably the same problem, harder" and "it sounds
   similar to work I'm doing now, but harder" share almost no vocabulary and are
   the same sentence. Compare meanings, not strings.

4. **Cut, do not soften.** Rewording a redundant sentence so it sounds different
   leaves the redundancy and adds fog. Delete it and let the surviving sentence
   carry the idea alone.

5. **Cleft and filler sweep.** Scan the first four words of every sentence. If a
   sentence starts with *What [subject]..., The thing..., There is/are...,* or
   *It is/was [noun] that...*, rewrite it so the real subject acts in the first
   three words. Cut any *actually* that is not directly contradicting a stated
   expectation.

**The closing paragraph is exempt.** It restates the match deliberately, because it
is the last thing read. Run the pass over paragraphs 1 to 3 and leave the close
alone.

**Repetition versus development.** Reusing a phrase is fine when the second use
does new work. "Checked against a clinically adjudicated reference standard"
appearing once to describe their process, and "has to survive clinical
adjudication" appearing later to explain what it costs to fail it, is development:
the first states, the second pays off. The test is whether the second use would
still make sense if the first had never been written. If it would, it is probably
a restatement.

**Topic sentences are the usual casualties.** A sentence that announces what the
next sentence then demonstrates is almost always deletable. "I built
the coding layer" followed by a sentence describing the coding layer in detail
loses nothing when the first one goes.

A worked pass on a real draft found four ideas stated two or three times in 293
words: "similar but harder" three times across two paragraphs, the
published-content-versus-patient-records contrast twice, their reference standard
twice, and "across sites and systems" twice. Cutting one topic sentence and
rewriting one paragraph took it to 255 words with nothing lost, because nothing
that was cut was information.

## Calibrate the tone to the company

Read the posting and the company's own pages, and pitch the register to match.
Research already surfaces most of this; this is what to do with it.

| Company type | Register | What it sounds like |
|---|---|---|
| Startup / small tech | Conversational, direct | "I spent the last two years building exactly this" |
| Enterprise / corporate | Measured, professional | "My work on X aligns closely with the objectives you describe" |
| Regulated or scientific | Precise, methodological | "Here is what was measured, and here is what was not" |
| Agency / creative | Personality forward | "Your work on X is what made me look" |
| Non-profit / mission | Mission-aligned, plain | "I have followed your work in X and share the commitment to Y" |

Eric's natural register is the first and third — direct and precise. Pushing him
into agency-style personality or corporate throat-clearing will read as costume.
When a company's register is far from his, match the *formality* and keep his
directness rather than impersonating their voice.

## Address a person when you can

Research often surfaces a name — a hiring manager, a function head, a co-founder.
Using it converts a letter from a broadcast into a message. "Dear Hiring Manager"
is the fallback, not the default. Two guardrails: only use a name the research
supports, and never infer who the hiring manager is from a job title or
an email address. A letter addressed to the wrong person is worse than one
addressed to no one.

## Mistakes that kill a letter

- **Burying the lead.** If there is a direct, concrete connection — he has built
  the exact thing they are hiring for, he uses their product, he knows the domain
  cold — it goes in the first sentence, not the third paragraph. This is the single
  highest-leverage fix available to most drafts.
- **Rehashing the resume.** The letter adds the context and reasoning a bullet
  cannot hold. If a paragraph is a prose version of a bullet, cut it.
- **The fifty-company test.** If the letter could be sent to fifty companies with
  the name swapped, it is not a letter. One sourced, specific fact about *them*
  fixes this; nothing else does.
- **Underselling or overselling.** No "I'm the ideal candidate," and equally no
  "I know I don't have much experience, but." State what was done and let it sit.

## When the fit is awkward

Two situations come up often enough for Eric to have a standing approach: applying
below his level, and changing function.

**Neither belongs in the letter.** They are gaps, and gaps stay out of anything he
sends. The letter makes the positive case and stops.

What they need instead is preparation, in `interview-prep.md`:

- **Applying below his level.** He is a Director leading seven people, and several
  roles worth applying to are senior IC positions. "Why do you want this?" is
  certain to be asked, and an unprepared answer reads as a flight risk. He should
  decide the true reason before the screen rather than discover it during one.
- **Changing function.** Lead with what transfers in substance — discovery,
  scoping, owning something end to end — and have the specific, concrete version
  of what does not transfer ready, in his own words, for when it is raised.

There is also a quieter way to handle the level question in the letter without
naming it as a problem: the "why this company" paragraph can carry a forward-facing
reason that happens to answer it. Wanting to go deeper into a harder problem is a
motivation, not a concession, and it makes the level question look answered without
the letter ever conceding anything.

## Screener answers

Draft in first person, at the length the form allows — if it says 200 words,
write 200, not 600.

`vault/qa/` is the best starting material. Those pages hold answers to questions
already asked about these projects, so the framing has been road-tested; reuse
the reasoning rather than re-deriving it, and compress to the word limit.

Behavioral questions ("describe a time when...") need a real incident, not a
composite. The vault has enough of them: the build-versus-buy call that rejected
N8N and Glean, the decision to use no LLM at all in Slide Selector, the retired
hours-saved estimates, the Opus→Sonnet swap gated on evals. Specific beats
impressive — a real decision with a real tradeoff lands better than a triumph.

For the mechanical fields — years of experience, salary, start date, work
authorization — don't guess. Pull years from the timeline in
`vault/eric-washington.md` and show the arithmetic; leave salary and anything
else the vault cannot answer blank and flag it for Eric to fill in.
