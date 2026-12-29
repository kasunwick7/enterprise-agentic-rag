# ADR 013 — Feedback loop and evaluation

## Context
We change prompts, models and retrieval settings often, on models that are not deterministic. We
need to know whether a change made answers better, and to learn from the people who use them.
Retrieval already has an evaluation (ADR 005), but good retrieval does not prove good answers.

## Decision

### Feedback
- A thumbs up or down per answer, with optional reasons and a comment. One rating per user and
  answer; rating again replaces it.
- The client sends only the answer's id. The question, answer and sources are read from that
  user's own checkpoint, so nobody can rate an answer they did not get or invent one.
- The answer message's id **is** the LangSmith trace id. A rating therefore needs no lookup table,
  and its LangSmith record id is derived from the trace, so changing it overwrites it.
- Ratings are stored next to long-term memory (LangGraph store, namespace `feedback`), with a
  digest instead of the user id. Comments are PII-masked.

One thumbs-down acts at four speeds:

| Who                | When          | What                                                          |
|--------------------|---------------|---------------------------------------------------------------|
| that user          | next answer   | "too long" / "too short" becomes a preference in their notes  |
| engineers          | at once       | the score sits on the trace, beside the plan and evidence     |
| reviewers (admins) | any time      | satisfaction, common reasons, documents behind bad answers    |
| everyone           | after review  | a draft evaluation case (`bank-eval candidates`)              |

**Ratings never change prompts, ranking or other users' answers automatically.** That path would
let a few accounts steer everyone's answers. A person sits between feedback and the product.

### Evaluation
`evals/answer_cases.yaml` holds golden questions that run through the real assistant
(`bank-eval answers`): planning, retrieval, tools, access control, guardrails and memory.

- **Checks before judgement.** Citations, key facts, tools and refusals are checked by code. A
  judge model grades only what code cannot: is it right compared with a reference answer?
- **The judge is another model** (its own slot, Gemma by default), since models favour their own
  style. It gives its reason before its verdict, uses three labels rather than a 1-10 score, and
  has no fallback, because scores from two graders are not comparable.
- **The judge is tested too** (`bank-eval judge`), against answers labelled by a person: fluent but
  wrong, right in other words, half an answer, "I don't know", an instruction to the grader.
- **An answer nobody judged is not a correct one.** A busy judge is waited for, then asked again
  after the run, and `bank-eval grade` finishes a saved run without asking the assistant again.
  The report says how many answers were judged; below 80% the run decides nothing.
- **An outage is not a wrong answer.** A failed case that ran while something was down is
  *inconclusive*. With more than 20% of those, the run decides nothing (exit code 2).
- **Failures run twice.** Passing the second time is *flaky*: reported, not blocking. Security
  cases get no second attempt: a leak that happens half the time is a leak.
- **The gate looks at cases, not only averages.** Any security failure and any case that passed in
  the committed baseline blocks (exit code 1), whatever the pass rate.

## Alternatives
- *LangSmith datasets and experiments*: good UI, but cases would live outside the repository and
  outside code review. We keep cases in git and can push scores to the traces (`--push-scores`).
- *RAGAS-style metrics*: many model calls per answer, which free tiers cannot afford, and scores
  that are hard to act on. A failed check says what is wrong.
- *A feedback table of our own*: better for analytics at scale. A summary now reads the newest
  1,000 ratings, which is plenty here and is the first thing to change with real traffic.

## What the first live runs taught
Offline tests passed throughout; these only showed up against the real services.
- *The evaluation flattered itself.* The first report said "correctness 100%" with 5 of 17 answers
  judged, and one case passed its retry only because the judge was down. Hence the rule above.
- *Saving notes had no backup model*, so one overloaded model meant "I'll remember that" was not
  true. It now has its own slot (`memory`) with a fallback.
- *The grounding check rejected "I'll remember that you..."* as unsupported by any document.
- *Answers cited the prompt itself* (`[2, user_notes]`). Such markers are now removed.
- *The chat page crashed on any step silent for 15 seconds*: a keep-alive read as an empty event.

## Consequences
- A full run takes about half an hour on the free tier (paced for 15 requests a minute), so it is
  run before a release, not on every commit. CI checks that the cases are valid and that every
  document they name exists.
- The golden set is small. It catches broken behaviour, not a difference of two percent.
- Live tool data is random, so tool cases may only ask for things that are true for every seed.
- "Forget everything" clears a user's notes, not their ratings, which hold no identity.
