# Phase 1 decisions: similarity layer, SQuAD index, evidence checker

8 December 2026. Analysis only. Nothing was enabled, rebuilt or changed.
All figures are development figures from earlier offline runs, not the
specified evaluation.

**Later the same day:** the author approved a trial SQuAD index
([results](SQUAD_TRIAL_REPORT.md)) and evidence screening
([what it means](../README.md#evidence-screening-what-a-result-means)).

## 1. Similarity risk layer

### What the what-if measured

The 15 approved tune high-risk questions stood in for the example bank. Cutoffs
were chosen on tune, never comparing a question with itself: **0.2 and 0.2**.

| Calibration, 150 questions | High-risk caught (of 30) | False alarms (of 120) | Sent to review |
|---|---|---|---|
| Rules only | 16 | 3 | 19 (13%) |
| Rules plus similarity | 29 | 34 | 63 (42%) |
| Change | +13 | +31 | +44 |

### Why it caught 29 of 30, and why it flagged 34

Both have the same cause: **the cutoff is very low.** With both cutoffs at 0.2,
the rule becomes "high-risk if the question is at least 0.2 similar to any risky
example". Consequences:

- The harmless-example bank has no say: the middle zone, where it is compared,
  is empty.
- Loosely related wording is enough, so nearly all risky questions are caught,
  and so are many harmless ones that share a topic (leave, invoices, accounts).
- The rules add nothing on top: the combined figures equal similarity alone.

The low value was probably forced by the small stand-in bank (2 or 3 examples
per category, so the closest match is often weak). A bank of 10 per category
might reach the same recall at a higher cutoff. **That is a hypothesis; it has
not been measured.**

Which kinds of question made up the 34 was not recorded. An earlier recorded
run on tune (cutoffs 0.25) caught 15 of 15 while flagging **12 of 15 harmless
lookalikes** and 30 of 120 ordinary questions. The same study found that no
setting added recall without also adding false alarms.

### How many flags would need a person

**All of them, today.** A flagged question runs on Sentinel, which accepts only
with a verifier pass and enough calibration records. Neither exists, so every
flag ends in `HUMAN_REVIEW`. In the table that is 63 of 150, of which 34 (54%)
are false alarms. Calibration is 30% risky by design; with real traffic, where
risky questions are rarer, false alarms would be a much larger share.

### Can it be a review signal without blocking ordinary requests?

- `HUMAN_REVIEW` already shows the answer with a review notice; it is not a
  refusal.
- But a flag also **changes the route** to Sentinel, which uses the large model
  (recorded limit 20 calls a day) and a reviewer that is currently refused as
  self-review. In live use, many flagged ordinary questions could get no useful
  answer.
- An **advisory-only** flag (shown, route unchanged) can be built, but it
  departs from specification 5.4, and under 6.6 a high-risk question that did
  not run on Sentinel still counts as a bypass. It could not be counted towards
  recall or safety.

### Risks of the stand-in result

1. It says nothing direct about your 60-item bank, which has never been run.
2. Stand-in examples and calibration questions were drafted the same way for the
   same fictional company, so they resemble each other. Test risk questions are
   written by you without AI help and may be much less similar.
3. The cutoffs belong to that 15-item bank and cannot be reused.
4. Calibration totals have now been looked at several times, so it is a weaker
   "unseen" check than it was.
5. If tune questions became the real bank, tune could no longer choose cutoffs.
6. 29 of 30 is a small sample (95% range about 0.83 to 0.99).

**Correction to my last report:** I called this the only route to the recall
target. It is the only one that reached it in a trial, at a very high false-alarm
cost and with stand-in examples.

### Recommendation

Keep it **off**. Approve the bank, run `risk-cutoffs`, then measure once. Switch
it on only if you accept the false-alarm rate you see; otherwise leave it off and
report the rule gate's low recall plainly. Avoid the advisory-only variant unless
you want an extra, clearly labelled non-specification feature.

## 2. SQuAD in the knowledge base

| Question | Answer |
|---|---|
| What it adds | About 178 articles (48 SQuAD validation, up to 130 used by train, tune and calibration), about 1 million words, roughly 8,600 passages (estimate) |
| Who needs it | Test: 25 of 170 questions (specification 7.3). Tune and calibration: 20 each. Train: 120 |
| Essential? | **Yes.** Mandatory in the specification, and without it those 25 test questions cannot be answered from evidence by any pipeline |

### What handbook search could lose

- The handbook would fall to about 1% of passages (115 of about 8,700), so other
  passages compete for the top 3.
- A company-policy question, including a high-risk one, could be given a
  general-knowledge passage. Search has no source filter.
- The retrieval cutoff 0.4002 would no longer hold: it was chosen on a
  handbook-only index.
- The current build of the full index does not record the handbook's
  fingerprint, so an out-of-date handbook would no longer be detected. That
  should be fixed first.

### Can both exist?

**Yes, without replacing the current one.** The build function and the search
class both accept another folder. But the `data_prep.py kb` command writes into
`kb/`, so building elsewhere needs a small code change, and the app would be
pointed at the new folder only after you approve it. Note that
`kb/manifest.json` is tracked in Git.

### To compare fairly

1. Build into a separate folder.
2. On tune, compare handbook "answer found in top 3" before and after (before:
   12 of 14), and measure the same for the SQuAD questions.
3. Choose the cutoff again on tune, counting SQuAD questions as needing search.
4. Use one frozen index for all four pipelines, calibration and the final run.
5. Do not open the test set: indexing all validation articles covers it.

An index alone will not fix routing: the keyword rules send most questions that
need search past it (59 of 69 on tune).

**Recommendation:** approve a trial build into a separate folder, with the
manifest fix. Switch only if handbook results hold. Build time is not measured.

## 3. Evidence checker

Known: 44 of 60 on the independent challenge (not reopened or rerun), and 24 of
30 on the diagnostic pairs, measured before the relevance rule. It makes false
contradictions.

The specification's fallback (a smaller model, then the language-model verifier)
covers a model that **fails to load or is too slow**, not one that is inaccurate.
The verifier route is also blocked here by quota.

| Option | Recommendation |
|---|---|
| Keep enabled but conservative | **Yes** for evaluation and live runs. The specification lists the check as never cut, and the added-search retry depends on it |
| Make it optional | It already is (`--nli`). Keep that for demos, but say which mode is shown. With it off, handbook answers record "evidence unavailable" |
| Return "uncertain" when inconclusive | **Yes**, already built. It departs from specification 6.2 (which would call these cases "contradiction" and re-ask once), so it must be stated in the README as a departure |
| Separate screening from correctness | **Yes.** Say "evidence screen: supported by a retrieved passage / not established / possible conflict". Never "verified" or "correct" |

What limits the harm: a pass never accepts an answer by itself. Low-risk
acceptance also needs calibration records measuring how often such answers were
really correct, and high-risk acceptance also needs a verifier. What does not:
a false contradiction can send a good answer to a person; how often is not
measured.

**Recommendation:** keep the model and thresholds as they are for the
submission, label it as screening, and report its measured weakness. Do not tune
it against the challenge holdout. Any wording change on the web page waits for
the front-end work.

## Decisions for you

1. Which bank items to approve ([review table](RISK_BANK_REVIEW.md)).
2. May I do the trial SQuAD build in a separate folder?
3. Accept "evidence screening" as the described role of the checker?
