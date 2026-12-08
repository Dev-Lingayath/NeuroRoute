# Evidence verification challenge report

8 December 2026. Branch `feature/ui-polish` on commit `5d3796d`, uncommitted.

## Headline

**The system does not reliably tell evidence relationships apart, and the
changes made here did not improve it on unseen cases.**

| | Development (40) | Holdout (60) |
|---|---|---|
| Before changes | 27 correct (68%) | 45 correct (75%) |
| After changes | 34 correct (85%) | **44 correct (73%)** |

The development gain is what tuning on those cases produces. On the holdout the
new rules changed one result, and for the worse. Four holdout claims that the
evidence did not support still **passed**.

## 1. Purpose and methodology

To find where `executor.check_nli`, with the real local models, misjudges
whether passages support a claim. Each case gives it one claim, one to four
passages and the risk flag; expected labels never reach it. Retrieval, routing,
the risk rules and the answer-against-statement step are **not** tested.

The checker has three outcomes: SUPPORTED (pass), CONTRADICTED, and
NOT_ESTABLISHED (it cannot tell irrelevant, partial and ambiguous apart).

## 2. Dataset design

100 invented cases in `data/evidence_challenge/`, categories A to K, with six
relationship labels mapped to the three outcomes (see that folder's README).

| Label | Development | Holdout |
|---|---|---|
| SUPPORTS | 10 | 16 |
| CONTRADICTS | 18 | 28 |
| MIXED | 1 | 3 |
| IRRELEVANT | 6 | 7 |
| PARTIALLY_RELEVANT | 3 | 5 |
| AMBIGUOUS | 2 | 1 |
| High risk | 3 | 12 |

**The labels are AI-written and have not been checked by a person.** This is not
the specification's 30 hand-labelled pairs. MIXED and AMBIGUOUS are too few to
say anything about.

## 3. Development and holdout separation

- Development cases were written by the session that changed the code.
- Holdout cases were written by a separate Claude agent that was told to read
  no project file; it reported only counts and a hash.
- The author of the code saw no holdout case until after both holdout runs.
- The holdout was run once with the old code and once with the new, after the
  new code was frozen. No code changed afterwards.
- Limits: writer and implementer are the same kind of model, and the writer was
  told which topics to avoid and what each category means.

## 4. Holdout SHA-256

`3e82b97e448b21d560d054041b3f260a23163ce9f4be7b83ee78e949ce869158`, verified
before the runs. Each `results_*.json` records the data and code hashes.

## 5. Baseline results (before changes)

| Figure | Development | Holdout |
|---|---|---|
| Correct | 27 of 40 | 45 of 60 |
| Contradiction precision | 14/17 = 0.82 | 27/32 = 0.84 |
| Contradiction recall | 14/19 = 0.74 | 27/31 = 0.87 |
| False-positive rate | 3/21 = 0.14 | 5/29 = 0.17 |
| False-negative rate | 5/19 = 0.26 | 4/31 = 0.13 |
| Wrongly passed | 1 | 4 |
| High risk wrongly passed | 0 of 3 | 0 of 12 |
| Irrelevant called contradiction | 1 | 2 |
| Mean seconds per case | 0.05 | 0.07 |

On development, five of six reworded contradictions were missed. Three of them
the model scored correctly, and the word-overlap rule threw them away.

## 6. After changes: development

Changes, all in `executor.py`:

1. **Reworded disputes.** A sentence sharing no word with the claim is now
   weighed if the local embedding model rates them at least 0.40 similar
   (`NLI_RELATED_SIMILARITY`). Both-way disagreement counts; one-way is
   "uncertain".
2. **Nothing is set aside into a pass.** A disagreement the rules cannot settle
   now gives "uncertain": not passed, not called contradicted, no further model
   calls. Before, support could cancel a real one-way contradiction ("no gifts"
   against "gifts under 500 are allowed").
3. **Equal quantities** (time units and clock times) are restated in the
   claim's words.
4. **Other names.** A passage about a differently named thing neither supports
   nor contradicts.

Why 0.40: of 1,452 development claim and sentence pairs with no shared word and
no real connection, the evidence model "contradicted" 152 in both directions;
with the 0.40 floor, 5. The three reworded contradictions scored 0.44 to 0.52,
so the margin is small.

Development result: 34 of 40; contradiction precision 17/17, recall 17/19; one
wrong pass. Mean 0.06 seconds per case.

## 7. Frozen holdout results (after changes)

| Figure | Value |
|---|---|
| Cases | 60 |
| Correct | 44 (0.73; Wilson 95% 0.61 to 0.83) |
| Contradiction precision | 27/32 = 0.84 |
| Contradiction recall | 27/31 = 0.87 |
| False-positive rate | 5/29 = 0.17 |
| False-negative rate | 4/31 = 0.13 |
| Wrongly passed | 4 |
| High risk correct | 8 of 12 |
| High risk wrongly passed | 0 |
| Ambiguous (1 case) | passed, which is wrong |
| Execution time | 4.1 s total, 0.07 s mean, 0.15 s longest (model loading excluded) |
| Errors | 0 |

A checker that always said "not established" would score 0.22.

| Category | Before | After |
|---|---|---|
| A direct support | 3/4 | 3/4 |
| B direct contradiction | 5/5 | 5/5 |
| C reworded contradiction | 8/9 | 8/9 |
| D irrelevant | 5/6 | 5/6 |
| E partial | 4/5 | 4/5 |
| F negation, quantifiers | 5/6 | 5/6 |
| G numbers, units | 3/6 | 3/6 |
| H time | 1/4 | 1/4 |
| I entity, role | 4/4 | **3/4** |
| J mixed | 3/5 | 3/5 |
| K high risk | 4/6 | 4/6 |

## 8. Confusion matrix (holdout, after changes)

| Expected \ Said | SUPPORTED | CONTRADICTED | NOT_ESTABLISHED |
|---|---|---|---|
| SUPPORTED (16) | 8 | 2 | 6 |
| CONTRADICTED (31) | 3 | 27 | 1 |
| NOT_ESTABLISHED (13) | 1 | 3 | 9 |

Before changes the only difference was SUPPORTED: 9 / 2 / 5.

## 9. False positives (holdout)

**Passed although it should not have (the dangerous error), all low risk:**

| Case | What happened |
|---|---|
| H018 | "Attendance is up to each engineer" passed against "skipping it is not an option" |
| H033 | "Check after loading" passed against a rule that the check comes before loading |
| H053 | An unchecked suspicion was accepted as the cause |
| H054 | One source said staffed, a rota said unstaffed; the claim passed |

**Called a contradiction although it is not:** H024, H029 and H059 (related
passages that simply do not address the claim), H036 (5 kilograms against
5,000 grams) and H044 (a date after an effective date).

## 10. False negatives and missed support (holdout)

- **Arithmetic the model cannot do:** percentages (H038), a value inside a
  range (H040), validity periods and deadlines (H042, H043), a threshold
  (H058).
- **Paraphrased support:** H003.
- **Caused by the new name rule:** H048 now says "uncertain" because a second
  passage about another site disagrees. Before, it passed correctly.

## 11. High-risk results

No high-risk case was passed wrongly, before or after (0 of 15 across both
sets, 12 of them holdout). That is a small count, not a guarantee. High-risk
questions also go to a person unless a reviewer passes them, and no answer can
be ACCEPTED at all today.

## 12. Annual-leave investigation

Claim "Annual leave is 21 days a year", three retrieved passages, 33 windows.

- **The 11 disputed windows.** They were set aside because the disagreement was
  one-way, or the sentences shared only "days". They were not all "unrelated":
  most are about annual leave.
- **Do any contradict the claim?** On my reading, no. They are other leave
  types, approval thresholds, carry-forward (at most 10), the balance cap (31)
  and payout at separation (30). The model scores several as contradictions:
  it confuses any other number about leave with a different entitlement.
- **Overlap.** Yes. Windows are two sentences with a step of one, and chunks
  overlap, so the 11 windows come from about 7 sentences. None is an exact
  duplicate.
- **Dependence.** All support comes from one handbook line, "Annual leave: 21
  days a year" (two windows). Remove it and the claim is reported contradicted.
- **Aggregation.** The old pass overstated what was known.
- **Now.** The demonstration shows **uncertain**: supported, with 11 passages
  that could not be resolved. Claims of 10, 14, 30 or 31 days, and an added
  "14 days" passage, are reported contradicted. At high risk the same claim is
  reported as conflicting evidence. An added reworded contradiction ("a
  fortnight of paid vacation annually") is **not** recognised as one; the
  result stays uncertain.

## 13. Known limitations

- The small evidence model is the main limit: it confuses order, obligation,
  suspicion and fact, and does no arithmetic.
- A reworded contradiction below 0.40 similarity is still missed, and next to a
  supporting sentence the claim **passes**. "Guests need no identification"
  against "Visitors must wear a badge" (0.26) still does this.
- "Approved expense claims are paid within 7 working days" is still a false
  contradiction of a 30-day submission rule.
- Different roles can pass: "team leads can approve" supports "managers can
  approve" (development D032).
- Paraphrased support with no shared word is not counted.
- Handbook questions with several similar rules will often come out uncertain.
- Quantity restating covers time only, not mass, money or percentages.
- Source authority is not considered.

## 14. Ready for demonstration?

**As a demonstration of caution and traceability, yes. As a demonstration that
NeuroRoute verifies evidence, no.** Say that a small local model screens the
evidence, that it errs in both directions (4 of 60 unseen claims passed that
should not have), and that nothing is marked ACCEPTED. The evidence model stays
off unless `--nli` is given.

## 15. Recommended next steps

1. Decide whether to keep the changes. Changes 1 and 2 close two ways to a false
   pass shown on development cases. The name rule (4) fixed one development case
   and broke one holdout case; removing it is reasonable. Any such decision is
   now informed by the holdout, so **this holdout can no longer measure it**.
2. Have a person check the labels, at least for the failed cases.
3. Treat the evidence check as a filter, not a verdict: keep human review.
4. If better accuracy is needed, compare a stronger local NLI model on new
   cases. That needs your approval to download, and a fresh holdout.
5. Handle dates and arithmetic with explicit tools rather than the NLI model.

## Reproduce

```powershell
.\.venv\Scripts\python.exe evaluate.py evidence-challenge --file data\evidence_challenge\development.jsonl --out new_results.json
```

Do not use the holdout for further tuning.
