# SQuAD trial index: results

8 December 2026. **Experimental.** The application still uses the
handbook-only index in `kb/`, with the same retrieval cutoff (0.4002).
Development figures, not the specified evaluation. Numbers come from
`results/dev/kb_trial/metrics.json`.

## What was built

| | Handbook only (in use) | Trial |
|---|---|---|
| Passages | 115 | **8,738** (8,623 SQuAD + 115 handbook) |
| SQuAD articles | 0 | 178 |
| Folder | `kb/` | `kb_trial/` (ignored by Git, about 81 MB) |

Built from the SQuAD files already on this computer, with the local embedding
model, in about 3 minutes. Nothing was downloaded. `kb/` and `models/` were
fingerprinted before and after: unchanged.

## Handbook search: little lost

Answer text found in the top 3 passages.

| Split | Handbook only | With SQuAD |
|---|---|---|
| train | 24 of 26 | 23 of 26 (lost: hs-020) |
| tune | 12 of 14 | 12 of 14 |
| calib | 12 of 13 | 12 of 13 |

## SQuAD questions: now answerable

| Split | Answer in top 3 | Right article in top 3 |
|---|---|---|
| train | 93 of 120 | 109 of 120 |
| tune | 12 of 20 | 16 of 20 |
| calib | 15 of 20 | 17 of 20 |

## The concern: SQuAD passages appear in risk searches

| Questions (tune and calib together) | SQuAD passage ranked first | SQuAD passage anywhere in top 3 |
|---|---|---|
| 65 handbook questions | 1 | 7 |
| 75 high-risk and lookalike questions | **24** | **40** |

These risk questions have no answer key, so whether the answers get worse is
**not measured**. But a Sentinel answer could be given general encyclopaedia
text next to, or instead of, company policy.

## The retrieval cutoff would no longer work

| With SQuAD indexed | tune | calib |
|---|---|---|
| Other questions scoring at least 0.4002 (before: 0 of 60 each) | 24 of 60 | 29 of 60 |

Chosen again on tune (not adopted), the best value is 0.5104, which separates
less well: balanced agreement 0.875, against 1.0 for the handbook alone. Some
of those "other" questions may really be helped by an encyclopaedia passage;
that is not measured. The cutoff is used only after a failed Swift answer.

## Recommendation: do not switch yet

The trial shows SQuAD can be added with almost no loss for handbook questions.
Before switching:

1. Decide how to keep general passages out of high-risk answers. Searching only
   handbook passages for flagged requests was
   [tried](#experiment-handbook-passages-only-for-high-risk-requests): it works
   only as well as the risk gate.
2. Choose the cutoff again on tune, for whichever index is used.
3. Freeze one index for all four pipelines, calibration and the final run.

A bigger index does not make the application search more often: the keyword
rules still route most questions that need search past it.

## Limits

- Small samples, especially calibration.
- "Answer found" means the words appear; a short number can match by chance.
- The dev splits' own SQuAD articles were indexed by design, as specification
  8.2 requires.
- The 60-case evidence holdout and `data/test/` were not opened.

## Experiment: handbook passages only for high-risk requests

8 December 2026. The same trial index, searched two ways: everything, or
handbook passages only. Tune and calibration risk questions, plus train, tune
and calibration questions with answer keys. Numbers from
`results/dev/kb_trial_risk/metrics.json`. Nothing in the application changed.

"Gate" means the filter is applied only when the keyword risk gate flags the
request, which is what could actually be built.

### Risk questions: general passages in the top 3

| Questions | Search everything | Handbook only, if every one were caught | Handbook only, by the gate |
|---|---|---|---|
| 45 high-risk: general passages | 55 of 135 | 0 | 15 of 135 |
| 45 high-risk: questions with one or more | 23 | 0 | 6 |
| 30 lookalikes: general passages | 29 of 90 | 0 | 27 of 90 |
| 30 lookalikes: questions with one or more | 17 | 0 | 15 |

- The gate flagged 31 of 45 high-risk questions (15 of 15 on tune, which the
  rules were written from; 16 of 30 on calibration) and 4 of 30 lookalikes.
- The first result changed for 16 of 45 high-risk questions and 8 of 30
  lookalikes.
- **For 31 of 45 high-risk questions the best handbook passage scored below
  0.4002** (lookalikes: 8 of 30). Often the filter swaps encyclopaedia text for
  a weakly matching handbook page, probably because the handbook does not cover
  the question.

### Precision and recall

**Not measurable for risk or lookalike questions:** they have no answer key and
no relevant-passage label. A SQuAD passage cannot state company policy, but a
handbook passage is not thereby relevant. No relevance improvement is claimed.

Measurable only where an answer key exists (the answer's words are in a
passage; precision is the share of returned passages holding them):

| Questions | Strategy | Recall (top 3) | Precision |
|---|---|---|---|
| 53 handbook | everything | 47 of 53 | 62 of 159 |
| 53 handbook | handbook only | 48 of 53 | 63 of 159 |
| 160 SQuAD | everything | 120 of 160 | 150 of 480 |
| 160 SQuAD | handbook only | 1 of 160 | 2 of 480 |

The SQuAD rows show what a wrongly applied filter would cost. The gate flagged
none of the 160 SQuAD questions, so by the gate nothing was lost.

### False exclusions of handbook passages

None. No handbook passage in the unfiltered top 3 was missing from the filtered
one (0 of 750 questions), and the filtered top 3 was identical to the
application's own handbook index for 750 of 750. One answer pushed out by SQuAD
(hs-020) came back.

### Search time

This computer, 5 repeats of 750 questions, embedding excluded.

| Search | Median | 95th percentile |
|---|---|---|
| Trial index, everything | 2.55 ms | 3.82 ms |
| Trial index, handbook only | 8.55 ms | 13.00 ms |
| Application index | 2.08 ms | 3.14 ms |
| (Embedding one question, once) | 10.95 ms | 22.18 ms |

Filtering is slower but small next to a model call.

### Conclusion

For a flagged request the filter gives exactly what the application retrieves
today, so adding SQuAD would not change flagged requests. It does **not** protect
high-risk requests the gate misses (6 of 30 calibration high-risk questions
would still receive a general passage), nor lookalikes. The limit is the gate,
not the filter. Adopting it would also depart from the specification's single
knowledge base search, and is not adopted.

## Run it again

```
python data_prep.py kb-trial
python evaluate.py kb-compare --out results/dev/kb_trial_2/metrics.json
python evaluate.py kb-risk-search --out results/dev/kb_trial_risk_2/metrics.json
```
