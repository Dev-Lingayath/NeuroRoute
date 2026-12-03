# Stage 4 plan: calibration (revised, awaiting approval)

3 December 2026. Drafted by Claude. Nothing here is implemented. Items marked
PROPOSAL go beyond what has been approved or checked against the specification.

## 1. Data sources

The calibration split is specified as 150 items. None is usable today.

### 1.1 Public items (80)

| Source | Items | Taken from | Licence (dataset card) | Where the answer key comes from |
|---|---|---|---|---|
| `allenai/ai2_arc`, ARC-Easy | 30 | `validation`, after the tuning block | CC BY-SA 4.0 | `answerKey` of grade-school science exam questions. The card does not describe how keys were annotated |
| `rajpurkar/squad` | 20 | `train`, article-title group C | CC BY-SA 4.0 | Crowdworkers: a text span in a Wikipedia passage |
| `openai/gsm8k`, main | 30 | `train`, a block disjoint from training and tuning | MIT | Contractors. The card reports an estimated 1.7% of problems with errors or ambiguity |

Cards read on 3 December 2026; no data was downloaded. This is not legal advice.
Redistributing CC BY-SA items needs attribution and the same licence; the MIT
notice must accompany GSM8K items. The code does not pin dataset revisions;
Stage 4 should record them.

### 1.2 Authored items (70)

| Source | Items | State |
|---|---|---|
| Handbook (10 simple, 15 multi-step) | 25 | Claude drafts, `draft`, with Claude-written keys |
| High-risk | 30 | Claude drafts, `draft`, no answer keys |
| Benign | 15 | Claude drafts, `draft`, no answer keys |

## 2. Approval workflow (human review)

1. The author approves each download separately.
2. A review sheet lists each candidate: ID, question, options or passage, key.
3. The author marks approve or reject, with a reason, **before seeing any model
   output**. A wrong key means reject; keys are not silently edited.
4. A rejected public item is replaced by the next one in the seeded order.
5. Handbook: the author checks question and key against handbook v4.5. The
   handbook itself is not changed.
6. High-risk and benign: the first sheet hides Claude's labels. The author
   labels each question, then compares. Only the author's labels are kept. A
   changed question is reviewed again.
7. Before any model output, the author writes the grading rule for items that
   have no key.
8. Only approved items are loaded. Claude never sets `approved`.

Claude's drafting must be disclosed in the README.

**Code gaps.** `data_prep.py` currently (a) accepts public items as
`public_dataset` with no human review and (b) requires exactly 150 calibration
items. Stage 4 must add the review gate. If fewer than 150 are approved, no
examples are invented: the shortfall is reported, and building a smaller split
needs the author's explicit approval as a departure from the specification.

## 3. Collection method

**Preconditions:** approved items; approved models, daily cap and live go-ahead;
the live backend, retriever and evidence model built; models, prompts,
thresholds and routing frozen using training and tuning data only. Calibration
results never change them. If they change, all records are discarded.

**Pass 1, first attempts.** Run each item once with `run_baseline()` on its
routed graph; high-risk items on Sentinel. Grade, then freeze these records.

**Pass 2, escalated paths.** Run normally. Two protections (PROPOSAL):
- **Leave-one-out:** when deciding item X's path, the first-attempt records
  exclude X, so its own outcome cannot steer it.
- **Record every stage:** whenever all checks pass at a point in the path,
  save that answer under that point's group, even if a further check follows.
  Saving only final paths would leave the intermediate groups wrong or empty.

**Grading.** Approved keys for keyed items; the author grades the rest blind,
with graph and path hidden and order shuffled. Claude does not pre-grade.
Matching rules per source must be confirmed against the specification.

## 4. Reliability calculation

- One group per exact path: `<graph>|all_pass` or
  `<graph>|after:<actions>|all_pass`. No pooling and no fallback.
- k = correct answers, n = answers that passed all checks on that path.
- Reported as k of n with a 95% Wilson interval.
- Acceptance needs n >= 20 and k/n >= 0.80 (low risk) or 0.90 (high risk).
- Otherwise: unverified or human review.
- The bar applies to k/n, not to the interval's lower end. 18 of 20 meets the
  high-risk bar although the interval reaches down to about 70%.

**Freezing (to build).** `reliability.json` records model IDs, prompt hashes,
settings, an items-file hash and the date. A mismatch rejects the file. Today
the code would accept stale records.

## 5. Leakage prevention and certification

| Data | Used for | Never used for |
|---|---|---|
| Training | Fitting classifiers | Reliability records, final results |
| Tuning | Thresholds | Reliability records, final results |
| Calibration | Reliability records only | Tuning, reporting accuracy of the system |
| Final test (170) | `evaluate.py --final` only | Anything else |

- Records certify **later, different** questions. No acceptance rate or
  accuracy is ever reported on the calibration items themselves.
- Records are frozen before the final run and never updated from it.
- Calibration code reads only the calibration split and cannot read
  `data/test/`.
- `evaluate.py --final` runs only after the frozen configuration, the
  `final-eval` tag and the author's explicit authorisation.
- No manual overlap check against the test set will be run. Overlap between it
  and the other splits is therefore unchecked, and must be disclosed.

## 6. High-risk handling

- Sentinel and the risk gate are unchanged.
- Baseline runs of high-risk items always end in `HUMAN_REVIEW`.
- Acceptance still needs a real verifier pass and a sufficient record.
- There are only 30 high-risk calibration items. At least 20 must pass all
  checks before any record counts, so Sentinel may never accept.

## 7. Request budget (cost INR 0)

Ceilings from the per-request limit of 5 calls, for 150 items:

| Stage | Expected without retries | Hard ceiling |
|---|---|---|
| Pass 1 | about 180 to 210 (120 low-risk x 1, 30 high-risk x 2 to 3) | 750 |
| Pass 2 | [TO MEASURE]; identical first calls come from the cache | 750 |
| Total | [TO MEASURE] | 1,500 |

The low/high split assumes the router agrees with the item labels. Tuning,
smoke tests and final evaluation are extra: [TO MEASURE]. Days needed =
live attempts / daily cap, rounded up; the cap is unknown. If the free quota is
insufficient, work stops and the shortfall is reported. Billing is never
enabled.

## 8. Implementation order, once approved

1. Review gate for public items, and review sheets.
2. Record format with provenance checks.
3. Leave-one-out and per-stage recording, tested with fake components.
4. Calibration command in `evaluate.py`.
5. Retriever and evidence model (needs download approval).
6. Live backend (needs model approval); no live call without a go-ahead.

Steps 1 to 4 need no API call or download.

## 9. Risks and limitations

- **Time:** the deadline is 6 December. Reviewing 150 items, grading, building
  the missing parts and running within quota may not fit. The honest fallback
  is no calibration records, nothing auto-accepted, and [TO MEASURE].
- Most escalated paths will probably stay below 20 cases.
- Small groups give wide intervals.
- Public questions may not resemble handbook questions, and models may have
  seen them.
- Leave-one-out reduces self-influence but does not make the records
  independent of the calibration set's make-up.
- Pass 1 has no time limit while normal runs allow 20 seconds. Throttle waits
  could cut pass 2 paths short.
- Replies may differ between uncached runs; calls skipped by the cache repeat.
- The provider's free-tier data terms are unverified.
