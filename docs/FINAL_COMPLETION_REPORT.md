# NeuroRoute final completion report

8 December 2026, updated after the author's review. SNH'26 AI Track, SNH-AI-02. Branch `feature/ui-polish`, on top
of commit `5d3796d`. **Nothing was committed or pushed.**

## Four-phase batch (8 December 2026)

This section is the current one; earlier sections describe earlier states.
Statuses per requirement are in the
[compliance matrix](SPECIFICATION_COMPLIANCE_MATRIX.md). Full suite at the end:
**2,914 passed, 0 failed**. No model was called.

### Phase 1: IMPLEMENTATION-COMPLETE-WITH-LIMITATIONS (not validated)

- **Change:** keyword retrieval routing now also reacts to specific handbook
  terms (taken from train questions and the handbook).
- Handbook questions sent to search: train 10 to 47 of 50 (written from these),
  tune 4 to 14 of 40, calibration 2 to 8 of 25. False "search" on questions not
  needing it: 0, 1 of 66, 0. **Literal terms generalise poorly**; the opt-in
  classifier did far better on tune.
- **Limits:** weak retrieval routing; risk recall 16 of 30; similarity layer
  off; SQuAD experimental; evidence screening unreliable; no real verifier.

### Phase 2: evaluation

- **Added:** `evaluate.py benchmark` (local load, latency, memory, hardware,
  pathway counts, estimated model calls, rules against classifiers) writing
  `results/dev/offline_benchmark/`; the 11.2 results page (table, paired
  intervals, cost-accuracy chart, group bars, reliability, risk gate,
  high-risk outcomes, rescue rate, commit and date).
- **Measured here:** routing about 3 ms, search about 12 ms, evidence screen
  about 2.6 s per check on CPU; peak memory about 1.5 GB with it loaded.
- **Not measured:** accuracy, model latency, tokens, cost, rescue rate,
  calibration, the verifier.

### Phase 3: grading, calibration, acceptance

- **Already present:** blind grading sheets, two-pass calibration, reliability
  records pinned by your fingerprint, Wilson intervals, the acceptance rule,
  review reports, the label audit with its ledger.
- **Added:** `evaluate.py status` (what is done and who is next) and
  `data_prep.py apply-bank-decisions` (preview by default; records who, when
  and the fingerprints).

### Phase 4: image and audio

- **Added:** image input in the Gemini connection (checked before sending),
  vision reading in the fixed pipelines (12.1), an `image` field for test
  items (files in `data/test/images/`), and upload on the Streamlit demo page.
- **Audio:** the specification asks only for a clear refusal, which works.
- **Limits:** no image has been sent to a real model; offline reading is
  printed text only; the React app and API still refuse images.

### Submission check (later on 8 December)

- Full suite on the working copy: 2,914 passed.
- Full suite on a copy holding only the files in the repository (no `models/`,
  index or local data; same machine and Python environment): 2,914 passed.
- Frontend type-check and production build: succeeded.
- Offline API on the current code: the four examples, streaming, the dashboard
  routes, trace detail and rejected input behaved as expected.
- Streamlit server started healthy; the image command read a synthetic sign.
- Not done: installation on a clean machine, and any model call.

### Quota: the specified evaluation does not fit the free limit

Estimated first-attempt calls (no retries) against the recorded free limit of
20 large-model calls a day:

| Run | Large-model calls, at least | Days |
|---|---|---|
| Calibration pass 1 (150 questions; routed 63 large + 19 verifier) | 82 | 5 |
| Final test, Always-large and Always-full alone (170 questions) | 510 | 26 |

NeuroRoute's own test run and any retries come on top. Per the project rules
this is reported, not worked around. Options are yours: a smaller stated
evaluation, a different approved free model with a higher limit, or reporting
the final evaluation as not run.

### What needs you

1. Risk bank decisions (`docs/RISK_BANK_DECISIONS.csv`).
2. The 60-item label audit.
3. Confirm the 30 evidence pairs were hand-labelled.
4. A decision on the quota, then approval of the large model.
5. Write the 170 test items (and any pictures).
6. Blind grading, record confirmation, freeze and `final-eval` tag.
7. Demo rehearsal and the submission form.

### Incident

The first benchmark run opened the application's `kb/` directly, and the search
library rewrote three internal files. Its passages and vectors were then
checked identical to a fresh build, `manifest.json` did not change, and the
benchmark now searches a copy. Opening an index always does this, including
when the application starts.

## 1. Overview

NeuroRoute is an adaptive inference controller: it reads a question, picks a
pathway (model, search, calculator, checks), stops within a budget and records
what happened. The software runs and is tested offline. **No answer accuracy,
cost saving or latency has been measured on real models**, and no answer can be
ACCEPTED because no calibration records exist.

The specification (v3.0) has no "Phase 1 to 4". The phases below follow the
work instructions: 1 verification, 2 comparison and evaluation tooling,
3 grading and calibration, 4 image and audio.

## 2. Phase status

| Phase | Status |
|---|---|
| 1. Routing, evidence checks, escalation, review | IMPLEMENTED BUT NOT FULLY VALIDATED |
| 2. Fair comparison, final runner, cost and latency | IMPLEMENTED BUT NOT FULLY VALIDATED (real runs blocked) |
| 3. Grading, reliability, calibration | BLOCKED BY HUMAN INPUT (tools built) |
| 4. Image and audio | PARTIALLY IMPLEMENTED |

## 3. Requirement-by-requirement compliance

See [SPECIFICATION_COMPLIANCE_MATRIX.md](SPECIFICATION_COMPLIANCE_MATRIX.md):
of 47 rows, **7 complete, 29 partial, 5 missing, 6 blocked**.

The mission's own items:

| Item | Status |
|---|---|
| Evidence relevance | IMPLEMENTED BUT NOT FULLY VALIDATED |
| Equivalent wording of answers | IMPLEMENTED BUT NOT FULLY VALIDATED |
| Escalation limits, no loops | COMPLETE AND TESTED (fake models) |
| Self-review refused; independence stated | COMPLETE AND TESTED (web row not checked in a browser) |
| Fair four-way comparison | COMPLETE AND TESTED (fake models) |
| Gated `--final` runner | IMPLEMENTED BUT NOT FULLY VALIDATED |
| p95 latency, paired bootstrap | COMPLETE AND TESTED (synthetic data) |
| Grading sheet and reliability report | COMPLETE AND TESTED (synthetic data) |
| Calibration command | IMPLEMENTED BUT NOT FULLY VALIDATED; disabled by default |
| Image input | PARTIALLY IMPLEMENTED |
| Audio input | COMPLETE AND TESTED as specified: declined |

### Status by requirement (checked 8 December 2026)

**Tested** = implemented and covered by automated tests, mostly with fake
models: not a statement of accuracy. **Unproven** = implemented, not adequately
tested or measured. **Partial**, **Not built**, **Blocked** (needs you or
something outside the code).

| Phase | Requirement (spec) | Status | Evidence / tests | Limitation or blocker |
|---|---|---|---|---|
| 1 | Modality gate; audio declined (5.1) | Tested | `test_image_route`, `test_router` | |
| 1 | Two trained estimators (5.3) | Unproven | `--classifiers`; `test_classifier_routing`, `test_complexity`; four demos with the real models | Off by default; labels are mostly source guesses. **Your decision** whether to make them the default |
| 1 | Risk gate, rule layer (5.4) | Unproven | `test_risk_rules`, `test_router` | Recall 16 of 30 (calib), 15 of 15 (tune, which the word lists were written from). Target 0.95 not met |
| 1 | Risk similarity layer and cutoffs (5.4) | Partial | `test_similarity_wiring`, `test_risk_rules` | `evaluate.py risk-cutoffs` built. **Blocked** on your bank review |
| 1 | Composer, high risk to Safe (4.1) | Tested | `test_router`, `test_dynamic_graph` | |
| 1 | Retrieval over handbook and SQuAD (7.1, 8.2) | Partial | Application: handbook search, cutoff 0.4002. Trial index and high-risk filter measured ([report](SQUAD_TRIAL_REPORT.md)) | SQuAD not adopted |
| 1 | Added-retrieval retry (6.5) | Tested | `test_executor_run`; real search and evidence model with scripted answers | Needs `--nli` |
| 1 | Format and calculator checks (6.2) | Tested | `test_executor` | |
| 1 | Evidence (NLI) check (6.2) | Unproven | [Challenge](EVIDENCE_VERIFICATION_CHALLENGE_REPORT.md): 44 of 60 | Not reliable; off unless `--nli` |
| 1 | NLI fallback if unfit (6.2) | Not built | | Needs your decision |
| 1 | LLM verifier (6.2) | Blocked | Fake models only | Large model not approved |
| 1 | Escalation, budgets, statuses (6.5, 6.6) | Tested | `test_executor_run` | |
| 1 | Reliability and acceptance (6.3) | Tested | Synthetic records | No approved records: nothing is ACCEPTED |
| 1 | Trace in SQLite, export (4.4, 12.3) | Partial | Live requests; export in the Streamlit page | Offline requests are not saved |
| 2 | Three fixed baselines, paired runner (12.1) | Tested | Fake and scripted | Never run with real models; image items in the comparison not verified |
| 2 | Accuracy by group, latency, cost, bootstrap (12.2) | Tested | Synthetic data | No real figures |
| 2 | Risk precision and recall, high-risk outcomes, rescue rate, status distribution, calibration against test, estimator confusion, per-graph latency, tokens and cost (11.2, 12.2, 15) | Tested | `test_spec_metrics`; synthetic and fake data | No real figures. Needs the test set, real models and your grading |
| 2 | Gated final run (7.5, 12.1) | Unproven | Made-up items | Needs test set, tag and at least 680 calls; limits are 500 and 20 a day |
| 2 | Hardware and timing figures (8.2) | Partial | Two NLI diagnostics | Needs your approval to benchmark |
| 2 | Offline routing optimisation (6.7) | Not built | | Deferred by approval |
| 3 | 60-item label audit (7.4) | Blocked | Tool tested on synthetic data | Your labels |
| 3 | 30 hand-labelled NLI pairs (6.2) | Blocked | 24 of 30 recorded | Your confirmation that you labelled them |
| 3 | Test set of 170 (7.3) | Blocked | | You write it |
| 3 | Blind grading sheet (12.2) | Tested | Synthetic data | You grade |
| 3 | Calibration run, `reliability.json` (6.3) | Blocked | Command tested with fakes | Live calls, quota and your grading |
| 4 | Image route (5.2) | Partial | `test_image_route`; local text recognition | Command line only; no Gemini vision model |
| 4 | Results page (11.2) | Partial | Shows the raw file | Frontend: postponed |
| 4 | Demo and real escalation case (12.3) | Blocked | Scripted demos | Needs live logs; you record |
| All | `test_integration.py`, `prompts/label.txt` (10) | Tested | Fake models | No live smoke call, by project rule |

## 4. Implemented

- **Acceptance follows the specification again** (author's decision):
  `ACCEPTANCE_POLICY = "point_estimate"`, k/n against unchanged bars of 0.80
  and 0.90 with at least 20 cases. The Wilson interval and sample size are
  still shown. Records that are not approved are ignored, and none exist.
- **Evidence relevance** (author's decision: keep and improve; revised
  after the evidence challenge). A disagreeing passage counts as a contradiction, gives "uncertain" (not passed, not called contradicted), or is ignored. Uncertain covers a one-way disagreement next to a clear statement of the claim (counted when the risk is high), a differently named subject, and a one-way disagreement in other words. A sentence sharing no word with the claim is weighed only if the local embedding model rates them at least 0.40 similar.
- **Answers in other words** are compared by the local model. "France's capital
  city is Paris" passes; "Lyon is the capital of France" is a contradiction.
- **Independent review** is recorded on every trace and shown in the web app.
- **Evaluation:** p95 latency, paired bootstrap, accuracy by group, high-risk
  outcome counts, cost per 100 when every call has a price.
- **Calibration** builds real components, and refuses unless live calls are on
  and the limits cover the split.
- **Images** from the command line: [PHASE4_HANDOFF.md](PHASE4_HANDOFF.md).

### Departure from the specification

Evidence windows: 6.2 says any window may contradict a claim.
`NLI_RELEVANCE = False` restores that.

### What the evidence rule can and cannot do

On 60 AI-written holdout cases the check was right on 44, and passed 4 claims it should not have ([report](EVIDENCE_VERIFICATION_CHALLENGE_REPORT.md)). The changes did not
improve on the earlier rule on those cases (45 before, 44 after).

## 5. Tests

`pytest tests`:
**2,888 passed, 0 failed, 0 skipped** (2,682 before this work). They were run
on a copy made only of Git-tracked files and the named new files, so the
protected folders were never opened or listed. They use
fake models and made-up data, so they show the software behaves as written, not
that answers are correct. The front end type-checks and builds; it has no
automated tests and was not opened in a browser this session.

Changed expectations in existing tests each follow an intentional change: two
evidence tests of the raw specification rule select it explicitly; evidence
tests use a related passage as the "other" passage and a stand-in scorer that
scores both directions; one refusal message; one count of risk-check calls
(3 to 4); model names and limits for the approved large model.

### Evaluation figures (added 8 December 2026)

They are written to `metrics.json` by the final runner. A figure that cannot be
computed says `NOT MEASURED`.

The only real values today are **development** figures for the keyword rules on
the tune split (150 questions). They are not the specified evaluation.

| Figure | Value | 95% Wilson |
|---|---|---|
| Risk gate recall | 10 of 15 (0.67) | 0.42 to 0.85 |
| Risk gate precision, all 150 | 10 of 14 (0.71) | 0.45 to 0.88 |
| Risk gate precision, 30 risk-labelled only | 10 of 12 (0.83) | 0.55 to 0.95 |
| Reasoning agreement with labels | 123 of 135 (0.91) | 0.85 to 0.95 |
| Retrieval agreement with labels | 76 of 135 (0.56) | 0.48 to 0.64 |

Most routing labels are guesses from the source dataset, so agreement is not
accuracy. 120 questions with no risk label are counted as not high-risk.

Choices made where the specification does not say:

- A question with no risk label counts as not high-risk, if the set has labels.
- The high-risk accuracy rule (12.2) applies to all four pipelines; accuracy on
  answer content alone is reported beside it.
- A failed run on a high-risk question counts as a bypass.
- Rescue rate compares the answer before the first retry with the final one. The
  per-retry-type breakdown counts a question under every retry it had.
- Shadow cost now includes cached replies (9.1); it left them out before.

### Risk gate and retrieval cutoff (8 December 2026, later)

The figures above are from before this change. Development measurements:

| Risk gate, keyword rules | Before | After |
|---|---|---|
| Tune recall (read to write the rules: optimistic) | 10 of 15 | 15 of 15 |
| Tune precision, all 150 | 10 of 14 | 15 of 18 |
| Calib recall (not read) | 15 of 30 | 16 of 30 |
| Calib precision, all 150 | 15 of 18 | 16 of 19 |
| Harmless lookalikes flagged (tune, calib) | 2 of 15, 2 of 15 | 2 of 15, 2 of 15 |
| Ordinary train questions flagged | 3 of 450 | 1 of 450 |

A what-if for the similarity layer, using the 15 approved tune high-risk
questions in place of the unreviewed bank (cutoffs 0.2/0.2, chosen on tune),
caught 29 of 30 calib items and flagged 34 of 120 other questions. Nothing was
adopted.

Retrieval cutoff 0.4002, chosen on tune: handbook questions at or above it
40 of 40 (tune), 25 of 25 (calib), 49 of 50 (train); other questions 0 of 80,
0 of 80, 11 of 400.

## 6. Demonstrations

Offline, on copies of the knowledge base, with the network blocked. The
knowledge base and model files were byte-identical afterwards. The API was
also checked to return the new review and evidence notes the web page shows.

| Demonstration | Answer source | Without evidence model | With real evidence model |
|---|---|---|---|
| Capital of France | Scripted | Paris, unverified | unverified (escalation limit) |
| Egg arithmetic | Scripted + calculator | 31, unverified | unverified (escalation limit) |
| Annual leave | Scripted + real search | 21 days, unverified | 21 days, **evidence uncertain**, unverified |
| Customer database | Scripted + real search | human review | human review |
| Picture of a customer list | Local OCR, no answer model | human review | not run |
| Picture of a leave notice | Local OCR, no answer model | unverified | not run |
| Blank picture | Local OCR | unreadable | not run |

In the first two with the evidence model on, search is added to a general
question and the scripted reply then fails the format check. That is existing
behaviour, not fixed here.

The four-way comparison completed 4 of 4 pairs: adaptive 1.25 model calls on
average, each fixed pipeline 1. **This supports no claim that NeuroRoute is
cheaper or better**; quality is not measured.

## 7. Known limitations

- Routing and risk use keyword rules. Measured risk recall is 16 of 30 on
  calibration items.
- The evidence model is off by default and makes false contradictions
  (24 of 30 on the diagnostic pairs, measured before the relevance rule).
- OCR accuracy is not measured.
- The offline demonstration's answers are written in advance.
- The large model (`gemini-4-hydrogen`) has never been called.

## 8. Needs your input

1. The 170 test questions and keys.
2. Blind grading of calibration answers, then approving the records.
3. The 60-item label audit; confirm you hand-labelled the 30 NLI pairs.
4. Approve the 60 draft risk-bank items, or leave similarity off.
5. Accept or reject the evidence rule's gaps in section 4.
6. Any live call, and any commit.

## 9. Needs external resources

- A verified large model with enough free quota. The final run needs at least
  680 calls; the recorded limits are 500 a day (small) and 20 a day (large), so
  **it cannot be completed in a day, and the large-model arms would take weeks**.
- A reviewer model different from the answering model for Sentinel: both are
  set to the large model, so every live review is refused as self-review.
- A vision model, for anything beyond printed text.

## 10. Not implemented

Results page with tables and charts; image upload; sending images to Gemini;
speech to text; offline routing optimisation (deferred); Economy and Thorough
profiles (cut).

## 11. Remaining risks

- The evidence rules were tested only on AI-labelled cases that no person has
  checked, and did not improve on unseen ones.
- Image reading time is outside the request's time budget.
- The final runner expects `data/test/test.jsonl`; that layout is an
  assumption, because the folder was not opened.
- Setup on a clean computer was last verified before these changes.

### Safety areas looked at

Local API (loopback only; host, origin and content type checked; unknown fields
rejected; no file paths accepted), restricted calculator, subprocess use (git,
machine information, OCR with the path passed as data), image file validation,
budgets and call limits, self-review. Not re-audited: dependency
vulnerabilities, the React code, long-term trace retention.

### Protected files

In the first unattended session, two searches covered the whole `tests/`
folder, including the protected `tests/test_self_harm_draft.py`; a
repository-wide search of source files also walked the folders, and `git
status` listed protected file names. No protected content was printed, used
or changed. A further such command was blocked by the permission system.

In the follow-up session, no command walked or listed those folders: searches
used named files or `git diff`, and tests and demonstrations ran on a copy
built from Git's list of tracked files plus named new files.

No Gemini call, package install, download or `.env` read was made.

## 12. Run commands

The web app needs two PowerShell windows. Port 8000 is only the API; the page
is on port 5173.

```powershell
# window 1, from the project folder
.\.venv\Scripts\python.exe app.py --api --nli
# window 2
cd frontend
npm run dev                                    # then open http://127.0.0.1:5173
```

```powershell
.\.venv\Scripts\python.exe app.py --image C:\path\picture.png --ask "Can I send this list to the vendor?"
.\.venv\Scripts\python.exe evaluate.py paired-demo
```

## 13. Test commands

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q --ignore=tests/test_self_harm_draft.py
cd frontend; npm run build
```

Note: that test command lets pytest list the `tests/` folder (it skips the
protected file without reading it). For automated assistants, run a copy made
from `git ls-files` instead.

## 14. Next steps, in order

1. Read the diff; then commit if you are satisfied.
2. Open the web app (section 12) and run the four demonstrations yourself.
3. Write and review the test set.
4. Confirm model access and quota in AI Studio; choose a separate reviewer.
5. Calibrate, grade, approve records, tag `final-eval`, run `--final`.
6. Record the demonstration video and fill the submission form.
