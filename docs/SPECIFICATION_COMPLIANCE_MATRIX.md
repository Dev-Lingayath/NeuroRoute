# Specification compliance matrix

Source: `docs/NeuroRoute_Specification.pdf` v3.0. Checked 5 December 2026 on
branch `feature/graph-explorer-m1`. The changes are committed and pushed; the
latest commit is `fa654887eb75968aeef41dc6314bc740ceeb93c4`. `main` remains at
`84f7621`.

**Update, 6 December 2026 (uncommitted):** dynamic graph composition and a
calculator tool node were added (`router.compose_dynamic`,
`executor.Execution.calc_tool`, `tests/test_dynamic_graph.py`). No row's
status or the counts below were changed: the additions are described under
Deviations.

**Update, 7 December 2026 (uncommitted):** the label audit was rebuilt (row
33 and "Label audit workflow" below). Only row 33 was edited. Other rows still
describe 5 December; in particular row 31 is out of date, because the train,
tune and calibration split files have since been built. The counts below were
not changed.

## Status and evidence

| Status | Meaning |
|---|---|
| COMPLETE | Wired into the running application or command, with evidence. Not a claim of quality or accuracy. |
| PARTIAL | Some of it works, or it exists but is not wired in or not run for real. |
| MISSING | Not built or not produced. |
| BLOCKED | Waiting on the author, an approval or something outside the code. |

Evidence: **Real** = real local component run; **Mock** = tests with fakes only;
**Code** = read, not run; **None**.

"Priority" follows specification 13.2-13.3: Must, or Stretch (Should-have or
cut by an approved decision).

## Matrix

| # | Spec | Requirement | Priority | Where | Evidence | Status | Remaining work |
|---|---|---|---|---|---|---|---|
| 1 | 10.1 | Seven Python modules | Must | root `*.py` | Real | COMPLETE | |
| 2 | 10.1 | Prompt files answer, verifier, vision, rewrite, label | Must | `prompts/` | Code | PARTIAL | `vision.txt`, `label.txt` absent |
| 3 | 10.4 | Named test files | Must | `tests/` | Real | PARTIAL | `test_stats` and `test_grading` added (no bootstrap test, as no bootstrap exists); `test_integration` absent |
| 4 | 5.1 | Modality gate: text, image, audio | Must | `router.detect_modality` | Mock | PARTIAL | Text works; images and audio refused; no image upload in the app |
| 5 | 5.2 | Vision extraction and Vision graph | Stretch | none | None | MISSING | Stretch by approved decision |
| 6 | 5.3 | Two logistic-regression estimators | Must | `router.fit_estimator`, `evaluate.py model-study` | Real, development only | PARTIAL | Both estimators fitted on train and compared on tune in an offline study; not used by the application, which keeps keyword rules; no confusion matrices on test |
| 7 | 5.4 | Independent risk gate, rule layer | Must | `router.rule_hits`, `risk_gate` | Real | PARTIAL | Wired; recall 15/30 on calibration items and 10/15 on tune (development figures) |
| 8 | 5.4 | Risk similarity layer and tuned cutoffs | Must | `router.SimilarityScorer` | Mock | PARTIAL | Wired but off by default; no cutoffs; calibration blocked by the draft positive bank |
| 9 | 4.1 | Composer; high risk always Sentinel | Must | `router.compose` | Real | COMPLETE | |
| 10 | 4.2 | Fast graph | Must | `executor` | Real flow, scripted model; one live answer | PARTIAL | Live use beyond one answer |
| 11 | 4.2 | Grounded graph | Must | `executor` | Real search, scripted model | PARTIAL | Never run with a live model |
| 12 | 4.2 | Reason graph | Must | `executor` | Scripted | PARTIAL | Large model unverified |
| 13 | 4.2 | Grounded Reason graph | Must | `executor` | Mock | PARTIAL | Never run with real parts together |
| 14 | 4.2 | Safe graph | Must | `executor` | Real search, scripted model | PARTIAL | No real large model or verifier |
| 15 | 6.2 | Format check | Must | `executor.check_format` | Real | COMPLETE | |
| 16 | 6.2 | Calculator with restricted AST | Must | `executor.safe_eval`, `check_calc` | Real | COMPLETE | Checks arithmetic, not the choice of sum |
| 17 | 7, 10 | Retrieval: MiniLM + ChromaDB | Must | `data_prep` | Real | PARTIAL | Handbook only; no SQuAD articles; no retrieval cutoff |
| 18 | 6.2 | NLI per claim on two-sentence windows | Must | `executor.check_nli`, `LocalNLI` | Real | PARTIAL | Off by default; false contradictions; pages and API not run with it |
| 19 | 6.2 | NLI agreement on 30 hand-labelled pairs | Must | `results/diagnostics/` | Real | BLOCKED | Run: 24 of 30. Author to confirm they hand-labelled them |
| 20 | 6.2 | Fallback if NLI is unfit (smaller model, or verifier) | Must if invoked | none | None | MISSING | Decision needed |
| 21 | 6.2 | LLM verifier with strict JSON | Must | `executor.LLMVerifier`, `check_verifier` | Mock | BLOCKED | Large model not approved or verified |
| 22 | 6.3 | Reliability groups, Wilson, bars, n of 20 | Must | `lookup_reliability`, `wilson`, `decide` | Mock | PARTIAL | Logic wired; no `reliability.json` |
| 23 | 6.3 | High risk never accepted without a verifier pass | Must | `decide`, `_enforce_high_risk` | Mock | COMPLETE | |
| 24 | 6.5 | Failure-targeted escalation | Must | `executor._drive`, `next_escalation` | Real for calculator and NLI; Mock otherwise | PARTIAL | `add_retrieval` needs the unset cutoff |
| 25 | 6.5 | Budgets: escalations, calls, seconds | Must | `config.PROFILES` | Mock | COMPLETE | Values not revised from measured latency |
| 26 | 6.6 | Terminal statuses | Must | `config.TERMINAL_STATUSES` | Real and Mock | PARTIAL | ACCEPTED and UNREADABLE_IMAGE unreachable now; text says seven, table names six |
| 27 | 8.1, 10.3 | `llm_client`: cache, retries 2/4/8 s, logging | Must | `llm_client.py` | Mock; one live path | COMPLETE | Safeguards stricter than the specification |
| 28 | 4.4 | Trace as one object per request, in SQLite | Must | `executor.save_trace` | Mock; live mode | PARTIAL | Offline demo saves none; no export |
| 29 | 9.1, 12.2 | Tokens, shadow cost, latency per call and request | Must | `shadow_cost`, `Step`, trace totals | Mock; one live | PARTIAL | No per-graph or pipeline measurements |
| 30 | 8.2 | Hardware, memory, load and timing figures | Must | none | Two NLI diagnostics only | PARTIAL | [TO MEASURE] |
| 31 | 7.1-7.2 | Splits train 450, tune 150, calib 150 | Must | `data_prep.build_splits`, `dedupe` | Real files | PARTIAL | 450/150/150 built and matching `splits_manifest.json`; no near-duplicate above 0.95; test-overlap check not run |
| 32 | 7.3 | Test set (170) written by the author | Must | `data/test/` (not inspected) | None | BLOCKED | Author must write it; the AI draft does not qualify |
| 33 | 7.4 | 60-item label audit | Must | `data_prep.audit_sample`, `apply_audit`, `reviewed_view` | Mock | BLOCKED | Tool built and tested on synthetic data; not run on real splits; author labels not given; `data/audit/` empty |
| 34 | 7.5 | Freeze, `final-eval` tag | Must | none | None | MISSING | |
| 35 | 12.1 | Three fixed baselines | Must | `executor.run_baseline` (gated off) | Mock | MISSING | No pipeline runner, no runs |
| 36 | 12.2 | Grading and metrics | Must | `evaluate.py` (grading sheet, records) | Mock | PARTIAL | Key grading for ARC, SQuAD, GSM8K and offline routing metrics exist; no pipeline runner or pipeline metrics; blind grading is the author's |
| 37 | 12.1 | `evaluate.py --final` | Must | none | None | MISSING | |
| 38 | 12.2 | Paired bootstrap intervals | Stretch | none | None | MISSING | |
| 39 | 6.7 | Offline routing optimisation | Stretch | none | None | MISSING | Deferred by approval |
| 40 | 6.6 | Economy and Thorough profiles | Stretch | none | None | MISSING | Cut by approval |
| 41 | 11.1 | Live demo page | Must | `app.py` | Real (test harness) | PARTIAL | No profile selector, image upload, calculator or verifier detail panel; presets differ |
| 42 | 11.2 | Results page from `results/final/metrics.json` | Must | none | None | MISSING | |
| 43 | 12.3 | 3-minute demo | Must | `docs/FINAL_DEMO_SCRIPT.md` | Script only | BLOCKED | Rehearse and record |
| 44 | 12.3 | Escalation case from real logs | Must | none | None | MISSING | Scripted arithmetic case shown instead |
| 45 | 10.1 | README, pinned requirements, `.env.example` | Must | root | Code | PARTIAL | No results table or frozen hashes; clean-machine setup untried |
| 46 | 13, 14 | Results and reporting | Must | `results/dev/metrics.json` | Real, development only | PARTIAL | No final results |
| 47 | 15 | Submission form | Must | none | None | BLOCKED | Author fills it |

**Update, 8 December 2026 (uncommitted):** offline answer grading, the
`evaluate.py routing` command and a source-aware training gate were added.
Rows 3, 6, 7, 8, 31 and 36 and the counts were updated; other rows still
describe earlier dates.

**Update, 8 December 2026, model study (uncommitted):** rows 6, 8 and 31
and the counts were updated.

## Count

| Status | Rows |
|---|---|
| COMPLETE | 7 (1, 9, 15, 16, 23, 25, 27) |
| PARTIAL | 24 |
| MISSING | 10 (5, 20, 34, 35, 37, 38, 39, 40, 42, 44), of which 4 are stretch |
| BLOCKED | 6 (19, 21, 32, 33, 43, 47) |

## Deviations

- **Zero API budget.** Specification 9.3 says to enable billing if free limits
  cannot cover the runs. This project forbids billing and paid APIs
  (INR 0). Shadow cost is a list-price estimate, not a bill. If free limits are
  insufficient, the affected runs are reported as not done.
- Specification 13.3 lists items that are never cut. Of these, the frozen test
  set and the three baselines are **missing**, and the Safe graph's verifier and
  NLI are incomplete. These are shortfalls, not approved cuts.
- Optional React interface and local API: extra, not required.
- Specification 4.1 composes a graph from a hand-written routing table. The
  build adds `router.compose_dynamic`, which builds and dependency-checks the
  nodes per request, and a calculator tool graph for plain arithmetic. High
  risk still always gives the Safe nodes. The presets remain and are used
  with `dynamic=False` or a custom table. Fake components only.
- 13 handbook pages instead of 8.
- A contradiction in any window still blocks a pass, as specified, although the
  model makes false contradictions.
- Specification 7.4 has a large model label train, tune and calibration, and
  the author audit 60 of those labels. By the author's decision (7 December
  2026) the labels come from the author instead. The audit therefore compares
  the author with the labels in the split files (source-based guesses, and some
  Claude-drafted, author-approved labels), not with a labelling model, and it
  leaves calibration out.

## Label audit workflow

State on 7 December 2026: built and tested with synthetic data only. **No
real audit has been run**, the new code has never loaded the real split
files, and no classifier has been trained.

**Commands** (`python data_prep.py ...`): `audit-sample` writes
`data/audit/audit.csv` and `audit_map.json`; the author fills the sheet;
`apply-audit data/audit/audit.csv` records it and prints counts. The report
is printed, not saved to a file.

- **Scope.** 60 records, 15 for each reasoning/retrieval pair, from train and
  tune only. Calibration is never sampled or relabelled.
- **Input checks.** All three split files must match
  `splits_manifest.json`. A record belongs to the file that holds it. A
  calibration ID or question found in train or tune stops the audit.
- **Blind sheet.** It shows an opaque ID, the question and empty columns: no
  source, split or existing label. The wording itself may still hint at the
  source. Do not open `audit_map.json` while labelling.
- **Answers.** `simple` or `multi`, and `yes` or `no`; `unsure` in either
  column; `skip` in both. An empty cell means unfinished, and nothing is
  recorded.
- **Binding.** The map must list the number of records sampled, each record's
  hash must match, and each entry's question must be that record's own text.
- **Overwrite protection.** A sheet is replaced only if it is missing, blank,
  or the exact header with nothing in any cell below it. Any other content,
  wherever it is, is left untouched. Save it as "CSV UTF-8" with commas.
- **One session per folder.** An existing `audit_map.json` is never replaced,
  whatever the seed or size. To start again, move `audit.csv` and
  `audit_map.json` together to another folder; `apply-audit` on the moved
  sheet still uses its own map. Do not delete the map of a sheet you have
  filled: it is the only link to the records.
- **Ledger.** `data/audit/audit_ledger.jsonl` is append-only. Each entry
  holds the record ID, split, record hash and split-file hash. The same
  session cannot be added twice. Splits, manifest and review sheets are
  never written.
- **Corrections.** `data_prep.correct_audit_decision` (no command yet) adds a
  new entry with a required note. The first decision stays, and agreement is
  always measured from it. A later session on the same record is stored but
  changes nothing.
- **Reviewed view.** `data_prep.reviewed_view` gives train and tune copies
  carrying only the author's labels. Skipped, unreviewed and unsure labels
  are empty. No training code uses it yet.

**Limits**

- The real audit has not been done: no human review, no real sheet or ledger,
  and the code has never loaded the real split files.
- Excel itself has not been tried; tests only imitate its files.
- Two records with identical wording could be swapped unnoticed. Wording
  shared with calibration is refused; duplicates within train and tune are
  not checked.
- The sample-size check only compares two values written together into the
  map. It is self-consistency, not independent proof that the sample is the
  one drawn.
- The sheet carries no session ID. A sheet is accepted by another map only if
  every audit ID and question matches it.
- Only code that uses the reviewed view is protected. The split files still
  hold the old labels.
- Corrections have no command.
- The hash chain notices edited, removed or reordered earlier entries. It
  does not notice entries cut from the end, a deleted ledger, or a chain
  recalculated by hand. Keep the "ledger head" from each report.
- `audit_map.json` is not itself sealed: someone editing the sample size and
  the entries together would not be noticed.
- The manifest is not a trust anchor. Hashes show which data was judged, not
  that the data was right.
- Any change to a split file makes the existing ledger unusable.
- One author's labels are not objective ground truth.
- The code and its tests were written by the same AI assistant. There has
  been no independent review.

## Not checked

Rows marked Code or Mock were not exercised with real components. Test files
were not audited item by item against every specification sentence.
`data/test/` and `data/draft_test/` were not opened.
