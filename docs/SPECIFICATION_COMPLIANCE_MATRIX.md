# Specification compliance matrix

Source: `docs/NeuroRoute_Specification.pdf` v3.0. Rewritten 8 December 2026 on
branch `feature/ui-polish` (uncommitted work included), after the four-phase
batch. Statuses describe the code and its tests, not accuracy or safety.

## Status and evidence

| Status | Meaning |
|---|---|
| COMPLETE AND TESTED | Wired in, tested, and exercised enough for what the row asks |
| IMPLEMENTED, NOT FULLY VALIDATED | Built and tested, but not run with the real parts or data it needs |
| PARTIALLY IMPLEMENTED | Part of the requirement is missing or its target is not met |
| NOT IMPLEMENTED | Not built |
| BLOCKED BY USER INPUT | Waiting for your decision, writing, labelling or grading |
| BLOCKED BY EXTERNAL RESOURCE | Waiting for model quota, a real run or real logs |

Evidence: **Real** = real local component run; **Mock** = tests with fakes only;
**Code** = read, not run. "Priority" follows specification 13.2-13.3.

## Matrix

| # | Spec | Requirement | Priority | Where | Evidence | Status | Notes |
|---|---|---|---|---|---|---|---|
| 1 | 10.1 | Seven Python modules | Must | root `*.py` | Real | COMPLETE AND TESTED |  |
| 2 | 10.1 | Prompt files answer, verifier, vision, rewrite, label | Must | `prompts/` | Code | COMPLETE AND TESTED |  |
| 3 | 10.4 | Named test files | Must | `tests/` | Real | PARTIALLY IMPLEMENTED | All named files exist; no live smoke call (tests use the fake client by project rule) |
| 4 | 5.1 | Modality gate: text, image, audio | Must | `router.detect_modality` | Mock; real OCR once | IMPLEMENTED, NOT FULLY VALIDATED | Text, image and audio handled, upload on the Streamlit demo page. Offline requests are not stored, so an audio refusal is logged only in live mode |
| 5 | 5.2 | Vision extraction and Vision graph | Stretch | `executor.ModelImageReader`, `LocalOCR`, `app.run_upload` | Mock; real OCR on 3 synthetic pictures | IMPLEMENTED, NOT FULLY VALIDATED | Upload and CLI; offline Windows text recognition tried on synthetic pictures; Gemini image input built and tested with a fake client, never called; no 'Image question' preset |
| 6 | 5.3 | Two logistic-regression estimators | Must | `router.fit_estimator`, `app.py --classifiers` | Real, development only | IMPLEMENTED, NOT FULLY VALIDATED | Opt-in (`--classifiers`), fitted at start-up, not saved as `.pkl`; keyword rules are the default |
| 7 | 5.4 | Independent risk gate, rule layer | Must | `router.rule_hits`, `risk_gate` | Real | PARTIALLY IMPLEMENTED | Recall 16/30 on calibration items; target 0.95 not met |
| 8 | 5.4 | Risk similarity layer and tuned cutoffs | Must | `router.SimilarityScorer`, `evaluate.tune_risk_cutoffs` | Mock | BLOCKED BY USER INPUT | Wired and off. Needs your risk-bank decisions |
| 9 | 4.1 | Composer; high risk always Sentinel | Must | `router.compose` | Real | COMPLETE AND TESTED |  |
| 10 | 4.2 | Fast graph | Must | `executor` | Real flow, scripted model; one live answer | IMPLEMENTED, NOT FULLY VALIDATED | Scripted model; one live answer on older code |
| 11 | 4.2 | Grounded graph | Must | `executor` | Real search, scripted model | IMPLEMENTED, NOT FULLY VALIDATED | Real search, scripted model |
| 12 | 4.2 | Reason graph | Must | `executor` | Scripted | IMPLEMENTED, NOT FULLY VALIDATED | Large model never called |
| 13 | 4.2 | Grounded Reason graph | Must | `executor` | Mock | IMPLEMENTED, NOT FULLY VALIDATED | Never run with real parts together |
| 14 | 4.2 | Safe graph | Must | `executor` | Real search, scripted model | IMPLEMENTED, NOT FULLY VALIDATED | No real large model or verifier |
| 15 | 6.2 | Format check | Must | `executor.check_format` | Real | COMPLETE AND TESTED |  |
| 16 | 6.2 | Calculator with restricted AST | Must | `executor.safe_eval`, `check_calc` | Real | COMPLETE AND TESTED | Checks arithmetic, not the choice of sum |
| 17 | 7, 10 | Retrieval: MiniLM + ChromaDB | Must | `data_prep` | Real | PARTIALLY IMPLEMENTED | Handbook only in the application; SQuAD index is experimental. Keyword routing sends few policy questions to search |
| 18 | 6.2 | NLI per claim on two-sentence windows | Must | `executor.check_nli`, `LocalNLI` | Real | IMPLEMENTED, NOT FULLY VALIDATED | Evidence screening; false contradictions; relevance rule is a stated deviation |
| 19 | 6.2 | NLI agreement on 30 hand-labelled pairs | Must | `results/diagnostics/` | Real | BLOCKED BY USER INPUT | 24 of 30 measured; confirm you hand-labelled the pairs |
| 20 | 6.2 | Fallback if NLI is unfit (smaller model, or verifier) | Must if invoked | none | None | NOT IMPLEMENTED | Applies only if the evidence model fails to load or is too slow |
| 21 | 6.2 | LLM verifier with strict JSON | Must | `executor.LLMVerifier`, `check_verifier` | Mock | BLOCKED BY EXTERNAL RESOURCE | Needs the large model's quota and your approval |
| 22 | 6.3 | Reliability groups, Wilson, bars, n of 20 | Must | `lookup_reliability`, `wilson`, `decide` | Mock | IMPLEMENTED, NOT FULLY VALIDATED | Logic tested; no `reliability.json` yet (rows 21, 32-34) |
| 23 | 6.3 | High risk never accepted without a verifier pass | Must | `decide`, `_enforce_high_risk` | Mock | COMPLETE AND TESTED |  |
| 24 | 6.5 | Failure-targeted escalation | Must | `executor._drive`, `next_escalation` | Real for calculator, NLI and added retrieval (scripted answers); Mock otherwise | IMPLEMENTED, NOT FULLY VALIDATED | Real calculator, search and evidence parts with scripted answers |
| 25 | 6.5 | Budgets: escalations, calls, seconds | Must | `config.PROFILES` | Mock | COMPLETE AND TESTED | Values not revised from measured latency |
| 26 | 6.6 | Terminal statuses | Must | `config.TERMINAL_STATUSES` | Real and Mock | IMPLEMENTED, NOT FULLY VALIDATED | ACCEPTED unreachable without records; specification says seven and names six |
| 27 | 8.1, 10.3 | `llm_client`: cache, retries 2/4/8 s, logging | Must | `llm_client.py` | Mock; one live path | IMPLEMENTED, NOT FULLY VALIDATED | Cache, retries and logging tested; image input new and never called live |
| 28 | 4.4 | Trace as one object per request, in SQLite | Must | `executor.save_trace` | Mock; live mode | PARTIALLY IMPLEMENTED | Offline demo saves none; no export |
| 29 | 9.1, 12.2 | Tokens, shadow cost, latency per call and request | Must | `shadow_cost`, `Step`, trace totals | Mock; one live | PARTIALLY IMPLEMENTED | Recorded per call; **the large model has no price entry, so no shadow cost can be computed for it** |
| 30 | 8.2 | Hardware, memory, load and timing figures | Must | `evaluate.run_offline_benchmark` | Real | IMPLEMENTED, NOT FULLY VALIDATED | `evaluate.py benchmark`: local load, latency and memory on this machine; no model latency |
| 31 | 7.1-7.2 | Splits train 450, tune 150, calib 150 | Must | `data_prep.build_splits`, `dedupe` | Real files | PARTIALLY IMPLEMENTED | 450/150/150 built; near-duplicate step skipped by your choice; test overlap not checked |
| 32 | 7.3 | Test set (170) written by the author | Must | `data/test/` (not inspected) | None | BLOCKED BY USER INPUT | You write the 170 test items |
| 33 | 7.4 | 60-item label audit | Must | `data_prep.audit_sample`, `apply_audit`, `reviewed_view` | Mock | BLOCKED BY USER INPUT | You label the 60-item sheet |
| 34 | 7.5 | Freeze, `final-eval` tag | Must | none | None | BLOCKED BY USER INPUT | Freeze commit and `final-eval` tag |
| 35 | 12.1 | Three fixed baselines | Must | `executor.run_baseline`, `evaluate.run_paired` | Fake and scripted | IMPLEMENTED, NOT FULLY VALIDATED | Runner now reads images too; never run with real models |
| 36 | 12.2 | Grading and metrics | Must | `evaluate.summarise`, `grade`, `review_export` | Synthetic and fake | IMPLEMENTED, NOT FULLY VALIDATED | All 12.2 figures computed; no real values |
| 37 | 12.1 | `evaluate.py --final` | Must | `evaluate.final_main`, `run_final`, `final_regrade` | Fake only | BLOCKED BY EXTERNAL RESOURCE | Free large-model limit is far too small (see Completion report) |
| 38 | 12.2 | Paired bootstrap intervals | Stretch | `evaluate.paired_bootstrap` | Synthetic | IMPLEMENTED, NOT FULLY VALIDATED | Synthetic figures only |
| 39 | 6.7 | Offline routing optimisation | Stretch | none | None | NOT IMPLEMENTED | Deferred by approval |
| 40 | 6.6 | Economy and Thorough profiles | Stretch | none | None | NOT IMPLEMENTED | Cut by approval |
| 41 | 11.1 | Live demo page | Must | `app.py` | Real (test harness) | PARTIALLY IMPLEMENTED | Image upload added; no profile selector (only Balanced is approved), calculator or verifier detail panel; presets differ |
| 42 | 11.2 | Results page from `results/final/metrics.json` | Must | `app.final_results`, `show_final_results` | Code | IMPLEMENTED, NOT FULLY VALIDATED | Tables and charts of 11.2 built; tested with made-up files; no final file exists |
| 43 | 12.3 | 3-minute demo | Must | `docs/FINAL_DEMO_SCRIPT.md` | Script only | BLOCKED BY USER INPUT | Rehearse and record |
| 44 | 12.3 | Escalation case from real logs | Must | none | None | BLOCKED BY EXTERNAL RESOURCE | Needs real logs from live runs |
| 45 | 10.1 | README, pinned requirements, `.env.example` | Must | root | Code | PARTIALLY IMPLEMENTED | No results table or frozen hashes; clean-machine setup untried |
| 46 | 13, 14 | Results and reporting | Must | `results/dev/metrics.json` | Real, development only | BLOCKED BY EXTERNAL RESOURCE | No final results |
| 47 | 15 | Submission form | Must | none | None | BLOCKED BY USER INPUT | You fill the form |

## Count

| Status | Rows |
|---|---|
| COMPLETE AND TESTED | 7 (1, 2, 9, 15, 16, 23, 25) |
| IMPLEMENTED, NOT FULLY VALIDATED | 18 (4, 5, 6, 10, 11, 12, 13, 14, 18, 22, 24, 26, 27, 30, 35, 36, 38, 42) |
| PARTIALLY IMPLEMENTED | 8 (3, 7, 17, 28, 29, 31, 41, 45) |
| NOT IMPLEMENTED | 3 (20, 39, 40) |
| BLOCKED BY USER INPUT | 7 (8, 19, 32, 33, 34, 43, 47) |
| BLOCKED BY EXTERNAL RESOURCE | 4 (21, 37, 44, 46) |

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
- Evidence relevance (8 December 2026, author's decision): not every window
  can veto a claim. The rule is described in the README; `NLI_RELEVANCE =
  False` restores specification 6.2.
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
