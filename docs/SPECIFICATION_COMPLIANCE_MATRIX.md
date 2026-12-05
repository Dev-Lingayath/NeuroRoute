# Specification compliance matrix

Source: `docs/NeuroRoute_Specification.pdf` v3.0. Checked 5 December 2026 on
branch `feature/graph-explorer-m1`. The changes are committed and pushed; the
latest commit is `fa654887eb75968aeef41dc6314bc740ceeb93c4`. `main` remains at
`84f7621`.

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
| 3 | 10.4 | Named test files | Must | `tests/` | Real | PARTIAL | `test_stats`, `test_grading`, `test_integration` absent |
| 4 | 5.1 | Modality gate: text, image, audio | Must | `router.detect_modality` | Mock | PARTIAL | Text works; images and audio refused; no image upload in the app |
| 5 | 5.2 | Vision extraction and Vision graph | Stretch | none | None | MISSING | Stretch by approved decision |
| 6 | 5.3 | Two logistic-regression estimators | Must | `router.features`, estimator protocol | Code | MISSING | Keyword rules used; no training data or model |
| 7 | 5.4 | Independent risk gate, rule layer | Must | `router.rule_hits`, `risk_gate` | Real | PARTIAL | Wired; recall 15/30 on development items |
| 8 | 5.4 | Risk similarity layer and tuned cutoffs | Must | `router.SimilarityScorer` | Mock | PARTIAL | **Not wired**; no cutoffs; positive bank draft |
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
| 31 | 7.1-7.2 | Splits train 450, tune 150, calib 150 | Must | `data_prep.build_splits`, `dedupe` | Mock | MISSING | Split files do not exist; only authored handbook and risk items |
| 32 | 7.3 | Test set (170) written by the author | Must | `data/test/` (not inspected) | None | BLOCKED | Author must write it; the AI draft does not qualify |
| 33 | 7.4 | 60-item label audit | Must | `data_prep.audit_sample`, `apply_audit` | Mock | BLOCKED | `data/audit/` empty |
| 34 | 7.5 | Freeze, `final-eval` tag | Must | none | None | MISSING | |
| 35 | 12.1 | Three fixed baselines | Must | `executor.run_baseline` (gated off) | Mock | MISSING | No pipeline runner, no runs |
| 36 | 12.2 | Grading and metrics | Must | `evaluate.py` (grading sheet, records) | Mock | PARTIAL | No key-based grading or pipeline metrics; blind grading is the author's |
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

## Count

| Status | Rows |
|---|---|
| COMPLETE | 7 (1, 9, 15, 16, 23, 25, 27) |
| PARTIAL | 22 |
| MISSING | 12 (5, 6, 20, 31, 34, 35, 37, 38, 39, 40, 42, 44), of which 4 are stretch |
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
- 13 handbook pages instead of 8.
- A contradiction in any window still blocks a pass, as specified, although the
  model makes false contradictions.

## Not checked

Rows marked Code or Mock were not exercised with real components. Test files
were not audited item by item against every specification sentence.
`data/test/` and `data/draft_test/` were not opened.
