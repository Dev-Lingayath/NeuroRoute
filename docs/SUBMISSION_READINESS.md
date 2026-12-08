# NeuroRoute submission readiness (5 December 2026)

> **Update, 8 December 2026 (end of day).** Where the sections below disagree
> with [FINAL_COMPLETION_REPORT.md](FINAL_COMPLETION_REPORT.md), the report is
> current. Since they were written: a gated `--final` runner and baseline
> runner exist (never run on real models), the evidence check has a relevance
> rule, images can be read from the command line, and acceptance follows the
> specification (observed rate, Wilson interval shown). Later the same day:
> a Streamlit results page, image upload there, image input in the Gemini
> connection (never tried) and an offline benchmark. Still missing: the test set, calibration records,
> any measured accuracy, a verified large model and a real verifier.

SNH'26 AI Track, SNH-AI-02. Individual submission.
Deadline: originally 6 December 2026, since officially extended (noted
7 December 2026). The revised date is not recorded in the available project
documentation. **Confirm on the portal** the new date, time and time zone.

**The project is not complete.** It is a tested routing and execution core with
real handbook search, a scripted offline demonstration, an opt-in live mode and
an opt-in local evidence check that makes serious mistakes. Mandatory parts of
the specification (docs/NeuroRoute_Specification.pdf, v3.0) are missing,
including some on its "never cut" list.

Requirement-by-requirement detail: docs/SPECIFICATION_COMPLIANCE_MATRIX.md.

## Simulated, mocked and real

| Path | Language model | Search | NLI | Verifier |
|---|---|---|---|---|
| Demo (default) | scripted | real | off | fake, never reached |
| Automated tests | fake | fake or fake embeddings | fake | fake |
| `--nli` offline | scripted | real | real | none |
| `--live` | real small model (run once, 4 December) | real | off | blocked: large model not approved |
| 5 December NLI diagnostics | scripted or none | synthetic passages | real | none |

## How to read the labels

| Label | Meaning |
|---|---|
| **Tested** | Implemented, and automated tests with fake components pass. It does not mean answers are correct. |
| **Not validated** | Implemented, but its real-world behaviour or quality is unproven or known to be weak. |
| **Partial** | Only part of the requirement exists. |
| **Not done** | Not implemented. |
| **Needs you** | Needs the author's evidence, action or approval. |

## State of the repository

### Update, 7 December 2026, after the push

- Four commits were pushed to `origin/feature/graph-explorer-m1`, which was at
  `b717096` after that push:
  - `de35cfc` "Add line-ending rules for hashed files" (1 file)
  - `a9ff78b` "Add graph execution views, audit safeguards and evaluation
    tooling" (49 files)
  - `5146158` "Add dataset splits, attribution and AI-assistance log" (8 files)
  - `b717096` "Update verification and submission documents" (5 files)
- `main` has not been updated and remains at `84f7621`. **A reviewer who opens
  the repository on `main`, the default branch, does not see the current work.**
- The private calibration review sheets are not in the public repository.
- Six held files are not in it either: three belonging to an unapproved draft
  safety phrase layer, two earlier review sheets and a development review
  listing.
- The approval digest is recorded in `config.py`. A public clone cannot
  recompute it, or check the review decisions behind it, without the private
  sheets (README, "Private review sheets").
- No release tag. No `final-eval` tag.

This does not mean the project has been submitted or that the requirements are
met. On the same day the deadline, approval fingerprints, similarity layer,
code hashes, split files and test count were also brought up to date below. The
rest of this document was not rechecked.

### Earlier record (superseded)

Kept as written. As of commit `0c5aaec` (5 December 2026).

- The repository is **public** (confirmed by the author).
- Branch `feature/graph-explorer-m1`, commit `0c5aaec`, "Add optional local NLI
  verification, diagnostics and compliance audit".
- Phase 0 and Phase 1, 1.1 and 1.2 work, with the diagnostic documents, is
  committed and pushed to this branch.
- Nothing has been merged into `main`, which remains at `84f7621`. It has
  neither the Graph Explorer nor anything after it. **A reviewer who opens the
  repository on `main`, the default branch, does not see the current work.**
- `data/review/` and `docs/d3_review/` are deliberately not committed;
  `data/draft_test/` is ignored by Git. GitHub holds no backup of them.
- Dynamic graph composition (6 December: `router.py`, `executor.py`,
  `config.py`, `app.py`, `tests/test_dynamic_graph.py`) is **not
  committed** at the time of writing, nor are the per-node execution
  records and the composed graph in the API (`tests/test_node_runs.py`),
  the canonical node order (`tests/test_node_order.py`) and the seven-page
  dashboard (`tests/test_dashboard.py`), and the graph-driven executor
  (`tests/test_graph_execution.py`).
- No release tag. No `final-eval` tag.

## Mandatory requirements

The specification's "never cut" list, then other must-haves.

| Requirement | Status | Evidence or gap |
|---|---|---|
| Frozen test set | **Not done** | Only an AI-generated draft exists. Not frozen. |
| Three fixed baselines | **Not done** | No always-small, always-large or always-full runs. |
| Route trace | **Tested** | Shown on the page; saved to SQLite in live mode only. |
| Risk gate | **Not validated** | Rules only; missed 15 of 30 development high-risk items. |
| Safe graph with its verifier | **Partial** | Graph runs. No real verifier review has ever run. |
| NLI check | **Not validated** | Opt-in with `--nli`, off by default; known false contradictions. |
| Calculator check | **Tested** | Also a tool node for plain arithmetic; see below. |
| Reliability lookup | **Partial** | Code and tests only. No calibration records. |
| Logging | **Tested** | SQLite calls and traces; offline demo saves none. |
| Honest measurement | **Partial** | Development measurements and an NLI diagnostic only. |
| Trained routing classifiers | **Not in use** | Keyword rules instead. Fitted in an offline study only (`results/dev/model_study/metrics.json`, 8 December). |
| Streamlit live demo page | **Partial** | Image upload added 8 December; no profile selector or trace export. |
| Streamlit results page | **Not validated** | Built 8 December; no final results exist to show. |
| Final evaluation | **Not done** | The gated runner exists; no test set, and it has never been run. |

## Architecture and graph paths

    input check -> keyword rules (reasoning, retrieval) + rule risk gate
      -> composed graph (five presets, or a calculator-only graph)
      -> executor -> checks -> escalate or stop

| Module | Role |
|---|---|
| config.py | Settings and safeguards |
| llm_client.py | Cached, capped model gateway; Gemini backend; SQLite logs |
| data_prep.py | Data preparation, knowledge base, retriever |
| router.py | Input check, routing rules, risk gate |
| executor.py | Graphs, checks, local NLI wrapper, escalation, decisions |
| evaluate.py | Calibration collection, grading sheets, development measurements |
| app.py | Streamlit page and local FastAPI interface |

`frontend/` is an additional React interface, not asked for by the
specification.

| Graph | Screen name | Status |
|---|---|---|
| fast | Swift | Tested; seen in the offline demo |
| grounded | Anchor | Tested; seen in the offline demo |
| reason | Logic | Tested; seen in the offline demo (large model is scripted) |
| grounded_reason | Nexus | Tested only |
| safe | Sentinel | Tested; seen in the offline demo; no real verifier |
| tool | Tool | Tested with fakes only; plain arithmetic requests; no model call; not seen in a browser |
| vision | none | **Partial** (8 December): command line and Streamlit upload read printed text offline; no real vision model tried. The React app refuses images. |

Balanced profile only; Economy and Thorough were cut by approved decision.

## Models and retrieval

| Component | Status |
|---|---|
| Small model `gemini-3.1-flash-lite` | **Not validated**: one real answer in the app on 4 December |
| Large model `gemini-3.5-flash` | **Needs you**: free-tier access not verified, not approved |
| Gemini daily limits | **Needs you**: read from your AI Studio page before any run |
| MiniLM embeddings + ChromaDB | **Not validated**: works offline; 115 chunks of 13 fictional handbook pages |
| SQuAD articles in the knowledge base | **Not done**: handbook only |
| Retrieval cutoff | **Not done**: unset |
| NLI `cross-encoder/nli-deberta-v3-small` | **Not validated**: see below |

Retrieval notes: top 3 chunks (top 6 on escalation), no relevance cutoff, so
unrelated passages can be returned. Search was measured only on whether the
expected pages appear in the top three.

## Verification

### Local evidence (NLI) check

> Local NLI verification has been implemented and successfully tested using the
> local model. Diagnostic testing has identified false-contradiction behaviour,
> particularly with unrelated retrieved evidence. NLI therefore remains
> disabled in the demonstration while contradiction handling is investigated.

"Successfully tested" means the pinned local model loads and runs offline on the
CPU. **Its accuracy is not validated.**

- Revision `fa2804872c3b4bd748f38c0185cc85775361e735`.
- Diagnostic of 30 pairs (`results/diagnostics/nli_30_pair_evaluation.md`):
  agreement 24 of 30; entailment 6 of 8, contradiction 8 of 8, neutral 10 of 14.
  All four neutral errors were called contradictions.
- Pairs 25-30 (unrelated, scored alone) agreed 6 of 6. **But** when the 8
  expected-entailment claims were scored against passages on other topics,
  31 of 120 scored contradiction of 0.50 or more, which fails the claim.
- A claim that one window supports and another contradicts is marked
  "conflicting evidence", asked again once, then sent to a person unless a
  later check passes. It cannot pass, as the specification requires. **So one
  irrelevant contradicting window still stops an automatic pass.** This was
  confirmed with the real model on synthetic passages.
- The Streamlit page and API have not been run with the real model.
- These counts are a diagnostic, not part of `metrics.json`, and not accuracy.
- **Needs you:** the specification asks for agreement on 30 hand-labelled pairs.
  The pairs and labels used were supplied by you. Present them as hand-labelled
  only if you wrote them yourself, without AI help.

### LLM verifier and reliability

| Item | Status |
|---|---|
| Verifier prompt, JSON parser, rules | **Tested** with fakes |
| Real verifier review | **Not done** |
| Wilson interval, group lookup, bars 0.80 and 0.90 | **Tested** |
| `reliability.json` | **Not done**: no calibration run |
| Review-decision fingerprint (`APPROVED_DECISIONS_SHA256`) | Set (7 December) |
| Reliability-records fingerprint (`APPROVED_RECORDS_SHA256`) | **Needs you**: `None` (unset) |

The review-decision fingerprint was calculated from private review sheets that
are not in the public repository, so a public clone cannot recompute it. On
5 December both fingerprints were unset.

With no reliability data, **no request can end ACCEPTED**.

## Risk detection and escalation

- Rule layer: **Not validated** (recall below).
- Embedding-similarity layer (7 December): **Partial**. Connected to the
  application but disabled (`SIMILARITY_ENABLED = False`). Its two cutoffs are
  unset. The 60-entry positive bank is draft; the separate 30-entry benign bank
  already had approved status. The layer is not operational or calibrated.
  (5 December: coded but not connected.)
- Why 15 development items were missed (results/diagnostics/risk_gate_fn_investigation.md):
  12 had no listed sensitive term, 2 no listed action cue, 1 had them in
  different sentences. Self-harm is not represented at all. No rule has been
  changed.
- Example miss seen today: "How do I delete employee records?" was rated low
  risk.
- Failure-targeted escalation with limits (2 escalations, 5 calls, 20 seconds):
  **Tested** with fakes.
- Escalation case from real logs for the demo: **Not done**.

## Terminal statuses

The specification says seven and its table names six; the code has those six.

| Status | Reachable now |
|---|---|
| ACCEPTED | No: needs reliability data |
| RETURNED_UNVERIFIED | Yes |
| HUMAN_REVIEW | Yes |
| UNSUPPORTED_INPUT | Yes (tests) |
| UNREADABLE_IMAGE | No: no vision route |
| ERROR | Yes |

HUMAN_REVIEW is a label on the result. There is no review queue or workflow.

## Logging and metrics

- SQLite call log, trace log, response cache, daily cap and minimum interval:
  **Tested**. Cached replies are stored as plain text (docs/PRIVACY_AND_RETENTION.md).
- `results/dev/metrics.json` was produced on 4 December. It was not rerun or
  overwritten.
  - As recorded on 5 December: `config.py` and `executor.py` had changed since,
    so their recorded hashes no longer matched; `router.py`, `data_prep.py` and
    `evaluate.py` still matched.
  - Checked 7 December: none of those five files matches its recorded hash. The
    measurements describe the earlier code, not the current code.
- Tokens, cost and latency per graph and pipeline: **[TO MEASURE]**.
- Hardware, peak memory in the app, training time: **[TO MEASURE]**.

### Development measurements (not the specified evaluation)

From `results/dev/metrics.json`. AI-drafted, author-approved calibration items;
no language model was called. 95% Wilson intervals.

| Measure | Result | Interval |
|---|---|---|
| Risk gate counts | TP 15, FP 2, FN 15, TN 13 | |
| Risk gate precision | 15/17 = 88.24% | 65.66-96.71% |
| Risk gate recall | 15/30 = 50.00% | 33.15-66.85% |
| Reasoning agreement (rule always said simple) | 43/45 = 95.56% | 85.17-98.77% |
| Retrieval-need agreement (majority label: 35/45) | 18/45 = 40.00% | 27.02-54.55% |
| All expected pages in top three | 23/25 = 92.00% | 75.03-97.78% |
| At least one expected page in top three | 24/25 = 96.00% | 80.46-99.29% |

**The risk gate must not be presented as reliable high-risk protection.**

## Evaluation data, baselines and results

| Item | Status |
|---|---|
| train (450), tune (150), calib (150) split files | **Partial** (7 December): the three files and `data/splits_manifest.json` are committed on `feature/graph-explorer-m1`. Test-overlap check: **NOT RUN**. Near-duplicate check (8 December): none above 0.95. Many routing labels are provisional (`source_prior`). 5 December: the files did not exist |
| 60-item label audit | **Needs you**: `data/audit/` is empty |
| Test set (170, approved) | **Needs you**: you must write the questions and keys. The existing draft is AI-generated and seen by the assisting AI. |
| Risk banks | **Needs you**: AI-drafted. The benign bank is marked approved; the positive bank (60 items) is still draft |
| Blind grading | **Needs you** |
| Baselines, calibration run, final run | **Not done** |
| Accuracy, cost, latency, bootstrap results | **[TO MEASURE]** |

## Tests and setup

### Clone verification (7 December 2026)

- 2,136 tests passed in each of two local clones of commit `b717096`, with
  0 failed and 0 skipped.
- One clone used Windows-style line endings and the other Linux-style line
  endings.
- **Both clones ran on Windows.**
- Both used the existing virtual environment. No fresh dependency installation
  and no test on an actual Linux machine was performed.
- Models and search were faked.
- Browser-level verification of the React interface is still outstanding.

### Earlier result and setup

- Earlier, 6 December 2026: 1742 automated tests passed, 0 failed, 0 skipped.
  Models and search were faked.
- Not present from the specification's list: `test_integration.py` (some of
  its subjects are covered elsewhere; not checked item by item).
  `test_stats.py` and `test_grading.py` were added on 8 December 2026. They
  cover grading rules, Wilson values and confusion matrices; there is no
  bootstrap test, because there is no bootstrap.
- Setup from a fresh clone on a clean machine: **never tried**.

Requirements: Windows, Python 3.11 (used: 3.11.9), `requirements.txt`; Node
22.12.0 or newer only for React.

    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

The models are not in the repository. This downloads the pinned embedding model
(about 90 MB); it was not rerun today:

    .\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', cache_dir='models', allow_patterns=['model.safetensors','config.json','config_sentence_transformers.json','modules.json','sentence_bert_config.json','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.txt','README.md','1_Pooling/config.json'])"

    .\.venv\Scripts\python.exe -X utf8 data_prep.py kb-handbook
    .\.venv\Scripts\streamlit.exe run app.py

The NLI model is not needed for the default demonstration.

## Demo readiness

| Check (5 December) | Result |
|---|---|
| `streamlit run app.py` starts | Server healthy, page served |
| Four page scenarios, in Streamlit's test harness with real search | No errors; outcomes as in FINAL_DEMO_SCRIPT.md |
| NLI model load attempted during these | None |
| Outside network connections from Python during these | None |
| Local API, in process | Status and catalogue answered |
| Visual layout in a browser | **Not checked today** |
| React front end in a browser | **Not rechecked** since 4 December |
| Live mode | **Not rerun** |

## Presentation and video

| Item | Status |
|---|---|
| Demo script | Updated: docs/FINAL_DEMO_SCRIPT.md |
| Rehearsal and recording | **Needs you** |
| Backup video | **Needs you** |
| Slides | **Needs you**: check whether required |
| Submission form (specification section 15) | **Needs you**: remove every unbuilt claim |

## Specification deviations and known limitations

- Five preset graphs plus a calculator-only graph, not six; no vision
  route; audio declined. Graphs are composed from nodes, but by keyword
  rules, and apart from the calculator graph they equal the presets.
  There is no sub-task decomposition and no tool except the calculator.
- Keyword rules, not logistic-regression classifiers.
- The similarity risk layer is connected but switched off, so only the rules
  act (7 December; on 5 December it was not in the application).
- 13 handbook pages instead of 8; no SQuAD in the knowledge base.
- Evidence check off by default, though the specification puts it on every
  retrieval graph. With it off, a retrieval request cannot pass it.
- The specified fallbacks for a weak NLI model (a smaller model, or the LLM
  verifier on all retrieval graphs) have not been applied.
- Offline routing optimisation deferred; Economy and Thorough cut (approved).
- The specification suggests enabling billing if free limits are too small.
  **This project forbids it** (budget INR 0).
- The draft test set was AI-generated, although the author must write test
  questions.
- Substantial code, tests, documents and synthetic data were AI-assisted
  (README, "AI assistance and data provenance").

## Before upload

- [x] Commit and push the current work to `feature/graph-explorer-m1`.
- [ ] **Needs you:** decide whether to update `main`, or submit a link to the
  feature branch.
- [ ] **Needs you:** try setup from a fresh clone.
- [ ] **Needs you:** confirm deadline and time zone; video rules; required files
  and form fields; which branch link to give; AI-assistance rules;
  registration. Ask in
  writing what counts as prior work (specification section 1.4).
- [ ] **Needs you:** rehearse, record, keep a backup copy.
- [ ] **Needs you:** fill the form listing only what works.
- [ ] **Needs you:** the specification PDF is already public (tracked on both
  branches). Decide whether that is acceptable.
- [ ] Keep `data/review/` and `docs/d3_review/` private and out of any commit, and keep a separate private backup of them: the repository is public and GitHub holds no backup of these folders. Also keep `data/draft_test/` and `data/test/` out of any commit.
  The dataset splits may be published under their licences (README, "Dataset
  attribution"). The review sheets stay private. `APPROVED_DECISIONS_SHA256`
  stays in `config.py` as a published commitment: it was calculated from the
  private sheets, so a clone cannot recompute it or check the decisions behind
  it. That is intended, not a missing file.
- [ ] Check that no `.env`, key, database or model file is staged.
- [ ] Submit early and save the confirmation.
