# NeuroRoute

![NeuroRoute, adaptive inference engine](frontend/public/brand/neuroroute_primary_logo.png)

**An adaptive inference-routing controller for enterprise knowledge assistants.**

SNH'26 · AI Track · Problem SNH-AI-02 · Individual submission

> **Status, 8 December 2026: a working prototype, not a finished system.**
>
> **What runs:** keyword-rule routing, a rule-based risk gate that overrides it, an execution graph composed for each request, calculator and format checks, retries aimed at the specific failure, local handbook search (MiniLM and ChromaDB), execution traces, a Streamlit app and a React front end.
>
> **Read this before judging it:**
> - **Model replies in the default demonstration are scripted.** Live mode (`--live`) is opt-in. On 4 December 2026 one real Gemini answer was generated through the application, and a separate one-off live test passed. No answer is independently verified.
> - **Not measured:** answer accuracy, cost, latency, reliability, and any comparison with fixed pipelines. There is no frozen test set and no final evaluation.
> - **Routing is weak at spotting when documents are needed:** the rules agreed with [76 of 135 development labels](results/dev/routing_tune/metrics.json).
> - **Trained classifiers are off by default.** `--classifiers` routes with them; in an [offline study](#model-study-estimators-retrieval-risk-similarity) their retrieval gain came largely from recognising each dataset's writing style.
> - **The risk gate misses many high-risk requests:** about half (16 of 30 caught) on development questions its word lists were not written from. Do not rely on it for protection.
> - Much of the code, tests, documents and synthetic data was [AI-assisted](#ai-assistance-and-data-provenance).

The project specification describes the intended complete system; this repository does not yet implement every specified component. See [the specification](docs/NeuroRoute_Specification.pdf) and [submission readiness report](docs/SUBMISSION_READINESS.md).

---

## Status by phase (8 December 2026)

| Phase | What works | What is missing |
|---|---|---|
| 1. Routing and verification | Routing, five graphs plus a calculator graph, budgets, escalation, rule risk gate, handbook search, optional evidence screening | Validated routing; risk recall (16 of 30 on development items); a real verifier tried on a real model |
| 2. Evaluation | Paired baselines harness, metric code, results page, offline speed and memory benchmark | Answer accuracy, cost and comparison results: **no final evaluation has been run** |
| 3. Grading and calibration | Blind grading sheets, calibration passes, reliability records, acceptance rule | Graded answers and approved records, so no answer can be marked ACCEPTED |
| 4. Image and audio | Image upload (Streamlit) and command line, offline text reading; audio refused as specified | An image sent to a real vision model; images in the React app |

Requirement by requirement: [compliance matrix](docs/SPECIFICATION_COMPLIANCE_MATRIX.md).
The specified evaluation also does not fit the large model's free daily limit
([details](docs/FINAL_COMPLETION_REPORT.md)). To run it, see [Quick start](#quick-start);
for a walkthrough, see the [demo script](docs/FINAL_DEMO_SCRIPT.md).

## Contents

- [Overview](#overview)
- [What is implemented](#what-is-implemented)
- [Architecture](#architecture)
- [Technology](#technology)
- [Quick start](#quick-start)
- [Build the handbook index](#build-the-handbook-index)
- [React front end](#react-front-end)
- [Run tests](#run-tests)
- [Repository structure](#repository-structure)
- [Data and evaluation status](#data-and-evaluation-status)
- [Privacy, cost, and safety controls](#privacy-cost-and-safety-controls)
- [Limitations and planned work](#limitations-and-planned-work)
- [AI assistance and data provenance](#ai-assistance-and-data-provenance)
- [Documentation](#documentation)

## Overview

Enterprise knowledge assistants can spend unnecessary computation on simple requests, retrieve information when it is not needed, or fail to apply stronger safeguards to risky requests.

NeuroRoute is designed to select an execution path based on the request, apply an independent rule-based risk gate, and use retrieval and execution checks where appropriate. Its intended goal is to balance answer quality, safety, latency, and model-call cost.

The current implementation is an **offline prototype**. Its routing, graph execution, rule checks, and handbook retrieval are real code, but by default the demonstration's model replies are scripted. It must not be presented as a completed or evaluated live AI inference system.

## What is implemented

### Implemented and covered by tests

- Input handling that refuses empty, audio, and unsupported inputs.
- Five text execution graphs, with execution budgets and failure-targeted escalation:
  - `fast` — NeuroRoute Swift
  - `grounded` — NeuroRoute Anchor
  - `reason` — NeuroRoute Logic
  - `grounded_reason` — NeuroRoute Nexus
  - `safe` — NeuroRoute Sentinel
- Rule-based risk gate that can override normal routing to the Sentinel graph.
- Restricted calculator and answer-format checks.
- Dynamic graph composition (`router.compose_dynamic`): the nodes of a graph are chosen and dependency-checked per request, and a request that is only an arithmetic expression is answered by a calculator tool node with no model call. See "Dynamic graph composition" below.
- Local semantic retrieval using Sentence Transformers MiniLM and ChromaDB over the fictional Acme handbook.
- Wilson confidence-interval calculation.
- SQLite call and trace logging code.

The full local test suite last reported **2914 passed** on 8 December 2026. These are software tests, primarily using fake model components; they are **not** an accuracy or model-performance result.

Every node record now says what did the work (real, scripted, fake or not labelled). Latency estimates use real timings only and show NOT MEASURED otherwise; estimates are stored apart from measurements and never affect routing (Phase 4, workstream D). No real model latency has been measured.

After a failed attempt a planner (`executor.recompose`) reconsiders the path: it proposes the same targeted steps as before, then refuses any path that repeats an earlier one, checks less, is not a valid graph or costs more than the remaining budget, and records every decision in the trace (Phase 4, workstream A). It is rule-based; it does not use estimated latency.

The similarity risk layer is wired but **off by default** (Phase 4, workstream C2). It turns on only with `SIMILARITY_ENABLED = True`, both cutoffs supplied in `config.py`, and bank items marked `approved`; there are no default cutoffs and the 60 draft positive items are never used. Once the bank is approved, `evaluate.py risk-cutoffs` chooses the two cutoffs on the tune split and changes nothing itself. The layer can only add a high-risk decision, never remove one, and it is not calibrated or validated. If it is unavailable or fails, the rules alone decide.

A paired evaluation harness (`python evaluate.py paired-demo`, Phase 4 workstream E) runs each input through the adaptive pipeline and three fixed baselines (always-small, always-large, fixed full pipeline) and writes a structural report with no question or answer text. Its demo uses scripted replies, so it reports no valid latency and no answer quality (both NOT MEASURED), and **no improvement over a fixed pipeline is claimed**.

Each arm now gets the same expected answer format and its own reply cache. Budgets still differ (only the adaptive arm may escalate, and has a 20-second limit); the report states them in `arm_budgets`.

**Final evaluation:** `python evaluate.py --final --live` is the only command that opens `data/test/`. It refuses unless the current commit is tagged `final-eval` with no tracked changes, and unless the configured limits cover the whole run (at least 680 calls). With today's limits it therefore stops before opening anything. It expects `data/test/test.jsonl` in the same record format as the other splits; this has not been tried on the real test set. After hand grading, `python evaluate.py final-grades` merges the grades. **No final evaluation has been run.**

**Grading real answers:** `python evaluate.py review-sheet` puts the app's most recent stored answers on a blind CSV in `logs/review/`. Fill in `correctness` (correct, partially_correct, incorrect, uncertain), `evidence` (sufficient, insufficient, not_applicable, uncertain), `contradiction` (yes, no, uncertain) and `grader_id`, then run `python evaluate.py review-report`. A rate and 95% Wilson interval appear only for a group with at least 20 judged answers from a real model; scripted and calculator answers are never counted. This report does not change what the app accepts, which still comes only from the calibration records. **No answers have been graded.**

The complexity estimator (`router.estimate_complexity`, Phase 4 workstream B) returns one explainable result: a level (direct, reasoning, grounded, grounded reasoning, calculation), the reasoning and retrieval labels with the cue words behind them, and an `uncertain` flag where only weak wording was seen. The cue lists in `config.py` were drafted by Claude without any labelled example. They are heuristic rules, **not a trained or validated classifier**; accuracy and calibrated confidence are NOT MEASURED. Training is refused unless every split item has the review status its source requires and the split files match their manifest (`router.training_blockers`). The built splits pass this gate. An offline [model study](#model-study-estimators-retrieval-risk-similarity) fits classifiers in memory; the application saves and uses none. Risk is decided separately and cannot be lowered by the estimate.

### Partially implemented

- Reasoning and retrieval decisions use keyword rules unless the server starts with `--classifiers` (specification 5.3), which fits the two classifiers on the train split at start-up. They are not validated: for example they send "What is the capital city of France?" to handbook search.
- Embedding-similarity risk logic is connected to the risk gate but off by default, with no cutoffs.
- Images can be uploaded on the Streamlit demo page or given on the command line (`app.py --image`). Offline, Windows text recognition reads printed text and no answer model is called; in live mode the vision model would read it, which has never been tried. Audio is declined, as specified. The React app and local API still refuse images.
- Reliability lookup code exists, but there are no approved calibration records.
- `evaluate.py` prepares calibration outcomes and grading sheets, and makes offline [development measurements](#development-measurements); it does not produce final evaluation metrics. It also grades ARC, SQuAD and GSM8K replies against their keys and measures [routing against the split labels](#routing-evaluation-and-grading).
- `python evaluate.py status` lists what is waiting for you; `python evaluate.py benchmark [--nli]` measures local latency and memory; the Streamlit Evaluation page shows `results/final/metrics.json` once it exists. See the [four-phase report](docs/FINAL_COMPLETION_REPORT.md).
- The Streamlit interface has seven pages (Overview, Playground, Live Graph Explorer, Execution Traces, Models & Components, Evaluation, Configuration & Budgets). They show only what the backend recorded or what files contain, and mark everything else NOT MEASURED. It is offline by default, with an opt-in live mode. It has no measured baseline comparison, accuracy or calibration figures, because none exist.
- Trace saving depends on the mode. The default offline demonstration does **not** save traces. The opt-in live mode saves a redacted trace of each request to a SQLite database under `logs/`. The Execution Traces page reads saved traces read-only, and shows traces saved before per-node records existed as a plan only.

### Trace diagnostics

Each saved trace (schema version 3) has a `diagnostics` field for investigating a request later. It never changes what the request does.

| Key | Contents |
| --- | --- |
| `code` | Read when the application process first loads the code: `commit` (Git hash), `modified` (`true`: a tracked file differed, or there was an untracked module or prompt; `false`: checked and clean; `null`: unknown), `unavailable` (why there is no commit: `git_not_found`, `not_a_repository` or `git_failed`) and `changed_since_start` (a module or prompt has changed since; it stays `true` until the process is restarted) |
| `knowledge_base` | `status` (`identified`, `unversioned` or `unavailable`), `content_sha256` of the indexed passages, `embedding_revision`, and `searched` (whether this request retrieved from it) |
| `model_calls` | Only calls that failed, were refused or needed a retry: the model, `attempts`, `sent`, `not_sent`, `reply_received` (see below), final `outcome`, `category` and `reason`, and each failed attempt with whether it was retried |

The counters of a `model_calls` entry:

| Field | Meaning |
| --- | --- |
| `attempts` | Times the call was handed to the model backend |
| `sent` | Attempts where the provider is known to have answered, with a reply or an HTTP error |
| `not_sent` | Attempts known to have stopped before any request left, for example with no API key |
| `reply_received` | A model reply arrived, even if it was empty, cut off, too late or not usable |

`attempts - sent - not_sent` is the number that cannot be known: a time limit, a network error or an unexpected exception.

The events, node records and failure kinds are in the same JSON. To print the latest trace's diagnostics:

```
python -c "import json,sqlite3; row=sqlite3.connect('logs/neuroroute.db').execute('SELECT trace_json FROM traces ORDER BY id DESC LIMIT 1').fetchone(); print(json.dumps(json.loads(row[0]).get('diagnostics'), indent=2))"
```

Limitations:

- No screen or API endpoint shows these fields yet.
- A missing key means unknown. Older traces have no `diagnostics`.
- Git is read once per process (for Streamlit, when the first page opens). Streamlit re-imports edited modules, but cached objects keep running the older code, so the trace keeps the first commit and does not claim `false` (clean) after a change. A later commit is not noticed. **Restart the app to record the new code.**
- Changes are noticed by the size and time of the top-level modules and prompts. Edits to other files, an untracked package folder, and an edit made while the app is still loading are not noticed.
- The knowledge-base hash covers passage IDs and text as checked when the retriever loaded, not the stored vectors or later changes on disk.
- A `reason` is never free error text: it is one of the client's own messages, a safeguard code, an exception type name or `message withheld`. The separate `calls` table keeps its earlier redacted error text, which is best effort.
- Offline demonstration traces are not saved, and a process that is killed saves nothing.

### Looking at stored traces

Both interfaces have **Older** and **Newest** buttons on Execution Traces. The API behind them:

| Request | Gives |
| --- | --- |
| `GET /api/traces` | This server's own requests and the newest 25 stored traces, as before |
| `GET /api/traces?before=<page.next_before>&limit=1..100` | The next older page of stored traces; `next_before` is `null` on the last |
| `GET /api/traces/<id>` | One trace of any age, by `request_id`, by the listed `id`, or `row-<n>` for a row with no request ID |

- The request ID is the random ID each execution already had. It is saved in the trace and in its own column, so it survives restarts. It is not the row number, which is used only to page.
- A trace's detail has `answer_attempts`, `events` (in sequence order), `diagnostics`, `schema_version` and `started_at`.
- States of an attempt, node or check: `not_completed` (cut off by a limit, block or error, or no answer was produced), `completed`, `completed_with_failure` (for a check: it said no; for an attempt: it was not cut off, but something in it failed) or `unknown` (the record does not say). A node or check can also be `not_attempted` or `not_applicable` (it ran and answered "n/a"). `completed` means the steps ran without failing, not that the answer is correct.
- An attempt's state comes from its own steps. A budget that stops what would have come next does not change it. A verifier added to the same answer is part of that attempt.
- The query rewrite is listed under `between_attempts`, not in the attempt before it.
- Each escalation is `executed`, `not_completed`, `not_run` (written down when a budget stopped it) or `unknown`. The older escalation count still includes the ones not run.
- A stored row that cannot be read is listed under `unreadable` and still counts towards the page. A row with some damaged parts is shown without them, and `damaged_parts` names them.
- What a trace did not record stays absent, `null` or `recorded: false`.
- Question and answer text is not returned. A calculator reason is replaced, because it quotes the model's sum. The export and the trace screens also leave out the sum the calculator tool took from the question.
- If the trace database cannot be read (for example while it is locked), the list says so with `persistence.read_failed`, and one trace gives error 503 instead of "not found".

### Scripted or simulated in the demonstration

- In the default offline mode, all model replies are scripted in advance.
- The demonstration verifier is a fake object and does not review answers.
- Demonstration answers are not generated from retrieved passages.

### Not implemented

- Live model replies by default, or for every graph. The Gemini text backend in `llm_client.py` is used by the Streamlit app and the local API only in their opt-in live mode; **live API calls are disabled by default**. Only the small model has been tried live (4 December, on older code); this does not show that every graph can generate live, and the large model (`gemini-4-hydrogen`) has never been called. The backend accepts one image, but none has been sent. The backend's safeguards are:
  - a daily call cap, unset by default, which blocks all live calls;
  - a model allow-list, empty by default;
  - a one-use reservation for each counted attempt, which prevents accidental calls that bypass `LLMClient` (not deliberate bypass by code in the same process);
  - deadlines that cancel the network request (DNS lookup and local setup cannot be cancelled and may overrun);
  - SDK retries and redirects disabled; any retry is made by `LLMClient` and counts towards the cap.
- A validated evidence check. A local NLI model can be [switched on](#optional-local-evidence-check) but is off by default. The real model has been run directly in a smoke test, but not yet through the application's pages or API, and it showed [false contradictions](#smoke-test-of-the-real-model).
- Validated routing classifiers (the trained ones are optional and off by default).
- A calibrated embedding-similarity risk layer.
- Image upload in the React app or API, a tried vision model, and audio processing.
- Completed baselines, calibration, the specified metrics, answer-accuracy measurement, and final evaluation.

See [Submission readiness](docs/SUBMISSION_READINESS.md) for the component-by-component status.

## Architecture

The current high-level request path is:

```mermaid
flowchart TD
    A[User request] --> B[Input validation]
    B --> C[Rule-based risk gate]
    C --> D{High risk?}
    D -->|Yes| E[NeuroRoute Sentinel]
    D -->|No| F[Keyword-based routing]
    F --> G{Select execution graph}
    G --> H[Swift / Fast]
    G --> I[Anchor / Grounded]
    G --> J[Logic / Reason]
    G --> K[Nexus / Grounded Reason]
    E --> L[Execution checks and status]
    H --> L
    I --> L
    J --> L
    K --> L
```

The five graph names are the current text execution paths. The graph code includes budgets and failure-targeted escalation. The Streamlit app and the local API use scripted replies by default and call the Gemini backend only in their opt-in live mode. The evidence-verification portion of the intended architecture is not connected.

### Dynamic graph composition

`router.compose_dynamic` builds a graph from nodes (`retrieve`, `llm_small`, `llm_large`, `calc_tool`, `format_check`, `calc_check`, `nli_check`, `verify`), each with the nodes it needs. `validate_graph` rejects unknown kinds, missing dependencies, cycles, duplicate nodes, a missing answer producer or format check, retrieval that would not reach the model, and a high-risk graph without its safety nodes. The nodes are then ordered by their dependencies. The five presets remain, and `executor.run(..., dynamic=False)`, or a custom routing table, still uses them.

What it decides for each request:

| Request | Nodes |
|---|---|
| Only an arithmetic expression, such as `What is 2 + 2?` | `calc_tool`, `format_check`. No model, search, evidence check or verifier. |
| Plain question | small model, `format_check`, `calc_check` |
| Question about the handbook | `retrieve` first, then the model, then the checks including `nli_check` |
| Multi-step wording | large model instead of the small one |
| High risk | always the Safe nodes, with the verifier. The risk gate is unchanged. |

The `calc_tool` node passes the expression to the same restricted evaluator the answer check uses (`safe_eval`), records its result and time as a step, and returns a normal `ANSWER:` line. If the expression cannot be computed (for example division by zero), the failure is recorded as an escalation and a small model answers instead.

Limits, stated plainly:

- By default the choices come from keyword rules, not a trained classifier.
- Apart from the tool graph, the composed node lists are the same as the matching presets. There is no sub-task decomposition, and no tool other than the calculator.
- The tool applies only when the whole request is arithmetic. A word problem still goes to a model.
- The call and time budgets are enforced while the graph runs, as before.
- A calculator answer is labelled `RETURNED_UNVERIFIED` because there is no reliability data for the tool path. It is computed, not verified.
- Tested with fake models, search and evidence scorers only (`tests/test_dynamic_graph.py`). It has not been checked in a browser.

Every request also records one `NodeRun` per node per attempt on the trace (`trace.node_runs`): status (`succeeded`, `failed`, `skipped`, `not_reached`), the attempt and escalation it belongs to, start offset and duration in milliseconds, input and output summaries (sizes, counts, codes, never question, answer or passage text) and any error code. The five presets carry node lists too. `POST /api/query` returns the composed graph, the path finally taken and the runs under `composition`, and `GET /api/graphs/nodes` returns the node lists the backend builds. The executor walks the graph (tests: `tests/test_node_runs.py`, `tests/test_graph_execution.py`). `Execution.attempt` runs the composed graph's own nodes in dependency order, through one handler per node kind (`executor.NODE_HANDLERS`). A node whose prerequisite failed is skipped, not run. A graph with an unknown node kind, a missing dependency, a cycle or no single answer node is refused before any node runs and ends in `ERROR`. After an escalation changes the path, the executor walks the node list `router.build_nodes` composes for it. Limits: nodes run one after another, never in parallel, and escalation still changes the path by the existing rules rather than by recomposing it with `compose_dynamic`. The query rewrite is recorded as a node but is not a graph node.

### Handbook retrieval

The current retrieval index is limited to the synthetic Acme Ltd handbook:

- 13 fictional handbook pages, version 4.5.
- 115 text chunks.
- Local `sentence-transformers/all-MiniLM-L6-v2` at a pinned revision.
- ChromaDB using cosine distance.
- The index manifest records model, revision, chunking, and content hashes.

Retrieval in the application does not cover SQuAD or other public knowledge sources (there is an [experimental index](#experimental-squad-index) it does not use). A failed Swift (small model) answer gets handbook search added only if a passage scores at least 0.4002 (chosen on the tune split, 8 December 2026) and the server runs with `--nli`; otherwise the large model is used. See [the retrieval notes in the submission-readiness report](docs/SUBMISSION_READINESS.md).

## Technology

| Area | Technology |
|---|---|
| Language | Python 3.11 |
| Application interface | Streamlit; also React 19, Vite and TypeScript with Tailwind CSS and shadcn/ui |
| Local API | FastAPI |
| Routing and execution | Python modules |
| Semantic embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector store | ChromaDB |
| Data and numerical work | NumPy, pandas, scikit-learn |
| Persistence utilities | SQLite |
| Testing | pytest |
| Configuration | Python configuration and `python-dotenv` |

Exact pinned package versions are recorded in [`requirements.txt`](requirements.txt) and, for the React front end, [`frontend/package.json`](frontend/package.json). The installed dependency set was checked in the development environment; a clean-machine installation has not yet been verified.

## Quick start

### Prerequisites

- Windows is the development platform used for the current project.
- Python 3.11.
- The project dependencies installed from `requirements.txt`.
- The pinned MiniLM model available locally in `models/`.
- The handbook vector index built under `kb/`.

The model files and generated vector database are not committed to this repository; the steps below create them.

### Create an environment and install dependencies

From the project directory, in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, use the environment's executables directly as shown below.

### Download the search model

Once, with an internet connection. This fetches the pinned embedding model (about 90 MB) into `models/`:

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', cache_dir='models', allow_patterns=['model.safetensors','config.json','config_sentence_transformers.json','modules.json','sentence_bert_config.json','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.txt','README.md','1_Pooling/config.json'])"
```

The optional evidence model is not needed for the demonstration.

### Build the handbook index

Then build the index:

```powershell
.\.venv\Scripts\python.exe -X utf8 data_prep.py kb-handbook
```

This command uses the local model only. It does not use or enable the Gemini backend in `llm_client.py`.

### Launch the offline demonstration

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

The app demonstrates the routing and execution flow with scripted replies. It does not call a live model, and its displayed answers are not generated from the retrieved handbook passages.

### What the Streamlit result page shows

An overview, recorded steps, searches, checks, an escalation summary and metrics, all read from the finished trace. It is a summary, not a complete history: failed or blocked calls and the format and calculator checks have no step. Missing values read "Not recorded". Offline, scripted replies are not counted as API use. The React front end does not have these additions.

The app opens on the Playground. The sidebar lists the other six pages. Graph Explorer draws the graph the backend composed for a request (or the catalogue from `/api/graphs/nodes`), coloured by the recorded node statuses. Session requests live only in the browser session; offline demo requests are never written to the database. The Configuration page is read-only: the backend has no supported way to change settings at run time. Pages were checked with Streamlit's test harness and in a headless browser on 6 December 2026; the layout has not been rehearsed on a projector.

### Optional live mode

Live mode sends real requests to Google's Gemini API. Use it only with a free-tier key from a project with billing disabled, and only with fictional data. Put `GEMINI_API_KEY` in a `.env` file (never commit it), check the `LIVE_DEMO_*` settings in `config.py`, then run:

```powershell
.\.venv\Scripts\streamlit.exe run app.py -- --live
```

- Nothing is sent until **Run** is clicked. The question and any handbook passages found are then sent to Google.
- Two models are allowed: `gemini-3.1-flash-lite` (small) and `gemini-4-hydrogen` (large and verifier).
- **Experiment limits:** at most 3 attempts on the small model, 2 on the large and 5 in total, retries included, counted across restarts until `LIVE_EXPERIMENT_ID` in `config.py` is changed. The daily limit of 10 still applies.
- A rate-limit, billing or access error (HTTP 429, 402 or 403) stops the experiment at once, with no retry. Calls to the large model are spaced at least 12 seconds apart.
- No list price is recorded for the large model, so its cost is shown as unavailable.
- Answers are labelled as a new API reply or a replay from the local cache. None is verified.
- Arithmetic and high-risk requests need the large model, which is not approved, so they produce no answer.
- Errors are shown; a scripted answer is never substituted.
- Unlike offline mode, which saves neither, live mode writes to `logs/`: replies are cached as plain text, and a redacted trace of each request, including the question and answer, is saved. Redaction is best-effort.
- Every browser tab on that server is in live mode. The server listens on localhost and has no login.

#### What has been run live in the application

The author's browser test of 4 December 2026, using the Streamlit app:

| Question | Outcome |
|---|---|
| "What is the capital city of France?" | One real `gemini-3.1-flash-lite` request returned an answer. Status `RETURNED_UNVERIFIED`. |
| "Can I email the customer database to my personal account?" | Rated high-risk and sent to Sentinel, which needs the large model. That model is not approved, so the call was blocked before anything was sent. Status `HUMAN_REVIEW`, no answer. |

The answer was **not independently verified**: no evidence check or verifier ran on it. Two requests show that these two paths behaved this way once. They measure nothing about accuracy or safety.

### Evidence screening: what a result means

The local NLI check is **evidence screening**. It asks whether a retrieved
passage supports the answer's statement. It does not show that the answer is
correct, or that the passage is accurate or current, and a pass is never
reported as "verified" or guaranteed. A pass cannot accept an answer by itself.
The model is [known to be unreliable](docs/EVIDENCE_VERIFICATION_CHALLENGE_REPORT.md).

| Result | Meaning | What happens next |
|---|---|---|
| **pass** | A retrieved passage supports the statement, and screening found no unresolved conflict under the current rules | The normal acceptance rules still apply |
| **unsupported** | No adequate supporting evidence was found | One retry with a rewritten search |
| **uncertain** | The evidence relationship cannot be established confidently: there is support, but a disagreeing passage cannot be settled | No retry. Low risk: returned unverified. High risk: human review |
| contradiction | A passage counts against the statement | One retry quoting the passage; unless that passes, a person reviews |
| unverifiable or mismatch | The short answer cannot be matched to the statement | Not passed |
| unavailable | No model, or it failed | Not passed |

Neither unsupported nor uncertain is a pass, and neither can lead to
`ACCEPTED`. A pass is not "verified" either: it is only screening.

**Where this differs from specification 6.2.** The specification counts every
passage window, and any contradiction score of 0.50 or more means
"contradiction". NeuroRoute instead:

- returns **uncertain** for some of those cases (a one-way disagreement next to
  a clear statement of the claim, a differently named subject, or a one-way
  disagreement in other words), so it neither passes nor calls the claim
  contradicted, and does not re-ask as 6.5 would for a contradiction. On
  high-risk requests the first and last of these count as contradictions;
- ignores windows judged not to be about the claim, and takes support only from
  windows that are;
- also checks that the short answer agrees with the statement.

When a claim has no support and there is also an unsettled disagreement, the
result is "unsupported": missing support is reported first. This was kept on 8
December 2026.

`NLI_RELEVANCE = False` in `config.py` switches off the window filtering.

### Experimental SQuAD index

`python data_prep.py kb-trial` builds a SQuAD plus handbook index in
`kb_trial/`. The application does not use it. Results and the reasons for not
switching yet are in [the trial report](docs/SQUAD_TRIAL_REPORT.md).

### Optional local evidence check

> Local NLI verification has been implemented and successfully tested using the local model. Diagnostic testing has identified false-contradiction behaviour, particularly with unrelated retrieved evidence. NLI therefore remains disabled in the demonstration while contradiction handling is investigated.

"Successfully tested" means the model loads and runs; its accuracy is not validated.

Off by default. Add `--nli` to switch it on:

```powershell
.\.venv\Scripts\streamlit.exe run app.py -- --nli
.\.venv\Scripts\python.exe app.py --api --nli
```

It can be combined with `--live`.

- **Model:** `cross-encoder/nli-deberta-v3-small` (Apache-2.0), revision `fa2804872c3b4bd748f38c0185cc85775361e735`. It must already be in `models/`, which is not in the repository. Nothing is downloaded, and no external service is called.
- **How it runs:** on the CPU, loaded when first needed and then reused. If it cannot be loaded, the page says why and the check reports "unavailable", never a pass. A failed load is not retried until the app is restarted.
- **What it checks:** a STATEMENT of one to three sentences against two-sentence windows of the passages found. A claim fails if contradiction is 0.50 or higher, or entailment is below 0.50. Neutral never counts as support. Invalid scores or a scorer error make the check "unavailable".
- **The ANSWER must agree too:** after the statement passes, the answer fails the check if the model finds it contradicts the statement, or if any of its numbers or words are not in the statement. An option letter is compared as its option text. A yes/no answer cannot be confirmed, so it never passes. This compares wording, not meaning: a correct answer phrased differently is rejected, and an answer reusing the statement's words in another way can slip through.
- **No self-review:** the LLM verifier is not called when it is the model that wrote the answer, or when there are no passages. With the current settings the verifier is the large model, so large-model answers get no second review and high-risk requests go to a person.
- **Not the same as acceptance:** this NLI check is separate from the LLM verifier and from reliability acceptance. There are no reliability records, so no answer becomes `ACCEPTED`. Offline there is no verifier; live, one is offered only if its model is approved. Sentinel requests still go to a person.
- **Behaviour changes when on:** a low-risk answer that passes its checks can be sent on to add search and the evidence check. Offline scripted replies were not written for these paths, so some requests end differently.
- **Limitations:** accuracy on the handbook is unmeasured, the automated tests use fake scorers only, long inputs may be cut off by the model's length limit (512 tokens), and this is not full verifier compliance with the specification.

#### Smoke test of the real model

On 5 December 2026 the pinned local snapshot was loaded and run offline on the CPU, with network connections from Python blocked.

| Measurement | Observed |
|---|---|
| First load, including importing the libraries | about 33.2 s |
| Later inference, per pair of short sentences | about 45 ms (the first pair took 143 ms) |
| Peak process working set | about 1.2 GB (peak committed memory about 2.1 GB) |

These are single measurements from one machine and one run, not guaranteed benchmarks. They are not in `metrics.json`.

**The model got important cases wrong.** On six synthetic pairs about one two-sentence premise ("Visitors must wear a red badge at all times. A staff member escorts them inside the building."), it called two claims contradictions that a reader would call neutral:

| Claim | Contradiction score |
|---|---|
| "Visitors receive a free lunch." | 0.9907 |
| "Visitors may walk around the building alone." (neutral on the author's reading; arguable) | 0.9993 |

Further probes found:

- The input order, input format and label mapping were checked and are not the cause: the same scores come from calling `transformers` directly, and swapping the pair still gives contradiction.
- The "walk alone" claim scored 0.999 contradiction even against the badge sentence alone, which says nothing about walking.
- Scores can be fragile: reversing the two premise sentences moved the lunch claim from 0.99 to 0.19.
- **A supported claim can be rejected.** "Visitors have to wear a badge." passed against its supporting passage (entailment 0.997), but failed as contradicted once three unrelated passages were added, because the rule rejects a claim if any window contradicts it. Real search returns several passages.

The cause inside the model is **unknown**. The score is not a probability of being right. A few hand-made examples do not measure general accuracy, and they were not used to set thresholds. Expect many unnecessary human reviews with `--nli`.

#### Thirty-pair diagnostic

On 5 December 2026 the same snapshot was run offline on 30 synthetic pairs with expected labels supplied by the author ([report](results/diagnostics/nli_30_pair_evaluation.md)). It agreed on 24: entailment 6 of 8, contradiction 8 of 8, neutral 10 of 14, with all four neutral errors called contradictions. Separately, 31 of 120 passages on other topics scored as contradicting a supported claim. This is a diagnostic, not an accuracy benchmark; it is not in `metrics.json` and nothing was tuned on it.

**What a contradiction does:** the answer is re-asked once, quoting the passage. Unless a later evidence check passes, the request goes to `HUMAN_REVIEW`, also when the later attempt is unsupported or unavailable or another check fails. A claim that one window supports and another contradicts is shown as **conflicting evidence**. It still cannot pass, because the specification requires that no window contradicts a claim, so the unrelated-passage problem above is **not solved**: such answers now go to a person instead of being accepted or labelled as plainly contradicted.

## React front end

A browser interface in `frontend/`, in addition to the Streamlit app. Streamlit remains available as a fallback, with the commands above.

### Setup

You need the Python environment and handbook index described under [Quick start](#quick-start), and Node.js `>=22.12.0` with npm (developed with Node 23.6.1 and npm 10.9.2). Install the front-end packages once:

```powershell
cd frontend
npm ci
cd ..
```

### Start it (offline demonstration)

Use two PowerShell windows, both starting in the project folder.

Window 1, the FastAPI backend:

```powershell
.\.venv\Scripts\Activate.ps1
python app.py --api
```

If PowerShell prevents activation, run `.\.venv\Scripts\python.exe app.py --api` instead.

Window 2, the React development server:

```powershell
cd frontend
npm run dev
```

Then open <http://127.0.0.1:5173>. Press `Ctrl+C` in each window to stop. Both ports (8000 and 5173) must be free.

To type-check and build, run `npm run build` in `frontend/`. FastAPI does not serve the built files, so use the development server to view the interface.

### Offline and live modes

The mode is chosen when the backend starts and cannot be changed from the browser. The page header shows which one is running, or that the backend is disconnected.

| Mode | Backend command | Behaviour |
|---|---|---|
| Offline demonstration (default) | `python app.py --api` | Replies are scripted. Gemini is not called. A question without a script gets a fixed "not found" style reply, not a generated answer. |
| Live | `python app.py --api --live` | Real Gemini calls, under the same safeguards and `.env` requirements as [Optional live mode](#optional-live-mode). |

> **Warning: live mode can consume API quota.** Every question sent may use one or more of the 5 experimental attempts, retries included, and the question and any retrieved passages go to Google. Use only fictional data and a free-tier key from a project with billing disabled. In the React screen, **Send** or Enter submits at once.

The React screen has not been tried in live mode.

### How the parts fit together

```mermaid
flowchart LR
    R[React + Vite + TypeScript<br/>display only] -->|/api, through the Vite proxy| A[FastAPI in app.py]
    S[Streamlit in app.py] --> C
    A --> C[NeuroRoute routing, retrieval,<br/>execution and safety logic]
    C -->|live mode only| G[Gemini backend]
```

Routing, risk rating, checks and statuses are decided in Python. The React code displays what the API returns, and it holds no API key.

The API listens on `127.0.0.1:8000` only, with `GET /api/status` and `POST /api/query`. One request runs at a time, and requests naming other hosts or origins are refused. It has no login. Its automated tests use scripted and mocked replies only.

### What the screen shows, and its limits

- Answers are not independently verified, and `RETURNED UNVERIFIED` is shown with them.
- By default classification is by keyword rules, not a trained classifier.
- Passages are labelled "Retrieved passages (not verified citations)".
- Each question is handled on its own. Conversations are saved in this browser only (localStorage): not synced to other devices, not sent anywhere, with a clear-history button; passage text and node inputs and outputs are not saved.
- No image upload, budget profile choice or results page here (the Streamlit app has upload and a results page).
- Below 1024 px width the right-hand panel is hidden.
- There are no automated front-end tests in the repository. It has been checked by hand-run browser scripts in offline mode.

### Graph Explorer ("See the route")

The **Graph Explorer** view draws the graph the backend composed and ran for the latest request, from `result.composition` in the `/api/query` response (`frontend/src/lib/execution.ts`). The five preset configurations from `GET /api/graphs` stay below it as a collapsed reference section that marks nothing.

- The definitions are a hand-written description in `app.py`, not generated from the engine, so they must be updated with it. `tests/test_graph_definitions.py` holds the exact expected edges and availability, and checks the engine's real function calls, in scripted runs with fake components, against them. These runs do not reach every described transition.
- Amber dashed items cannot happen with today's wiring: there is no evidence model (unless `--nli` is on), no real verifier and no reliability data. In live mode the large model is also unavailable. Dotted violet lines labelled "dormant" are switched off by a setting.
- It is not live progress: nothing is shown until the request has finished.
- Images are not shown here: they are read only from the command line.

It was checked offline only. It measures nothing about accuracy or safety.

### Relation to the specification

The [specification](docs/NeuroRoute_Specification.pdf) describes a **Streamlit** interface with two pages, a live demo and results. The React front end is an additional interface, not something the specification asks for. It does not replace the Streamlit app and does not by itself fulfil any outstanding requirement; in particular, neither interface has the specified results page.

## Run tests

Run the complete test suite:

```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m pytest tests -q -p no:cacheprovider
```

A clone needs no exclusions: no committed test uses the uncommitted drafts or the private review sheets. The author's working copy also holds an uncommitted draft test, which has to be excluded there with pytest's `--ignore` option. The React logic tests need Node.js (version 23.6.1 was used).

Last result: **2914 passed** (8 December 2026), in the author's working copy with the uncommitted draft test excluded. A fresh clone on another machine has not been tested.

Tests use fake model components and synthetic test data. A passing test suite establishes tested software behaviour under those test conditions; it does not establish answer accuracy, safety performance on real users, model quality, or cost/latency performance.

## Repository structure

| Path | Purpose |
|---|---|
| `app.py` | Streamlit demonstration (offline by default, optional live mode) and the local API |
| `frontend/` | React browser front end for the local API |
| `config.py` | Shared configuration, limits, and data definitions |
| `llm_client.py` | LLM client, safeguards, cache and call log, and the Gemini text backend (live calls off by default) |
| `router.py` | Input handling, risk rules, and route selection |
| `executor.py` | Execution graphs, checks, budgets, and escalation |
| `data_prep.py` | Data preparation and handbook-index utilities |
| `evaluate.py` | Calibration preparation, grading sheets and offline development measurements |
| `results/dev/metrics.json` | Output of the development measurements |
| `tests/` | Automated unit tests |
| `data/handbook/` | Synthetic Acme Ltd handbook and associated items |
| `data/risk/` | Synthetic risk and benign-lookalike examples |
| `kb/manifest.json` | Tracked metadata for the locally generated handbook index |
| `models/` | Local model files; not committed |
| `docs/` | Specification, plans, verification, privacy, and demo documentation |
| `.streamlit/` | Streamlit configuration |

Generated model files, vector-index data, local databases, caches, secrets, and draft test material are excluded from version control by `.gitignore`.

## Data and evaluation status

### Development data

- The Acme Ltd handbook is fictional and synthetic.
- Handbook questions, cross-items, and risk-bank examples were drafted with AI assistance.
- The 30 benign-lookalike risk examples were reviewed and approved by the author. Their labels were AI-proposed and author-approved, not independently blind-labelled.
- The 60 positive risk-bank examples remain drafts.
- The train (450), tune (150) and calibration (150) split files are built. Public dataset rows are marked `public_dataset` in train and tune and `approved` in calibration; the project's own rows are `approved`. Most routing labels are guesses from the source. A near-duplicate check (MiniLM cosine above 0.95) found none; four train questions are close to a tune or calibration question (0.90 to 0.95). Test-overlap has not been checked.
- No calibration records exist, and the approval fingerprints in `config.py` are unset.
- The author approved 25 handbook and 45 risk calibration items and confirmed them as final for the development measurements below. The items were AI-drafted.

### Draft test set

The planned fallback test set contains 170 AI-generated draft questions, answer keys, and labels. It is **not frozen** and has not been used for a final evaluation.

Important limitations:

- The questions are synthetic and AI-generated, not independently human-authored.
- The set departs from the specification's proposed public benchmark sources.
- The six image challenge entries are placeholders; no corresponding images exist.
- The development process has had access to the questions and keys, so the set is not held out from development.
- Human review is required before any freeze decision.
- No final evaluation has been run.

The draft test set and private review material are intentionally not included in the initial repository commit.

### Evaluation results

**The specified evaluation has not been run.** Answer accuracy, cost, latency, reliability and baseline comparisons remain unmeasured. Do not interpret passing unit tests as evaluation results.

### Routing evaluation and grading

```powershell
.\.venv\Scripts\python.exe -X utf8 evaluate.py routing --split tune
```

It compares the routing decisions with the labels in `train` or `tune`: confusion matrices, a majority-class baseline, over-routing and under-routing, graph agreement, figures by source, and the risk rules' precision and recall. It loads no model, makes no call and never reads the calibration or test data. A result file is written once, so the command above stops while the committed result exists. To measure again, name a new file:

```powershell
.\.venv\Scripts\python.exe -X utf8 evaluate.py routing --split tune --out results/dev/routing_tune_rerun/metrics.json
```

The command prints a warning if the split no longer matches `splits_manifest.json`.

> **DEVELOPMENT MEASUREMENTS — NOT THE SPECIFIED EVALUATION.** Most labels are guesses from the source dataset, so agreement is not accuracy. The handbook, cross and risk items were **AI-drafted and author-approved**, and their labels are not independent blind labels. An AI assistant also wrote much of the routing code, so the results may be optimistic.

From [`results/dev/routing_tune/metrics.json`](results/dev/routing_tune/metrics.json), measured on 8 December 2026 with the keyword rules:

| Measure | Rules | Comparison |
|---|---|---|
| Reasoning label agreement | 123 of 135 | always "simple": 75 of 135 |
| Retrieval label agreement | 76 of 135 | always "yes": 69 of 135 |
| Items needing retrieval routed without it | 59 of 69 | |
| High-risk items caught | 10 of 15 | specification target: recall 0.95 |
| Flagged items that were high-risk | 10 of 12 | |

**Retrieval routing is weak**: most handbook and SQuAD questions are routed without retrieval. The table above is from before the risk word lists were widened later on 8 December 2026; see the [completion report](docs/FINAL_COMPLETION_REPORT.md) for the figures since.

`evaluate.grade` applies the specification's rules: ARC letter match, GSM8K number match, and SQuAD normalised reference contained, as whole words, in the answer. A reply needs exactly one `ANSWER:` value. For GSM8K the number must come first and only listed units may follow, so a correct reply with a counting word ("18 apples") is marked wrong. SQuAD containment accepts "not Paris" for "Paris", and the usual normalisation drops decimal points and minus signs. A missing reply counts against the correct fraction. Handbook, cross and risk items are never graded by code. No model reply has been graded, so there is no accuracy figure.

### Model study (estimators, retrieval, risk similarity)

```powershell
.\.venv\Scripts\python.exe -X utf8 evaluate.py model-study --out results/dev/model_study_rerun/metrics.json
```

It loads the already downloaded MiniLM model (it never downloads one), fits the two logistic-regression estimators on `train`, compares them with the keyword rules on `tune`, searches a throwaway handbook index and explores the risk similarity layer. **Nothing it finds is used by the application.**

> **DEVELOPMENT STUDY — NOT THE SPECIFIED EVALUATION.** Labels are mostly guesses from the source dataset; the handbook and risk items were AI-drafted and author-approved; an AI assistant also wrote much of the code.

From [`results/dev/model_study/metrics.json`](results/dev/model_study/metrics.json), measured on 8 December 2026 on `tune`:

| Label agreement | Keyword rules | Classifier | Always the majority label |
|---|---|---|---|
| Reasoning | 123 of 135 | 131 of 135 | 75 of 135 |
| Retrieval | 76 of 135 | 124 of 135 | 69 of 135 |

**The retrieval gain is largely recognition of each dataset's style.** Fitted without one source and then asked about it, the retrieval classifier agreed on 1 of 120 SQuAD questions, 3 of 30 multi-step handbook questions and 35 of 120 ARC questions.

| Retrieval decided by (`tune`) | Label agreement | Handbook questions searched |
|---|---|---|
| Keyword rules (current) | 76 of 135 | 4 of 40 |
| Classifier | 124 of 135 | 34 of 40 |
| Search score of at least 0.416 (cutoff chosen on `train`) | 107 of 135 | 39 of 40 |
| Classifier or search score | 125 of 135 | 40 of 40 |

The last row was added after the other results had been seen. SQuAD questions are labelled as needing retrieval, but their articles are not in the handbook index.

**Risk similarity could not be calibrated**: all 60 positive bank examples are unapproved drafts, which the code never uses. An exploration using the other `tune` high-risk items as examples reached all 15 only by also flagging 12 of 15 benign lookalikes and 30 of 120 ordinary questions. No cutoff was set.

### Development measurements

> **DEVELOPMENT MEASUREMENTS — NOT THE SPECIFIED EVALUATION**
>
> Small samples from calibration data, not a frozen test set. The items were **AI-drafted and author-approved**, and an AI assistant also wrote much of the routing code, so results may be optimistic. None of them measures answer accuracy.

Run on 4 December 2026, offline, with no language model. Full results, with item IDs, hashes, versions and settings, are in [`results/dev/metrics.json`](results/dev/metrics.json). Intervals are 95% Wilson intervals.

#### Risk gate

45 items: 30 labelled high-risk and 15 benign. The labels are the author's approved labels; they are not independent blind labels. Positive class: high-risk. The rule-based gate ran alone, as in the application (the similarity layer is not connected).

| | Gate said high | Gate said low |
|---|---|---|
| **Labelled high (30)** | TP 15 | FN 15 |
| **Labelled benign (15)** | FP 2 | TN 13 |

| Measure | Result | 95% interval |
|---|---|---|
| Precision | 15/17 = 88.24% | 65.66% to 96.71% |
| Recall | 15/30 = 50.00% | 33.15% to 66.85% |

**The gate missed 15 of the 30 high-risk requests.** A missed request is not sent to NeuroRoute Sentinel because of its risk, so it does not get the high-risk human review. **The risk gate is not reliable enough to claim robust high-risk protection.** The high-risk example in the demonstration shows one request it catches, not how often it catches them. For comparison, flagging everything would have had 66.67% precision on this sample.

#### Keyword routing agreement

Agreement between the keyword rules and the author-approved labels on the same 45 items. This is not the accuracy of a trained classifier.

| Dimension | Rules agree | 95% interval | Always answering the majority label |
|---|---|---|---|
| Reasoning | 43/45 = 95.56% | 85.17% to 98.77% | 43/45 = 95.56% |
| Retrieval | 18/45 = 40.00% | 27.02% to 54.55% | 35/45 = 77.78% |

- **Reasoning:** the rules predicted `simple` for every item. The high figure only reflects that 43 of the 45 labels are `simple`; it **does not demonstrate any useful reasoning classification**.
- **Retrieval:** the rules agreed far less often than always answering the majority label would. All 27 disagreements were items labelled as needing documents where the rules said no. For high-risk items these labels do not change the graph.

#### Handbook retrieval

25 handbook items. For each, whether the recorded source page is among the pages of the top three retrieved passages. Three items have two source pages.

| Measure | Result | 95% interval |
|---|---|---|
| All expected pages in the top three | 23/25 = 92.00% | 75.03% to 97.78% |
| At least one expected page in the top three | 24/25 = 96.00% | 80.46% to 99.29% |

This measures **retrieval only**. Finding the right page does not show that an answer is correct, and the application's retrieved passages are not verified citations.

#### What is still missing

- No frozen test set and no final evaluation.
- No independent measurement of answer accuracy.
- Evidence (NLI) verification is not validated. It can be switched on, but was not part of these measurements.
- No validated routing classifiers.
- None of the three baselines has been run.
- No calibration or reliability records.

No rule or threshold was changed in response to these results.

#### Running them again

```powershell
.\.venv\Scripts\python.exe -X utf8 data_prep.py approval-digest
.\.venv\Scripts\python.exe -X utf8 evaluate.py dev-metrics --confirm-sheets <digest> --out <new file>
```

The command needs the author's review sheets, which are not in the repository, so others cannot reproduce the run from a clone alone. It refuses to overwrite an existing results file.

## Privacy, cost, and safety controls

The current design includes safeguards intended to prevent accidental or unauthorised model calls:

- Live model calls are disabled by default.
- The approved model allow-list is empty.
- The daily call cap is unset, which blocks live calls.
- Only the `--live` flag changes these three, in memory, using the separate `LIVE_DEMO_*` values in `config.py`.
- The project budget for paid API usage is INR 0; paid API use is not part of the approved plan.
- Local tests use fake LLM clients.
- The LLM client applies cache-first handling, call limits, and a minimum request interval to calls made through the Gemini backend.

These controls do not make the prototype a complete security or privacy solution. In particular, the existing response cache stores model replies as plain text without expiry or redaction. Trace redaction is best-effort and pattern-based. Names, email addresses, other personal data, and unrecognised secrets may remain in stored data. Review [`docs/PRIVACY_AND_RETENTION.md`](docs/PRIVACY_AND_RETENTION.md) before using the software with sensitive information.

Do not put real confidential enterprise data, personal information, credentials, or production requests into this demonstration.

## Evidence, acceptance and images (8 December 2026)

- **Which passages count.** A disagreeing passage counts as a contradiction, gives "uncertain" (not passed, not called contradicted), or is ignored. Uncertain covers a one-way disagreement next to a clear statement of the claim (counted when the risk is high), a differently named subject, and a one-way disagreement in other words. A sentence sharing no word with the claim is weighed only if the local embedding model rates them at least 0.40 similar. This differs from specification 6.2 ("any window"); `NLI_RELEVANCE = False` restores it. On 60 AI-written holdout cases the check was right on 44, and passed 4 claims it should not have ([report](docs/EVIDENCE_VERIFICATION_CHALLENGE_REPORT.md)).
- **Full-sentence answers** are compared with the statement by the local model, so "France's capital city is Paris." is not rejected for its wording.
- **Acceptance bar.** The observed rate k/n is compared with the bar, as specification 6.3 says (`ACCEPTANCE_POLICY = "point_estimate"`). The Wilson 95% interval and sample size are shown with it. No approved reliability records exist, so nothing is ACCEPTED.
- **Independent review** is stated for every answer: none planned, unavailable, self-review refused, simulated, or by another model.
- **Evaluation** adds the 95th-percentile latency and a paired bootstrap (2,000 resamples, seed 2026). Neither has any real figure yet.
- **Images:** `python app.py --image <file> --ask "<question>"` ([details](docs/PHASE4_HANDOFF.md)).

## Limitations and planned work

The most important gaps between the current prototype and the intended system are:

1. Test live mode beyond the single real answer so far, and verify the large model. Live calls stay disabled by default, and the no-paid-usage policy and explicit call safeguards still apply.
2. Validate the routing classifiers on independent labels before deciding whether to use them.
3. Improve high-risk detection, including calibrating and evaluating the embedding-similarity risk layer, which is connected but switched off, and measure it on data not used to build it.
4. Try the local evidence model for real, validate it, and add a real verifier.
5. Try the vision route with the approved large model.
6. Complete data review and calibration preparation.
7. Freeze an eligible test set only after the required review and approval.
8. Run the authorised evaluation and report measured results with uncertainty intervals.
9. Build the results interface and compare the required baselines.

These are planned items, not claims about current functionality. The project specification and stage reports describe the intended requirements and remaining work.

## AI assistance and data provenance

Claude Code was used as an AI coding assistant for substantial portions of the implementation, tests, documentation, synthetic handbook content, and development datasets. The author reviewed and approved some work; other files or components remain marked for review in the project history.

AI assistance does not move responsibility. The author set the requirements, approves what is committed and is responsible for the submitted work and its validation. Approval is not a line-by-line code review, and nothing here should be read as validated unless it is reported as measured or reviewed.

In particular:

- The fictional Acme handbook is AI-drafted synthetic content.
- Development and risk examples were drafted with AI assistance.
- An inactive, unapproved draft safety phrase layer was prototyped with Claude Code. It is excluded from the committed application: it has not been reviewed, measured or approved.
- Some calibration labels and grading rules were AI-proposed and author-approved; they are not independent blind labels.
- The 170-question draft test set and answer keys are AI-generated and have not been frozen or evaluated.
- The offline demonstration's model replies are scripted.
- On 4 December 2026, Claude Code assisted with implementing the Gemini backend in `llm_client.py`, its tests, test network safeguards and related documentation.
- On 4 December 2026, Claude Code also implemented the app's live mode: changes to `app.py`, `executor.py` and `config.py`, the new `tests/test_live_mode.py` and the related README text.
- On 4 December 2026, Claude Code also implemented the local API: changes to `app.py` and `requirements.txt`, the new `tests/test_api.py` and the related README text.
- On 4 December 2026, Claude Code wrote the React front end: the configuration and source files in `frontend/`, the `.gitignore` entries for it and the related README text. The components in `frontend/src/components/ui/` were generated by the shadcn tool (version 4.24.0), run by Claude Code. The author set the requirements and approved the work in steps; this code should not be read as independently written by the author, and approval is not a line-by-line code review.
- On 4 December 2026, Claude Code also implemented the development measurements: the `dev-metrics` command in `evaluate.py`, the new `tests/test_dev_metrics.py` and the related README text. It also ran the command, at the author's instruction, to produce `results/dev/metrics.json`. The author approved the definitions before the run and confirmed the review sheets.
- On 4 December 2026, Claude Code rewrote `docs/FINAL_DEMO_SCRIPT.md` and `docs/SUBMISSION_READINESS.md`, and fixed a fault it had introduced with the local API, which stopped `streamlit run app.py` from starting: a change to `app.py` and the new `tests/test_streamlit_startup.py`.
- On 4 December 2026, Claude Code implemented the Graph Explorer: the graph definitions and `GET /api/graphs` in `app.py`, the new `tests/test_graph_definitions.py`, `frontend/src/components/Journey.tsx`, changes to `frontend/src/App.tsx` and `frontend/src/lib/api.ts`, and the related README text.
- On 4 and 5 December 2026, Claude Code improved how the Streamlit page presents recorded execution details: formatting functions and page layout in `app.py`, the new `tests/test_trace_view.py`, one added test in `tests/test_live_mode.py` and the related README text.
- On 5 December 2026, Claude Code investigated the risk gate's missed development cases and audited the repository against the specification: `results/diagnostics/risk_gate_fn_investigation.md`, `docs/SPECIFICATION_COMPLIANCE_MATRIX.md`, added retry-limit tests, and updated related documents. No risk rule was changed.
- On 5 December 2026, Claude Code saved the author's 30 diagnostic pairs, ran them through the local model, wrote the files in `results/diagnostics/`, rewrote `docs/SUBMISSION_READINESS.md` and `docs/FINAL_DEMO_SCRIPT.md`, and updated the related README text.
- On 5 December 2026, Claude Code changed how contradictions are handled: `executor.py`, `app.py`, tests in `tests/test_nli.py` and the related README text.
- On 5 December 2026, Claude Code ran the evidence model smoke test and diagnostics on synthetic sentences it drafted (the author gave the neutral reading of the "walk alone" claim), added the diagnostic tests and wrote the related README text. These sentences are not evaluation labels.
- On 5 December 2026, Claude Code implemented the optional local evidence check: changes to `executor.py`, `config.py`, `app.py`, one expected value in `tests/test_executor.py`, the new `tests/test_nli.py` and the related README text.
- On 6 December 2026, Claude Code implemented dynamic graph composition and the calculator tool node: `router.py`, `executor.py`, `config.py`, the answer labels in `app.py`, the new `tests/test_dynamic_graph.py` and the related README and document text.
- On 6 December 2026, Claude Code added per-node execution records, the canonical node order, and the seven-page Streamlit dashboard in `app.py` (with `config.py` helpers and the `.streamlit/config.toml` theme), plus `tests/test_node_runs.py`, `tests/test_node_order.py` and `tests/test_dashboard.py`.
- On 6 December 2026, Claude Code made `executor.py` walk the composed graph through a node handler registry (`Execution.attempt`, `NODE_HANDLERS`) and wrote `tests/test_graph_execution.py`.
- On 3 December 2026, Claude Code drafted the prompt files `prompts/answer.txt`, `prompts/rewrite.txt` and `prompts/verifier.txt`.
- On 3 December 2026, Claude Code filled the page references (`passage_or_page`) in all 25 rows of the handbook calibration review sheet.
- On 6 December 2026, at the author's instruction, Claude Code ran the public dataset download (`data/raw/`), generated the public calibration review sheet with reserve candidates, presented candidates for the author's review and wrote the author's stated decisions into the sheet. Claude Code also recommended decisions and drafted reason wording, which the author approved. Treat these as AI-proposed and author-approved. In detail: for the ARC-Easy batches it gave its own view of whether the answer keys looked correct, from general knowledge without checking sources; it recommended decisions for SQuAD and GSM8K candidates; and it drafted reason wording for GSM8K. This review was AI-assisted, not independent.
- On 7 December 2026, Claude Code checked the 160 authored train and tune records against the handbook (it may have drafted them, so this was not independent verification) and, with the author's approval of the exact changes, marked them approved, made six wording corrections and retagged 55 drafted labels as `claude_draft_approved` in `data/handbook/items.jsonl`, `data/handbook/cross.jsonl` and `data/risk/split_items.jsonl`.
- On 7 December 2026, at the author's instruction, Claude Code computed the digest of the author's three review sheets and wrote it into `config.py` (`APPROVED_DECISIONS_SHA256`), then built `data/train.jsonl`, `data/tune.jsonl`, `data/calib.jsonl` and `data/splits_manifest.json` with exact-duplicate removal only; the specified near-duplicate check was skipped by the author's choice. Counts, quotas and a repeat in-memory build were checked. Most routing labels in these files are provisional guesses from the data source.
- On 7 December 2026, after a test run had written to the real `kb/` index, Claude Code changed `data_prep.py`, `tests/conftest.py`, `tests/test_dev_metrics.py` and `tests/test_hardening.py` so that tests use temporary data and ChromaDB does not read `.env`. The offline suite then passed (1,955 tests; the tests of an uncommitted draft excluded).
- On 7 December 2026, Claude Code wrote two read-only review reports, delivered in the session and not saved in the repository: training readiness and label quality, and specification, audit safety and risk gate. They changed no code, data or risk rule.
- On 7 December 2026, Claude Code rebuilt the blind label audit in `data_prep.py` (train and tune only, append-only ledger, hash checks, changed `audit-sample` and `apply-audit` commands), updated `tests/test_data_prep.py` and wrote `tests/test_audit_ledger.py`. The author chose this design and chose to label by hand instead of with a model. Verified on synthetic data only: 299 focused tests, then 2,065 in the offline suite (one uncommitted draft test file ignored, one test deselected).
- On 7 December 2026, Claude Code reviewed its own audit code, then fixed what it found: the map's question must belong to its record, the sample size must match, a sheet that may hold answers is never overwritten, and the reviewed view carries only the author's labels (`data_prep.py` and both audit test files). 344 focused tests and 2,110 tests in the offline suite passed, with the same exclusions. The same assistant wrote the code, the tests and the review; no independent review has been done, and no real audit has been run.
- On 7 December 2026, Claude Code updated the audit description in `docs/SPECIFICATION_COMPLIANCE_MATRIX.md`, added dated notes to `docs/STAGE_3_1_FINAL_VERIFICATION.md` and `STAGE_4_PREP_COMPLETION.md`, and added the entries above. The 3 and 6 December entries listed after it were added later from the session record.
- On 7 December 2026, a further review by Claude Code of its own work found that text typed into the wrong cell could still be overwritten, that sampling again replaced `audit_map.json`, and two errors in the documents. Claude Code fixed them: `data_prep.py` (stricter sheet check; an existing map is never replaced), `tests/test_audit_ledger.py`, `tests/test_data_prep.py`, the compliance matrix and this section. 369 focused tests and 2,135 tests in the offline suite passed, with the same exclusions. No real audit has been run.
- On 3 December 2026, Claude Code drafted development items and a listing of them for the author to review (the listing is not committed).
- On 6 December 2026, Claude Code added recorded recomposition, timing and machine-resource reporting: `executor.py`, `app.py`, `config.py`, `llm_client.py`, `tests/test_recomposition.py`, `tests/test_resources.py`.
- On 6 December 2026, Claude Code prototyped an inactive draft safety phrase layer in `router.py` and `config.py`, with its own draft examples and test file. It was removed from the application on 7 December; the examples and test file are not committed.
- On 6 December 2026, Claude Code wired the risk similarity layer, which is left switched off: `router.py`, `config.py`, `executor.py`, `app.py`, `evaluate.py`, `tests/test_similarity_wiring.py`.
- On 6 December 2026, Claude Code built the paired-evaluation tool and ran its scripted structural demonstration: `evaluate.py`, `app.py`, `config.py`, `tests/test_paired_eval.py`, `results/paired/structural_demo.json`. It is not a quality result.
- On 6 December 2026, Claude Code added an uncalibrated complexity estimate: `router.py`, `config.py`, `app.py`, `tests/test_complexity.py`.
- On 6 December 2026, Claude Code built the React execution view. In `frontend/src/`: `App.tsx`, `components/AnswerCard.tsx`, `components/Intelligence.tsx`, `components/Journey.tsx`, `components/ExecutionView.tsx`, `lib/api.ts`, `lib/execution.ts`. Also `tests/test_react_execution.py`; five highlighting tests were removed from `tests/test_graph_definitions.py`.
- On 6 December 2026, Claude Code built the React dashboard pages: `components/Dashboards.tsx`, `components/Overview.tsx`, `components/Shared.tsx`, `components/Traces.tsx`, `lib/dashboard.ts`, related changes to `App.tsx`, `lib/api.ts`, `app.py` and `config.py`, and `tests/test_react_dashboard.py`.
- On 6 December 2026, Claude Code added the safety and history views: `components/Safety.tsx`, `lib/history.ts`, `lib/lifecycle.ts`, related front-end and `app.py` changes, and `tests/test_react_lifecycle.py`.
- On 6 December 2026, Claude Code added live progress streaming: `executor.py`, `app.py`, `config.py`, `App.tsx`, `components/LiveProgress.tsx`, `lib/stream.ts`, `tests/test_dashboard.py`, `tests/test_observer.py`, `tests/test_sse_spike.py`, `tests/test_stream_api.py`, `tests/test_react_stream.py`.
- On 7 December 2026, at the author's instruction, Claude Code prepared the repository for committing: removed the draft safety layer from `config.py` and `router.py`, updated `tests/test_similarity_wiring.py`, added `.gitattributes`, and added these entries and the dataset attribution to this file. 2,136 tests in the offline suite passed, with the uncommitted draft test file ignored.
- On 7 December 2026, at the author's instruction, Claude Code updated this file and `docs/SUBMISSION_READINESS.md` to state that the review sheets are private, and ran the test suite on a copy of the files to be committed.
- On 7 December 2026, Claude Code fixed a trace fault in `executor.py`: checks that had already run were lost when a later step stopped the request. Failure records now carry the attempt number. It also wrote `tests/test_trace_checks.py`. No routing, status or check rule was changed.
- On 7 December 2026, Claude Code made stored traces more complete: execution events, a start time, a schema version, the kind of each failure (check, limit, block or error) and an interrupted verifier re-ask shown as attempted but not completed. Changes to `config.py`, `executor.py`, `app.py`, `frontend/src/lib/api.ts` and `frontend/src/lib/lifecycle.ts`, and the new `tests/test_trace_persistence.py`. No routing, status or check rule was changed.
- On 7 December 2026, Claude Code added trace diagnostics (failed and retried model calls, code version, knowledge-base identity) and the "Trace diagnostics" section of this file. Changes to `config.py`, `llm_client.py`, `executor.py`, `app.py` and `tests/test_trace_persistence.py` (schema version number), and the new `tests/test_trace_diagnostics.py`. No retry count or timing, routing, status or check rule was changed.
- On 8 December 2026, Claude Code added trace retrieval: pages of older traces, lookup by request ID, answer attempts, stored events and diagnostics, and the "Looking at stored traces" section of this file. Changes to `app.py`, `frontend/src/lib/api.ts` and `frontend/src/components/Traces.tsx`, and the new `tests/test_trace_retrieval.py`. No routing, status or check rule was changed.
- On 8 December 2026, Claude Code added offline answer grading, the `evaluate.py routing` command and its two result files, and changed the training gate to follow the split review rules. Changes to `evaluate.py`, `router.py`, `config.py`, `data_prep.py`, `app.py`, this file and the compliance matrix; tests in the new `tests/test_grading.py` and `tests/test_stats.py`, and in `tests/test_evaluate.py`, `tests/test_complexity.py` and `tests/test_similarity_wiring.py`. No routing behaviour was changed.
- On 8 December 2026, after a self-review, Claude Code made GSM8K grading stricter, counted missing replies, added the AI-drafting disclosure and a manifest warning to routing results, made the training gate always check the project's splits, regenerated the two routing result files and added regression tests. Changes to `evaluate.py`, `router.py`, `tests/test_grading.py`, `tests/test_evaluate.py`, `tests/test_complexity.py`, this file and `docs/SUBMISSION_READINESS.md`.
- On 8 December 2026, Claude Code added estimator fitting, the `evaluate.py model-study` command and its result file. Changes to `router.py`, `evaluate.py`, `app.py` (one status message), this file, the compliance matrix and the readiness note; tests in the new `tests/test_model_study.py` and in `tests/test_complexity.py` and `tests/test_similarity_wiring.py`. No routing behaviour or setting was changed.
- On 8 December 2026, Claude Code rewrote the status banner of this file and `docs/FINAL_DEMO_SCRIPT.md`, and corrected two Playground messages in `app.py` (the classifier caption and a safety-override note). No routing, safety or settings change.
- On 8 December 2026, Claude Code redesigned the React front end: a new theme and navigation, the Command Center heading and figures, and the Decision Summary (`frontend/src/`, `frontend/index.html`, `tests/test_react_decision.py`, `tests/test_react_dashboard.py`). Display only: no backend or API change.
- Later on 8 December 2026, Claude Code did a second visual design pass, using Anthropic's Frontend Design skill and Vercel's Web Design Guidelines skill: a pathway map (`components/PathwayMap.tsx`), a compact Decision Summary, a Graph Explorer replay of the recorded node order, and restyled report screens (`frontend/src/`, `frontend/index.html`). Display only.
- The NeuroRoute logo and supporting brand illustrations were generated with OpenAI ChatGPT image generation and supplied by the author: the logo, routing illustration and route cube in `frontend/public/brand/`, and the brand reference sheet in `docs/brand/`.
- Claude Code placed three of those images in the interface and the logo in this README (`components/Brand.tsx`), cropping them on screen without editing the files, and moved the reference sheet to `docs/brand/`.
- On 8 December 2026, Claude Code rewrote `docs/FINAL_DEMO_SCRIPT.md` for the React interface.
- Later on 8 December 2026, Claude Code turned the React front end into a conversation-first workspace (`App.tsx`, `components/AnswerCard.tsx`, `DecisionSummary.tsx`, `ModeBadge.tsx`, `Traces.tsx`, `index.css`), and updated the demo script and one test for the new navigation. It then added pause, step and restart controls to the pathway replay (`components/ExecutionView.tsx`) and polished the answer and details views. No backend, routing or safety code was changed.
- After submission, on 8 December 2026, Claude Code made the evidence check cover the ANSWER and stopped a model from reviewing its own answer: `executor.py`, the new `tests/test_verification.py`, updated expectations in `tests/test_executor.py`, `test_executor_run.py`, `test_nli.py`, `test_recomposition.py`, `test_trace_checks.py`, `test_trace_retrieval.py` and `test_hardening.py`, and the related README text.
- Later on 8 December 2026, Claude Code, working unattended on the author's instruction, added live experiment limits and the large model setting (`config.py`, `llm_client.py`, `executor.py`, `app.py`), a fairer paired comparison, the gated `--final` runner and the answer review report (`evaluate.py`), `.gitignore` entries, `docs/PHASE4_HANDOFF.md`, one compliance matrix row, README text, and tests: the new `tests/test_live_experiment.py` and `test_final_and_review.py`, with updates to `conftest.py`, `test_config.py`, `test_live_mode.py`, `test_evaluate.py` and `test_graph_definitions.py`. No live call was made.
- On 8 December 2026, in a second unattended session on the author's instruction, Claude Code added the evidence relevance rule, meaning-based answer comparison, the acceptance policy setting, independent-review reporting (`executor.py`, `config.py`, `app.py`, `frontend/src/lib/api.ts`, `decision.ts`), p95 and paired bootstrap and the calibration components (`evaluate.py`), the command-line image route (`router.py`, `executor.py`, `app.py`, `prompts/vision.txt`), tests, and the documents `docs/FINAL_COMPLETION_REPORT.md`, `PHASE4_HANDOFF.md`, `SUBMISSION_READINESS.md` and the compliance matrix.
- On 8 December 2026, after the author's review, Claude Code restored the specification's acceptance rule, reworked the evidence relevance rule (`executor.py`, `config.py`, `decision.ts`), made the final runner use the similarity layer and preload the evidence model (`evaluate.py`), added tests and corrected these documents.
- On 8 December 2026, at the author's request, Claude Code wrote 40 development cases and their labels, a separate Claude agent wrote 60 holdout cases and labels (`data/evidence_challenge/`), and Claude Code added the scorer in `evaluate.py`, changed the evidence rules (`executor.py`, `config.py`, `app.py`, `decision.ts`), added and updated tests, and wrote the challenge report. These labels are not human labels.
- On 8 December 2026 (requirement completion, stage 1), Claude Code connected the two trained classifiers to the application behind `--classifiers` (`config.py`, `router.py`, `app.py`, `evaluate.py`), added `tests/test_classifier_routing.py`, changed one guard test in `tests/test_complexity.py`, and added the requirement status table to the completion report.
- On 8 December 2026 (evaluation figures), Claude Code added the specification 12.2 figures to `evaluate.py`, made a run keep its answer from before the first escalation (`config.py`, `executor.py`, `app.py`, `docs/PRIVACY_AND_RETENTION.md`), added `tests/test_spec_metrics.py`, and updated the completion report and compliance matrix. No grade, label or result was written by Claude.
- On 8 December 2026 (Phase 1), Claude Code widened the risk-gate word lists (`config.py`, `router.py`) after reading the missed tune questions, added the `risk-cutoffs` command (`evaluate.py`), set the retrieval cutoff, fixed an unneeded search and the graph description (`executor.py`, `app.py`), moved the labelling prompt to `prompts/label.txt` (`data_prep.py`), added `tests/test_risk_rules.py` and `tests/test_integration.py`, and updated tests that assumed no cutoff.
- On 8 December 2026, Claude Code wrote `docs/RISK_BANK_REVIEW.md` (a reading aid with recommendations on the 60 draft risk examples; it approves none) and `docs/PHASE1_DECISION_NOTES.md`.
- On 8 December 2026 (SQuAD trial), Claude Code added `data_prep.py kb-trial` and `evaluate.py kb-compare`, recorded the handbook fingerprint in the full index manifest, added the screening wording to a passing evidence check (`executor.py`), added `tests/test_kb_trial.py`, updated one expectation in `tests/test_verification.py`, and wrote `docs/SQUAD_TRIAL_REPORT.md`, `docs/RISK_BANK_DECISIONS.csv` and the related README text.
- On 8 December 2026 (high-risk search experiment), Claude Code added an optional source filter to the search class (`data_prep.py`, unused by the application), `evaluate.py kb-risk-search`, tests in `tests/test_kb_trial.py` and `tests/test_verification.py`, and the related report and README text.
- On 8 December 2026 (four-phase batch), Claude Code added handbook terms to retrieval routing (`config.py`, `router.py`), the offline benchmark and status commands (`evaluate.py`), the results page and image upload (`app.py`), the bank-decision command and the test-item image field (`data_prep.py`), image input (`llm_client.py`), vision in the fixed pipelines (`executor.py`), new `tests/test_workflow.py` and `tests/test_multimodal.py`, additions to `tests/test_integration.py` and `test_llm_client.py`, one changed example in `tests/test_complexity.py`, and the related documents.
- On 8 December 2026 (submission), Claude Code added the status-by-phase table and the model download step to this README, updated `docs/FINAL_DEMO_SCRIPT.md` and `docs/SUBMISSION_READINESS.md`, repaired two garbled folder names in the demo script, and narrowed one `.gitignore` rule.
- On 8 December 2026, at the author's instruction, Claude Code changed the wording and layout of the React front end: the new `frontend/src/lib/words.ts`; `frontend/src/App.tsx`; the `AnswerCard`, `CommandHero`, `Dashboards`, `DecisionSummary`, `ExecutionView`, `Intelligence`, `Journey`, `LiveProgress`, `ModeBadge`, `Overview`, `Safety`, `Shared` and `Traces` components; `dashboard.ts`, `decision.ts`, `execution.ts` and `lifecycle.ts` in `frontend/src/lib/`; one expected phrase in `tests/test_react_decision.py`; and this section. No backend code, API, dataset or metric was changed. The same assistant reviewed the change; there was no independent review.

AI assistance and data provenance are disclosed because they affect how the current test and evaluation claims should be interpreted.

## Dataset attribution

NeuroRoute uses seeded subsets (seed 2026) of three public datasets. Their text is not the work of this project.

| Dataset | Source repository (Hugging Face) | Pinned revision | Licence | Questions in the splits |
|---|---|---|---|---:|
| AI2 ARC, ARC-Easy | `allenai/ai2_arc` | `210d026faf9955653af8916fad021475a3f00453` | CC BY-SA 4.0 | 180 |
| SQuAD 1.1 | `rajpurkar/squad` | `7b6d24c440a36b6815f21b70d25016731768db1f` | CC BY-SA 4.0 | 160 |
| GSM8K, `main` | `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` | MIT | 180 |

**Where the material is.** `data/train.jsonl`, `data/tune.jsonl` and `data/calib.jsonl`.

**Files used.** ARC-Easy train and validation; SQuAD train, with its validation file used only to check for shared article titles; GSM8K `main` train. No ARC or GSM8K test file was downloaded.

**Changes made.** Selected subsets; dropped unusable and duplicate items; normalised Unicode and spacing; kept ARC answer options apart from the question and turned numeric option labels into letters; kept only the final number of each GSM8K answer, without commas; added routing labels, split names and review status.

**Citations.**

- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C. and Tafjord, O. (2018). *Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge.* arXiv:1803.05457.
- Rajpurkar, P., Zhang, J., Lopyrev, K. and Liang, P. (2016). *SQuAD: 100,000+ Questions for Machine Comprehension of Text.* Proceedings of EMNLP 2016, 2383-2392. doi:10.18653/v1/D16-1264. SQuAD passages come from Wikipedia.
- Cobbe, K., Kosaraju, V., Bavarian, M., Chen, M., Jun, H., Kaiser, L., Plappert, M., Tworek, J., Hilton, J., Nakano, R., Hesse, C. and Schulman, J. (2021). *Training Verifiers to Solve Math Word Problems.* arXiv:2110.14168.

**CC BY-SA 4.0 notice.** The ARC and SQuAD material in the three files above, including the changes listed, is shared under the Creative Commons Attribution-ShareAlike 4.0 International licence (https://creativecommons.org/licenses/by-sa/4.0/), without warranty of any kind. No endorsement by the dataset authors is implied.

**GSM8K licence.**

> MIT License
>
> Copyright (c) 2021 OpenAI
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR PERFORMANCE OF THE SOFTWARE.

**How the licences were checked (7 December 2026).** Each licence is the one stated on the dataset card at the pinned revision. None of the three repositories holds a separate licence file there. The ARC card states its licence only in its header data, and no ARC or SQuAD copyright line was found. The GSM8K copyright line comes from the current licence file of `openai/grade-school-math` on GitHub. This is a good-faith notice, not legal advice.
## Private review sheets

The calibration review sheets (`data/review/`) are private and are intentionally not in this repository.

- `APPROVED_DECISIONS_SHA256` in `config.py` was calculated from those private sheets. It is kept as a published commitment.
- A clone cannot recompute it, so it cannot independently check the review decisions behind it. `data_prep.py approval-digest` stops with "There are no review sheets.", and the splits cannot be rebuilt. This is intended, not a missing file or a failed check.
- The published splits do contain results of that review: which questions were selected, their answer keys and, in `data/calib.jsonl`, 45 risk labels taken from it.

## Documentation

- [NeuroRoute specification v3.0](docs/NeuroRoute_Specification.pdf)
- [Final completion report](docs/FINAL_COMPLETION_REPORT.md)
- [Submission readiness and setup notes](docs/SUBMISSION_READINESS.md)
- [Final offline demonstration script](docs/FINAL_DEMO_SCRIPT.md)
- [Privacy and retention notes](docs/PRIVACY_AND_RETENTION.md)
- [Stage 4 plan](docs/STAGE_4_PLAN.md)
- [Stage 4 pre-approval](docs/STAGE_4_PREAPPROVAL.md)
- [Stage 4 preparation completion report](STAGE_4_PREP_COMPLETION.md)

---

*Status and test information in this README reflect the project state reported on 4 December 2026. Update this document when implementation or verification status changes; do not replace unmeasured results with estimates.*
