# NeuroRoute submission readiness (4 December 2026)

SNH'26 AI Track, SNH-AI-02. Individual submission.
Official deadline: 6 December 2026, midnight (confirm on the portal whether
this is the start or the end of that day). Author's own target: before
midnight on 5 December.

**The project is not complete.** It is a tested routing and execution core with
real handbook search, a scripted offline demonstration and an opt-in live
mode. Mandatory parts of the specification are missing.

## Overview

    input check -> reasoning and retrieval rules + risk rules
      -> one of five graphs -> executor -> checks -> escalate or stop

| Module | Role |
|---|---|
| config.py | Settings and safeguards |
| llm_client.py | Cached, capped model gateway; Gemini backend; SQLite logs |
| data_prep.py | Data preparation, knowledge base, retriever |
| router.py | Input check, routing rules, risk gate |
| executor.py | Graphs, checks, escalation, decisions |
| evaluate.py | Calibration collection, grading sheets, development measurements |
| app.py | Streamlit page and local FastAPI interface |

`frontend/` is a React front end that talks to the local API.

## 1. Completed and tested

"Tested" means the code behaves as written. It does not mean answers are
correct. Unit tests use fake models and fake embeddings.

- [x] 941 unit tests passed, 0 failed (4 December 2026).
- [x] Five execution graphs with budgets and escalation (model steps faked in
  tests, scripted in the demo).
- [x] Calculator and answer-format checks.
- [x] Rule-based risk gate as code. **Its measured recall is poor; see below.**
- [x] MiniLM embeddings and ChromaDB handbook search (115 chunks).
- [x] Wilson intervals, SQLite call and trace logging, caching and call caps.
- [x] Local FastAPI interface, offline.
- [x] React front end: type check and build passed; it started and served
  status and example requests offline on 4 December 2026.
- [x] Offline development measurements, saved in results/dev/metrics.json.
- [x] Streamlit page, offline: starts and answers an example. A start-up fault
  introduced with the local API was fixed on 4 December 2026, with a
  regression test.

## 2. Implemented but not fully validated

- Keyword routing for reasoning and retrieval need. Not a trained classifier;
  agreement results are weak or uninformative (below).
- Risk gate: rules only. The embedding-similarity layer is coded but not
  connected.
- Live mode (small model only): one real answer and one blocked high-risk
  request in the Streamlit app on 4 December 2026. Otherwise mocked. After
  the start-up fix, the live Streamlit page was loaded in a scratch copy with
  a made-up key; no request was run. Never run live from the React screen.
- Large model: not approved, free-tier access not verified.
- Safe graph verifier: prompt, parser and rules tested with fakes; no real
  model review has run.
- Reliability lookup: code only; no calibration records.
- Calibration collection and grading sheets: tested with fakes only.
- Streamlit page: no results page. The browser fetches its icon from Google
  Fonts, so that icon needs internet access.
- Image and audio: recognised and refused only.
- Setup from a fresh clone on a clean machine: never tried.

### Development measurements (not the specified evaluation)

AI-drafted, author-approved calibration items. No language model was called.
Intervals are 95% Wilson.

| Measure | Result | Interval |
|---|---|---|
| Risk gate counts | TP 15, FP 2, FN 15, TN 13 | |
| Risk gate precision | 15/17 = 88.24% | 65.66-96.71% |
| Risk gate recall | 15/30 = 50.00% | 33.15-66.85% |
| Reasoning agreement (rule always said simple) | 43/45 = 95.56% | 85.17-98.77% |
| Retrieval-need agreement (majority label: 35/45) | 18/45 = 40.00% | 27.02-54.55% |
| All expected pages in top three | 23/25 = 92.00% | 75.03-97.78% |
| At least one expected page in top three | 24/25 = 96.00% | 80.46-99.29% |

**The risk gate misses 15 of 30 approved high-risk calibration examples.**
It must not be presented as reliable high-risk protection.

## 3. Incomplete specification requirements

- [ ] NLI/evidence verifier not integrated and validated.
- [ ] No trained routing classifiers.
- [ ] No frozen independent test set. The 170-question draft is AI-generated,
  not frozen, and has been seen by the AI assistant that develops the system.
- [ ] Three specified baselines (always-small, always-large, always-full) not
  completed.
- [ ] Full specified calibration and evaluation not completed. No
  `evaluate.py --final`, no final-eval tag, no answer accuracy, cost, latency
  or reliability result.
- [ ] Results page not implemented.
- [ ] Embedding-similarity risk layer not connected.
- [ ] Safe graph has no working real verifier.
- [ ] Large model not verified.
- [ ] Image route not built (stretch goal under the approved decisions).
- [ ] Demo escalation case chosen from real logs: not available.
- [ ] Approval fingerprints in config.py are unset.

Economy and Thorough profiles were cut and offline routing optimisation was
deferred by approved decision. This list may not be exhaustive; the
specification in docs/ is the reference.

## Setup and startup

Requirements: Windows, Python 3.11 (tested on 3.11.9), the packages in
requirements.txt, and Node 22.12.0 or newer for the React front end.

    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

The embedding model is not in the repository. This command downloads the
pinned revision from Hugging Face (about 90 MB):

    .\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', cache_dir='models', allow_patterns=['model.safetensors','config.json','config_sentence_transformers.json','modules.json','sentence_bert_config.json','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.txt','README.md','1_Pooling/config.json'])"

Build the index, then start the API:

    .\.venv\Scripts\python.exe -X utf8 data_prep.py kb-handbook
    .\.venv\Scripts\python.exe -X utf8 app.py --api

In a second PowerShell window:

    cd frontend
    npm ci
    npm run dev

Open http://127.0.0.1:5173. No API key is needed offline. See
docs/FINAL_DEMO_SCRIPT.md.

Streamlit page instead of React:

    .\.venv\Scripts\streamlit.exe run app.py

Tests:

    .\.venv\Scripts\python.exe -X utf8 -B -m pytest tests -q -p no:cacheprovider

## What was checked on 4 December 2026

| Check | Result |
|---|---|
| Unit tests | 941 passed |
| `pip check` | No broken requirements |
| `npm run build` (type check and build) | Passed |
| `app.py --api` with `npm run dev`, offline | Started; requests answered through the proxy |
| `streamlit run app.py`, offline | Started; one example answered in headless Chrome (after the fix) |
| `streamlit run app.py -- --live` | Page loaded in a scratch copy, made-up key, no request run |
| `data_prep.py kb-handbook` | Command exists; index not rebuilt |
| `pip install`, model download, `npm ci` | Not rerun in this check |
| GitHub `main` | At commit dde6c8a, same as local, before the fix and these document edits |
| Release tags | None |

## 4. Final actions required before upload

- [ ] Review, commit and push the start-up fix and these documents.
- [ ] Try the setup from a fresh clone.
- [ ] Confirm on the submission portal (none of this is confirmed yet):
  - exact deadline and time zone;
  - whether a video is required, its maximum length, format and where to host
    it;
  - required files, form fields and slides;
  - whether the repository must be public, or how a reviewer gets access;
  - rules on AI assistance and AI-generated data;
  - registration and payment status.
- [ ] Rehearse and record the demo; keep a backup copy.
- [ ] Fill the submission form from the specification's section 15, listing
  only what works. Remove claims about unbuilt parts.
- [ ] Decide whether the specification PDF may be seen by reviewers.
- [ ] Keep data/review/, docs/d3_review/ and data/draft_test/ out of the commit
  unless you decide otherwise.
- [ ] Check that no .env, key, database or model file is staged
  (`.env.example` is meant to be tracked).
- [ ] Verify the repository link works for a reviewer.
- [ ] Submit early and save the confirmation.
