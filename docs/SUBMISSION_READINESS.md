# NeuroRoute submission readiness (3 December 2026)

SNH'26 AI Track, SNH-AI-02. Deadline 6 December 2026; the exact time must be
confirmed on the portal.

**The project is not complete.** It is a tested routing and execution core with
real handbook search and a scripted offline demonstration. Mandatory parts of
the specification are missing.

## Overview and architecture

NeuroRoute chooses a computation path for each question.

    input check -> reasoning and retrieval rules + risk rules
      -> one of five graphs -> executor -> checks -> escalate or stop

| Module | Role |
|---|---|
| config.py | Settings and safeguards |
| llm_client.py | Cached, capped model gateway; SQLite logs |
| data_prep.py | Data preparation, knowledge base, retriever |
| router.py | Input check, routing rules, risk gate |
| executor.py | Graphs, checks, escalation, decisions |
| evaluate.py | Calibration collection only |
| app.py | Offline demonstration |

## Truth table

| Component | Actual implementation | State | Verified evidence | Limitation |
|---|---|---|---|---|
| Modality detection | Text, audio, image and empty input handling | Partial | Probe: audio and empty give UNSUPPORTED_INPUT; unit tests | Images are rejected, not read; the demo has no upload |
| Reasoning classification | Keyword and quantity rules | Partial (rules) | Four scenarios; tests | No trained classifier or training code |
| Retrieval classification | Keyword rules | Partial (rules) | Same | Misses questions that name no company term |
| Risk detection | Rule layer | Partial | Scenario 4; tests | The embedding similarity layer is coded but not connected |
| Semantic embeddings | MiniLM, pinned local revision | Real | Loaded offline | 256 word-piece limit |
| ChromaDB knowledge base | Persistent, cosine, 115 chunks | Real, handbook only | check_kb reports no problem | No SQuAD articles |
| Semantic retrieval | Top-k search wired to executor and demo | Real | Scenarios 3 and 4; tests | Can miss; no relevance cut-off |
| Five execution graphs | State machine with budgets | Logic real, model nodes simulated | Tests; four graphs seen in the demo | Nexus not shown in the demo |
| Calculator | Restricted evaluator | Real | Scenario 2; tests | Text rules for the final value are not complete |
| Format validation | Answer template check | Real | All scenarios; tests | Checks form, not truth |
| NLI evidence verification | Rule logic only; model tested in scratch scripts | Not connected | Demo shows "no evidence model is available" | Current rule rejected true claims in exploratory tests |
| Safe graph verification | Prompt, parser and rules; fake verifier | Simulated | Tests with fake replies | Never reached in the demo; no model review exists |
| Escalation | Failure-targeted, bounded | Real logic | Scenario 2; tests | Not exercised with a real model |
| Reliability lookup | Code with approval gate | Partial, empty | Demo shows 0 cases; tests | No calibration records |
| Wilson intervals | Implemented | Real | Unit tests | No real data to apply it to |
| SQLite tracing | Trace table in llm_client | Real, not used by the demo | One trace stored in a temporary database | The demo saves nothing |
| Live LLM generation | Backend is a placeholder; calls switched off | Not implemented | A call is refused (LIVE_DISABLED) | No model has produced any answer |
| Streamlit interface | One page, four presets and free text | Partial | Test runner: no exceptions; server HTTP 200 | No results page, image upload, latency or cost view |
| Evaluation pipeline | Calibration collection, grading sheets, record building | Mostly missing | Tests with fakes | No baselines, metrics or --final; cannot run for real |

## Simulated in the demo

- Every model reply, including the arithmetic mistake and its correction.
- The verifier object, which reviews nothing.

## Setup

Requirements: Windows, Python 3.11.9, the packages in requirements.txt.
These steps have **not** been tried on a clean machine.

    py -3.11 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

The embedding model (about 92 MB, Apache-2.0) is not in the repository. This
command downloads the pinned revision from Hugging Face:

    .\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', cache_dir='models', allow_patterns=['model.safetensors','config.json','config_sentence_transformers.json','modules.json','sentence_bert_config.json','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.txt','README.md','1_Pooling/config.json'])"

Then build the index and start the demo:

    .\.venv\Scripts\python.exe -X utf8 data_prep.py kb-handbook
    .\.venv\Scripts\streamlit.exe run app.py

No API key is needed. See docs/FINAL_DEMO_SCRIPT.md.

## Tests

    .\.venv\Scripts\python.exe -X utf8 -B -m pytest tests -q -p no:cacheprovider

3 December 2026: **729 passed, 0 failed, 0 skipped.** Unit tests use fake
models and fake embeddings. They show the code behaves as written, not that
answers are correct. `pip check` reports no broken requirements and installed
versions match requirements.txt.

## Evaluation status

- No calibration and no final evaluation have been run.
- No accuracy, latency, cost or reliability result exists.
- The 170-question set in data/draft_test/ is an AI-generated draft, not
  reviewed, not frozen, and seen by the AI assistant that develops the system.
  Open labelling and wording problems were reported to the author.
- Both approval fingerprints are unset.

## Outstanding submission tasks

- [ ] Confirm on the portal: exact deadline, registration, required files and
      video length, and rules on AI assistance and AI-generated data
- [ ] Read README.md fully and correct anything you disagree with
- [ ] Decide whether the draft test set is submitted at all
- [ ] Decide whether the specification PDF and your review sheets may be public
- [ ] Rehearse and record the demo; keep a backup copy
- [ ] Create the commit in the **project folder** repository (branch main).
      A second, empty repository exists inside .venv; do not use it
- [ ] Before `git add`, exclude: `*.bak-*` files, the three
      `NeuroRoute_170_Draft_Test_Set*` files, `data/draft_test/`
      (unless you decide otherwise); they are not ignored today
- [ ] Check that no .env, key, database or model file is staged
- [ ] Verify the repository link works for a reviewer
- [ ] Submit early and save the confirmation
