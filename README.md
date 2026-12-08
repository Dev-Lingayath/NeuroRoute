<p align="center">
  <img src="frontend/public/brand/neuroroute_primary_logo.png" alt="NeuroRoute — Adaptive Inference Engine" width="100%">
</p>
 
**NeuroRoute is an adaptive AI inference orchestration engine. It decides, for each request, how that request should be computed.**
 
SpectoV National Hackathon 2026 · AI Track · Problem SNH-AI-02 · Individual submission by Dev Lingayath
 
> **What runs:** complexity estimation and routing, an independent rule-based risk gate that can override routing, an execution graph composed and validated for each request, a model-free calculator tool, format and arithmetic checks, failure-targeted escalation under a budget, local handbook retrieval (MiniLM + ChromaDB), per-node execution traces, a FastAPI backend, a React interface and a Streamlit app.
>
> **Read this before judging it:** the default demonstration runs offline. Model replies are scripted, while retrieval, graph composition and execution, the calculator and all checks are real code. Gemini integration is built in and opt-in (`--live`). Answer accuracy has not yet been evaluated; see [Development status](#development-status).
 
## Overview
 
Enterprise assistants usually send every request through one fixed pipeline. That spends large-model calls on simple questions, skips document lookup when it is needed, and treats a sensitive request like any other.
 
NeuroRoute treats each request as its own computation problem. It estimates what the request needs, assesses risk independently, composes a graph of only the steps required, runs it under a budget, checks the result, and records exactly what ran.
 
> *Every request deserves its own computational path.*
 
## Key features
 
- **Adaptive routing.** Reasoning and retrieval labels are estimated per request by explainable keyword rules. Optional trained classifiers are available with `--classifiers`.
- **Independent risk gate.** A sensitive object and an action in the same sentence, across six categories, route the request to Sentinel. Risk can only make handling stricter.
- **Dynamic graph composition.** Nodes (`retrieve`, `llm_small`, `llm_large`, `calc_tool`, `format_check`, `calc_check`, `nli_check`, `verify`) are chosen per request. `validate_graph` rejects cycles, missing dependencies and unsafe high-risk graphs before anything runs.
- **Local retrieval.** Sentence Transformers `all-MiniLM-L6-v2` (pinned revision) and ChromaDB over a fictional 13-page company handbook (115 chunks), with an integrity manifest.
- **Deterministic tools.** A restricted-AST calculator answers pure arithmetic with no model call and checks the numbers in model answers.
- **Targeted escalation.** Each failed check maps to one specific next step, within a budget of 2 escalations, 5 model calls and 20 seconds. The planner refuses retries that repeat a path, check less or exceed the budget.
- **Observability.** Every node records its status, timing, provenance (real, scripted or fake) and error codes. Traces are redacted, and live-mode traces are stored in SQLite.
 
## How it works
 
```mermaid
flowchart TD
    A["User request"] --> B["Input validation and modality gate"]
    B --> C["Complexity estimation"]
    C --> D["Independent risk gate"]
    D --> E["Dynamic graph composition"]
    E --> F["Graph validation"]
    F --> G["Component execution"]
    G --> H["Verification checks"]
    H --> I{"Checks passed?"}
    I -->|Yes| J["Final decision"]
    I -->|No, budget left| K["Targeted escalation"]
    I -->|No, budget spent| J
    K --> E
    J --> L["Execution trace"]
```
 
Responses end with one status: `RETURNED_UNVERIFIED`, `HUMAN_REVIEW`, `UNSUPPORTED_INPUT`, `UNREADABLE_IMAGE` or `ERROR`. `ACCEPTED` is granted only from graded calibration records (at least 20 per group, compared with the specification's bar).
 
## Computational pathways
 
The pathways are configurations of the same shared components, not separate models. There are two model roles, small and large.
 
| Pathway | Internal name | Chosen when | Steps |
|---|---|---|---|
| **Swift** | `fast` | Simple, no retrieval | small model → format check → calculator check |
| **Anchor** | `grounded` | Simple, needs the handbook | search → small model → checks (+ evidence screening with `--nli`) |
| **Logic** | `reason` | Multi-step reasoning | large model → format check → calculator check |
| **Nexus** | `grounded_reason` | Multi-step and needs the handbook | search → large model → checks (+ evidence screening with `--nli`) |
| **Sentinel** | `safe` | High risk, overriding the labels | search → large model → checks → verifier → human review |
| **Tool** | `calc_tool` | The whole request is arithmetic | calculator → format check (no model) |
 
## Technology stack
 
| Area | Technology |
|---|---|
| Backend | Python 3.11, FastAPI, Streamlit |
| Frontend | React 19, TypeScript, Vite, Tailwind CSS, shadcn/ui |
| Retrieval | Sentence Transformers (`all-MiniLM-L6-v2`), ChromaDB |
| Optional models | `cross-encoder/nli-deberta-v3-small` (`--nli`), scikit-learn classifiers (`--classifiers`), Google Gemini (`--live`) |
| Data and evaluation | NumPy, pandas, scikit-learn |
| Persistence and testing | SQLite, pytest, python-dotenv |
 
Pinned versions are in [`requirements.txt`](requirements.txt) and [`frontend/package.json`](frontend/package.json).
 
## Running locally
 
Developed on Windows with Python 3.11 and Node.js `>=22.12.0`. Run these commands in PowerShell from the project folder.
 
```powershell
# 1. Environment and dependencies
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
 
# 2. Download the pinned embedding model (once, about 90 MB, into models/)
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', cache_dir='models', allow_patterns=['model.safetensors','config.json','config_sentence_transformers.json','modules.json','sentence_bert_config.json','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.txt','README.md','1_Pooling/config.json'])"
 
# 3. Build the handbook index
.\.venv\Scripts\python.exe -X utf8 data_prep.py kb-handbook
```
 
**React interface** (two windows):
 
```powershell
# Window 1: backend on 127.0.0.1:8000
.\.venv\Scripts\python.exe app.py --api
 
# Window 2: frontend
cd frontend
npm ci
npm run dev
```
 
Open <http://127.0.0.1:5173>. The interface has seven sections: Chat, System Overview, Graph Explorer, Execution Traces, Evaluation, Components and Configuration.
 
**Streamlit app** (alternative): `.\.venv\Scripts\streamlit.exe run app.py`
 
If PowerShell blocks activation, call `.\.venv\Scripts\python.exe` directly as shown.
 
## Demonstration mode
 
| Real in the offline demo | Scripted in the offline demo |
|---|---|
| Routing, risk gate, graph composition and validation | Model replies (small and large roles) |
| Local MiniLM + ChromaDB retrieval | The verifier, which is a fake component |
| Calculator tool and calculator, format and escalation logic | |
| Execution traces and node records | |
 
Live mode (`--live`) sends real requests to Gemini. It is off by default, needs `GEMINI_API_KEY` in `.env`, and is protected by a daily call cap, a model allow-list and per-experiment limits. Use only fictional data and a free-tier key with billing disabled. See [Privacy and retention](docs/PRIVACY_AND_RETENTION.md).
 
## Testing
 
```powershell
.\.venv\Scripts\python.exe -X utf8 -B -m pytest tests -q -p no:cacheprovider
```
 
**2,914 tests passed** on 8 December 2026, in the author's working copy. The tests use fake model components and synthetic data. They establish software behaviour (routing, graph validation, budgets, escalation, traces, the API and safeguards), not answer accuracy or model quality.
 
## Development status
 
NeuroRoute is a working offline prototype, not a production system.
 
- **Implemented:** everything listed under [Key features](#key-features), both interfaces, an evaluation harness with paired baselines, grading and calibration tooling, and an offline latency and memory benchmark.
- **Development measurements:** the handbook page was in the top 3 results for 24 of 25 queries, and the risk gate caught 16 of 30 high-risk calibration items. Details are in the [completion report](docs/FINAL_COMPLETION_REPORT.md).
- **Next:** a frozen held-out test set, a live evaluation of accuracy, cost and latency against fixed baselines, stronger high-risk recall, and validation of the optional evidence model and classifiers.
 
Requirement-by-requirement status: [compliance matrix](docs/SPECIFICATION_COMPLIANCE_MATRIX.md).
 
## Documentation
 
- [NeuroRoute specification v3.0](docs/NeuroRoute_Specification.pdf)
- [Final completion report](docs/FINAL_COMPLETION_REPORT.md)
- [Submission readiness and setup notes](docs/SUBMISSION_READINESS.md)
- [Specification compliance matrix](docs/SPECIFICATION_COMPLIANCE_MATRIX.md)
- [Final demonstration script](docs/FINAL_DEMO_SCRIPT.md)
- [Evidence verification challenge report](docs/EVIDENCE_VERIFICATION_CHALLENGE_REPORT.md)
- [Privacy and retention notes](docs/PRIVACY_AND_RETENTION.md)
- [Phase 4 handoff](docs/PHASE4_HANDOFF.md)
 
## Project information
 
| | |
|---|---|
| Developer | Dev Lingayath |
| Hackathon | SpectoV National Hackathon 2026 (SNH'26) |
| Track / problem | AI Track · SNH-AI-02 |
| Participation | Individual |
 
**AI assistance.** Claude Code was used for substantial parts of the code, tests, documentation and synthetic data (the Acme handbook, development and risk examples, and the draft test set). The logo and brand images were generated with OpenAI ChatGPT image generation. The full dated record is in the Git history of this file.
 
<details>
<summary><strong>Dataset attribution and licences</strong></summary>
 
NeuroRoute uses seeded subsets (seed 2026) of three public datasets in `data/train.jsonl`, `data/tune.jsonl` and `data/calib.jsonl`. Their text is not the work of this project. Changes made: selected subsets, removed unusable and duplicate items, normalised text, reformatted ARC options and GSM8K answers, and added routing labels and split metadata.
 
| Dataset | Hugging Face source | Pinned revision | Licence | Questions |
|---|---|---|---|---:|
| AI2 ARC, ARC-Easy | `allenai/ai2_arc` | `210d026faf9955653af8916fad021475a3f00453` | CC BY-SA 4.0 | 180 |
| SQuAD 1.1 | `rajpurkar/squad` | `7b6d24c440a36b6815f21b70d25016731768db1f` | CC BY-SA 4.0 | 160 |
| GSM8K, `main` | `openai/gsm8k` | `740312add88f781978c0658806c59bc2815b9866` | MIT | 180 |
 
- Clark, P. et al. (2018). *Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge.* arXiv:1803.05457.
- Rajpurkar, P., Zhang, J., Lopyrev, K. and Liang, P. (2016). *SQuAD: 100,000+ Questions for Machine Comprehension of Text.* EMNLP 2016, 2383–2392. doi:10.18653/v1/D16-1264. Passages come from Wikipedia.
- Cobbe, K. et al. (2021). *Training Verifiers to Solve Math Word Problems.* arXiv:2110.14168.
 
The ARC and SQuAD material, including the changes listed, is shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), without warranty. No endorsement by the dataset authors is implied.
 
GSM8K — MIT License, Copyright (c) 2021 OpenAI. Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR PERFORMANCE OF THE SOFTWARE.
 
</details>
 
