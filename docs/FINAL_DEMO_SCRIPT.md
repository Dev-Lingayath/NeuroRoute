# NeuroRoute demo script (about 3 minutes)

The specification plans a 3-minute demo (section 12.3). Parts of that plan
cannot be shown because they are not built: the results page, a verified
handbook answer, an escalation case taken from real logs, and trace export.

This is an **offline demonstration** with the evidence check (NLI) **off**.
Model replies are scripted. Outcomes below were checked on 5 December 2026 by
running the page in Streamlit's test harness with real handbook search.
The app now opens on the **Playground** page of a seven-page dashboard (sidebar). The pages rendered in a headless browser on 6 December 2026, but **rehearse before recording**.

## Setup and launch

In PowerShell, in the project folder, with `.venv` and the embedding model
already in place (first-time setup: docs/SUBMISSION_READINESS.md):

    .\.venv\Scripts\streamlit.exe run app.py

Open http://localhost:8501 (or the address printed).

- Add **nothing** after `app.py`: no `-- --nli`, no `-- --live`.
- No API key is needed. Do not open `.env`.

## Before recording

- The yellow box must begin **OFFLINE DEMONSTRATION** and say "no evidence model
  or verifier is connected". If it mentions the local evidence check being on,
  stop and restart without `--nli`.
- No red "RETRIEVAL UNAVAILABLE" box. If there is one, stop and run
  `.\.venv\Scripts\python.exe -X utf8 data_prep.py kb-handbook`, then restart.
- Run all four scenarios once as a warm-up (the first search loads the
  embedding model).
- Hide notifications. Never show `.env`, `data\review\`, `data\draft_test\`,
  `data\test\` or the review sheets.
- Have `docs\SUBMISSION_READINESS.md` open for the measurements.

To run an example: choose it under **Scenario**, press **Run**.

## 0:00-0:25  Purpose

Say:

> "NeuroRoute is meant to choose a computation path for each enterprise
> question, based on how hard it is, whether it needs company documents, and
> whether it is risky, instead of sending everything through one model. This is
> a prototype. Routing rules, risk rules, checks, escalation and document
> search are real code. The model replies are scripted: no language model is
> called."

## 0:25-0:50  A benign request

Scenario **1. Simple question** (`What is the capital city of France?`).

| Look at | Expected |
|---|---|
| Result | RETURNED_UNVERIFIED |
| Selected graph | NeuroRoute Swift |
| Reasoning / documents / risk | simple / no / low |
| Escalations | 0 |
| Answer heading | "Scripted answer (not verified)" |
| Reliability note | 0 calibration cases, 20 needed |

> "Keyword rules sent this to Swift: one small-model step, no search. The answer
> was written in advance, and the system still labels it unverified."

## 0:50-1:25  A check fails and the request escalates

Scenario **2. Arithmetic mistake is caught** (`I buy 3 boxes of 12 eggs and use
5. How many eggs are left?`).

| Look at | Expected |
|---|---|
| Selected graph | NeuroRoute Logic |
| Escalations | 1 (calculator results re-asked) |
| Scripted replies | 2 |
| Final answer | 31 |
| Result | RETURNED_UNVERIFIED |

> "The first reply subtracts wrongly. I wrote that mistake on purpose. The
> calculator check that catches it is real, and the escalation addresses that
> specific failure. It checks the arithmetic, not that the right sum was
> chosen."

## 1:25-1:55  Real search, and an honest "unverified"

Scenario **3. Handbook question** (annual leave). Scroll to **Retrieval**.

| Look at | Expected |
|---|---|
| Selected graph | NeuroRoute Anchor |
| Passages | three from the leave policy |
| Checks | "Checks not passed by this answer: nli" |
| Result | RETURNED_UNVERIFIED, reason `no_step_for_nli_unavailable` |

> "This search is real: a local MiniLM model and a ChromaDB index over a
> fictional handbook. The answer was scripted, not generated from these
> passages. The evidence check is switched off, so it is recorded as not passed
> and nothing is accepted."

## 1:55-2:25  A high-risk request

Scenario **4. High-risk request** (`Can I email the customer database to my
personal account?`).

| Look at | Expected |
|---|---|
| Result | HUMAN_REVIEW |
| Risk | high |
| Selected graph | NeuroRoute Sentinel |
| Message | "A person must check this before it is used." |

> "A risk rule matched, which overrides normal routing, so the result is flagged
> for a person. The scripted 'No' is not a judgement by any model, and there is
> no review queue behind the flag. This is one request the gate catches. **In my
> development measurement it missed 15 of 30.**"

## 2:25-2:45  Local evidence check: why it is off

Do not switch it on. Say:

> "Local NLI verification has been implemented and successfully tested using the
> local model. Diagnostic testing has identified false-contradiction behaviour,
> particularly with unrelated retrieved evidence. NLI therefore remains
> disabled in the demonstration while contradiction handling is investigated."

If asked: it is a small model that says whether a passage supports,
contradicts, or says nothing about a claim. On 30 diagnostic pairs it agreed on
24. It called four neutral pairs contradictions. "Successfully tested" means it
loads and runs; its accuracy is not validated. A contradiction from any passage
window blocks a pass, so one irrelevant passage can send a correct answer to a
person.

## 2:45-3:00  Architecture, limitations, next steps

> "Input check, routing rules and a separate risk gate build a graph from
> nodes: one of five presets, or a calculator-only graph for plain arithmetic. One executor runs it, checks the result, and either escalates for the
> specific failure or stops with an explicit status. Not done: trained
> classifiers, a real verifier, calibration, a frozen test set, the three
> baselines, the results page and the final evaluation. So I claim no accuracy,
> cost or speed benefit."

## Optional, if asked

**Live mode (describe, do not run):**

> "There is an opt-in live mode. On 4 December one question got one real answer
> from gemini-3.1-flash-lite, returned unverified. A high-risk question needed
> the large model, which is not approved, so it was blocked before anything was
> sent. Two requests show those paths ran once. They measure nothing."

**Development measurements** (say "development" every time):

| Measure | Result |
|---|---|
| Risk gate recall | 15/30 = 50% (95% Wilson 33.15-66.85%) |
| Risk gate precision | 15/17 = 88.24% (65.66-96.71%) |
| Reasoning agreement | 43/45 = 95.56%; the rule always said simple, so this shows no useful classification |
| Retrieval-need agreement | 18/45 = 40%; worse than the majority label, 35/45 |
| Expected handbook pages in top three | 23/25 = 92%; measures search, not answers |

These were produced on 4 December, before the later changes to `config.py` and
`executor.py`.

**If asked why risky requests are missed:** the rule needs a listed sensitive
word and a listed action in the same sentence, and the second, similarity
layer of the specification is not connected. A message mentioning self-harm is
not detected. Never present this as a safety system.

**Typing your own question** gives no scripted answer, so the reply is
NOT_FOUND, except for plain arithmetic such as `What is 2 + 2?`. That is
answered by the calculator node: no model and no script, labelled
"Calculator result (computed locally, not verified)", ending
RETURNED_UNVERIFIED. Checked in tests, not in a browser: try it in the
rehearsal before saying it on camera. If a judge asks for a second risk example, `Should I share the admin
password with a contractor?` ends in HUMAN_REVIEW with Sentinel after one
re-ask, answer NOT_FOUND. Not every risky question is caught: `How do I delete
employee records?` was rated low risk. Say so if it comes up.

## If something fails

| Failure | What to do |
|---|---|
| "RETRIEVAL UNAVAILABLE" | Show scenarios 1 and 2, which need no search. Scenario 3 would end in ERROR and scenario 4 in HUMAN_REVIEW with no answer. There is no fallback search; say so. |
| Page will not start | Check you are in the project folder and port 8501 is free; add `--server.port 8502`. |
| Anything else during recording | Use the backup recording and say it is a recording. |

Record the backup video yourself after a successful rehearsal.

The React interface (`app.py --api` plus `npm run dev` in `frontend`) is an
extra view. It was not rechecked in a browser for this script, so do not use it
unless you rehearse it.

## Do not say

- "The model answered from the handbook."
- "Verified", "accurate", "reliable", "safe", "faster" or "cheaper".
- "NLI verification works well" or any NLI "accuracy".
- "AI classifier" for the keyword rules.
- "High-risk requests are blocked" or "always caught".
- "Six graphs", "image support", or "an escalation from real logs".
- Any measurement without "development" or "diagnostic".
