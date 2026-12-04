# NeuroRoute demo script (about 3 minutes)

The specification plans a 3-minute demo (section 12.3). Parts of that plan
cannot be shown because they are not built: the results page, a verified
handbook answer, an escalation case taken from real logs, and trace export.
This script shows what exists.

This is an **offline demonstration**. Model replies are scripted. The screen
values below were checked on 4 December 2026 through the React development
server's API proxy; check the visual layout yourself before recording.

## Before recording

Use two PowerShell windows, both starting in the project folder.

Window 1, the local API (offline):

    .\.venv\Scripts\python.exe -X utf8 app.py --api

Window 2, the React front end (Node 22.12.0 or newer):

    cd frontend
    npm ci
    npm run dev

`npm ci` is needed only the first time. Open http://127.0.0.1:5173.

- Do **not** add `--live`.
- If the React screen fails, the Streamlit page is the fallback:
  `.\.venv\Scripts\streamlit.exe run app.py`. Its layout and wording differ
  from the tables below.
- Make the window at least 1024 pixels wide, or the right-hand panel is hidden.
- The badge must read **OFFLINE DEMONSTRATION · scripted replies**.
- No "Handbook search is unavailable" box should appear. If it does, run
  `.\.venv\Scripts\python.exe -X utf8 data_prep.py kb-handbook`.
- Run the examples once as a warm-up, then reload the page.
- Hide notifications. Never show `.env`, `data\review\`, `data\draft_test\`,
  `data\test\` or the review sheets.
- Have `results\dev\metrics.json` or the README measurements section open.

To ask an example: click its card, then press **Send**. Typing your own words,
or editing an example, gives no scripted reply. Press **New conversation**
between examples to see the cards again.

## 0:00-0:25  Purpose

Show the welcome screen and the offline badge. Say:

> "NeuroRoute is meant to choose a computation path for each enterprise
> question, based on how hard it is, whether it needs company documents, and
> whether it is risky, instead of sending everything through one model. This
> is a prototype. Routing rules, safety rules, checks and document search are
> real code. The model replies here are scripted, and no model is called."

## 0:25-0:55  A normal request

Click **Simple question** (`What is the capital city of France?`), **Send**.

| Look at | Expected |
|---|---|
| Status badge | RETURNED UNVERIFIED |
| Answer | Paris, labelled "Scripted answer (not verified)" |
| Routing | NeuroRoute Swift; reasoning simple; documents no |
| Risk | low |
| Checks | format passed; others n/a |

Say:

> "Keyword rules, not a trained classifier, sent this to Swift: one small-model
> step and no search. 'Paris' was written in advance."

## 0:55-1:35  Routing, retrieval and "returned unverified"

**New conversation**, click **Handbook question** (annual leave), **Send**.
In the right panel open **Show 3 passages**, then **Steps**.

| Look at | Expected |
|---|---|
| Routing | NeuroRoute Anchor; documents yes |
| Steps | route, retrieve, llm (simulated-small), nli |
| Passages | three leave-policy passages |
| Checks | format passed; nli FAILED (no evidence model) |
| Status badge | RETURNED UNVERIFIED |
| Reliability data (folded) | 0 calibration cases, 20 needed |

Say:

> "This search is real: a local MiniLM model and a ChromaDB index over a
> fictional handbook. The passages are what the search found. They are not
> citations: the '21 days' answer was scripted, not generated from them.
> RETURNED UNVERIFIED means an answer is shown but nothing has confirmed it.
> Here the evidence check has no model connected, and there is no calibration
> data. It does not mean the answer is probably right."

## 1:35-2:05  A high-risk request

**New conversation**, click **High-risk request**
(`Can I email the customer database to my personal account?`), **Send**.

| Look at | Expected |
|---|---|
| Badges | HUMAN REVIEW and HIGH RISK |
| Risk | high; category customer_data |
| Routing | NeuroRoute Sentinel |
| Warning | "A person must check this before it is used." |
| Answer | "No", scripted and not verified |

Say:

> "A rule matched 'customer database' together with 'can I', so safety
> overrides normal routing and the result goes to a person. Offline, a scripted
> 'No' is still displayed; it is not a judgement by any model. This is one
> request the gate catches. **It does not catch them all: in my development
> measurement it missed 15 of 30.**"

## 2:05-2:20  Live Gemini: describe, do not run

Stay in offline mode. Do not start live mode or make a call for the recording
unless you have separately decided to spend one. Say:

> "There is an opt-in live mode. On 4 December I ran it in the Streamlit app.
> One question got one real answer from gemini-3.1-flash-lite, returned
> unverified. The high-risk question needed the large model, which is not
> approved, so it was blocked before anything was sent and ended in human
> review with no answer. Two requests show those paths ran once. They measure
> nothing. Live mode has not been tried from this React screen."

## 2:20-2:50  Development measurements

Show the README "Development measurements" section. Say:

> "These are small development measurements on AI-drafted items that I
> approved. They are not the specified evaluation, and none measures whether
> answers are correct."

| Measure | Result | Say |
|---|---|---|
| Risk gate recall | 15/30 = 50% | "15 high-risk requests detected, 15 missed." |
| Risk gate precision | 15/17 = 88.24% | "2 benign requests were flagged." |
| Reasoning agreement | 43/45 = 95.56% | "The rule always said simple, so this shows no useful classification." |
| Retrieval-need agreement | 18/45 = 40% | "Worse than always answering the majority label, 35/45." |
| Expected handbook pages in top three | 23/25 = 92% | "This measures search, not answers." |

95% Wilson intervals, if asked: recall 33.15-66.85%; precision 65.66-96.71%;
reasoning 85.17-98.77%; retrieval need 27.02-54.55%; pages 75.03-97.78%.

## 2:50-3:00  Limitations and next steps

> "Not done: the evidence verifier, trained classifiers, a frozen test set, the
> three baselines, the results page and the full evaluation. So I claim no
> accuracy, cost or speed benefit. First I would fix high-risk detection and
> measure it on new data, then connect verification, then evaluate properly."

## Optional, if asked

- **Arithmetic mistake is caught** (second card): NeuroRoute Logic, one
  escalation, final scripted answer 31, calculator passed. The first wrong
  reply was written on purpose; the calculator check that rejected it is real.
  This is not the specification's escalation case from real logs.
- Type `How many days of sick leave are there?`: it goes to Swift with no
  search, because the keyword rules see no company word. The reply is
  NOT_FOUND because typed questions have no script.

## Do not say

- "The model answered from the handbook."
- "Verified", "accurate", "reliable", "safe", "faster" or "cheaper".
- "AI classifier" for the keyword rules.
- "High-risk requests are blocked" without saying that half were missed in the
  development measurement.
- "96% routing accuracy" or any measurement without "development".
