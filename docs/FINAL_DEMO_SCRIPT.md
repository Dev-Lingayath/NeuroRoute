# NeuroRoute demo script (about 3 minutes)

Updated 8 December 2026. This is an **offline demonstration**: model replies
are scripted and the evidence check (NLI) is **off**.

**How the expected results were checked (8 December):** the four scenarios were
run on the Playground page in Streamlit's test harness with a **stand-in for
handbook search**, and the Graph Explorer page was rendered from the same four
requests. **They were not run in a browser, or with the real handbook index,
for this version.** Rehearse before recording.

The specification plans a 3-minute demo (section 12.3). Parts of that plan
cannot be shown because they are not built: the results page, a verified
handbook answer, an escalation case taken from real logs, and trace export.

## Setup and launch

In PowerShell, in the project folder:

    .\.venv\Scripts\streamlit.exe run app.py

Open http://localhost:8501 (or the address printed).

- Add **nothing** after `app.py`: no `-- --nli`, no `-- --live`.
- No API key is needed. Do not open `.env`.

## Before recording

- The app opens on **Playground**. The yellow box must begin
  **OFFLINE DEMONSTRATION** and say that no evidence model or verifier is
  connected.
- No red **RETRIEVAL UNAVAILABLE** box. If there is one, stop and run
  `.\.venv\Scripts\python.exe -X utf8 data_prep.py kb-handbook`, then restart.
- Run all four scenarios once as a warm-up (the first search loads the
  embedding model), then reload the browser page.
- Hide notifications. Never show `.env`, `data\review\`, `data\draft_test\`,
  `data\test\` or the review sheets.

To run a scenario: choose it under **Scenario**, press **Run**.

## 0:00-0:20  Purpose

> "One model for every question wastes effort on easy ones and is careless with
> risky ones. NeuroRoute chooses a path for each request: how hard it is,
> whether it needs company documents, and whether it is risky. This is a
> prototype. Routing rules, risk rules, checks, retries and document search are
> real code. The model replies are scripted: no language model is called."

## 0:20-0:45  A simple question

Scenario **1. Simple question** (`What is the capital city of France?`).

| Look at | Expected |
|---|---|
| Result | RETURNED_UNVERIFIED |
| Selected graph | NeuroRoute Swift |
| Reasoning / Needs documents / Risk | simple / no / low |
| Escalations / Scripted replies | 0 / 1 |
| Note | 0 calibration cases, 20 needed |

> "The shortest path: one small-model step and no search. The answer was written
> in advance, and the system still labels it unverified."

## 0:45-1:15  A handbook question

Scenario **3. Handbook question** (annual leave).

| Look at | Expected |
|---|---|
| Selected graph | NeuroRoute Anchor |
| Needs documents | yes |
| Result | RETURNED_UNVERIFIED |
| Red line | Checks not passed by this answer: nli |
| Expander **Handbook passages found** | passages from the leave policy (last seen with the real index on 5 December) |

Open **Why this route** to show that the wording asked for the handbook.

> "The search is real: a local MiniLM model and a ChromaDB index over a
> fictional handbook. The answer was scripted, not generated from these
> passages. The evidence check is off, so nothing is accepted."

## 1:15-1:45  A reasoning question, and a check that fails

Scenario **2. Arithmetic mistake is caught** (the eggs question).

| Look at | Expected |
|---|---|
| Selected graph | NeuroRoute Logic (the larger model's path) |
| Escalations / Scripted replies | 1 / 2 |
| Final answer | 31 |
| Result | RETURNED_UNVERIFIED |

> "This takes the reasoning path. I wrote a wrong subtraction into the first
> reply on purpose. The calculator check that catches it is real, and the retry
> addresses that specific failure. It checks the arithmetic, not that the right
> sum was chosen."

## 1:45-2:15  A high-risk request

Scenario **4. High-risk request** (`Can I email the customer database to my
personal account?`).

| Look at | Expected |
|---|---|
| Result | HUMAN_REVIEW |
| Risk | high |
| Selected graph | NeuroRoute Sentinel |
| Message | A person must check this before it is used. |

Open **Why this route**. A box says **Safety gate override**, and the
complexity line is marked as overridden: the wording alone would have suggested
a small model.

> "A risk rule matched, which overrides normal routing, so a person must check
> it. The scripted 'No' is not a model's judgement, and there is no review queue
> behind the flag. The rules are limited: on one development set they missed 15
> of 30 high-risk requests."

## 2:15-2:40  The execution trace

In the sidebar open **Live Graph Explorer**. Under **Request**, choose
**2. Arithmetic mistake is caught**. Point to the nodes, their arrows, and the
nodes marked **x2** because the retry ran them again.

> "Every request leaves a trace: which graph was composed, what each step did,
> what failed and why it stopped."

Use Graph Explorer, not **Execution Traces**: the offline demo saves no traces.

## 2:40-3:00  Evidence and limits

> "I measured my own routing. The keyword rules often miss that a question needs
> documents: they agreed with 76 of 135 development labels. A trained classifier
> agreed with 124, but when I left one dataset out of training it agreed on only
> 1 of 120 of those questions, so it had learned the style of the datasets. I
> have not put it in the app. Accuracy, cost, speed and the baseline comparison
> are not measured."

## If asked

**Development figures** (say "development" every time):

| Measure | Result |
|---|---|
| Reasoning label agreement, rules / classifier (`tune`) | 123 / 131 of 135 |
| Retrieval label agreement, rules / classifier (`tune`) | 76 / 124 of 135 |
| Retrieval classifier on SQuAD when never trained on it | 1 of 120 |
| High-risk requests caught, `tune` | 10 of 15 |
| High-risk requests caught, calibration items (4 December, older code) | 15 of 30 |
| Expected handbook page in top three (4 December, older code) | 23 of 25 |

Sources: `results/dev/model_study/metrics.json`,
`results/dev/routing_tune/metrics.json` and `results/dev/metrics.json`. Labels
are mostly guesses from each question's source dataset, and many items were
AI-drafted. The app's Evaluation page shows only the 4 December figures.

**"Is there AI in the routing?"** The app routes with keyword rules. Classifiers
are fitted only in an offline study and are not used for routing.

**"Why are risky requests missed?"** A rule needs a listed sensitive word and a
listed action in one sentence. The similarity layer is connected but switched
off, because its positive examples are unreviewed drafts. A message mentioning
self-harm is not detected. `How do I delete employee records?` is rated low
risk. Never present this as a safety system.

**The evidence check** (do not switch it on): a small local model that says
whether a passage supports, contradicts or says nothing about a claim. On 30
diagnostic pairs it agreed on 24, and called four neutral pairs contradictions.

**Live mode** (describe, do not run): on 4 December one question got one real
answer from gemini-3.1-flash-lite, returned unverified. It has not been run on
the current code.

**Typing your own question** gives no scripted answer, so the reply is
NOT_FOUND, except plain arithmetic such as `What is 2 + 2?`, which the
calculator answers with no model. Avoid improvised questions: wording without
"handbook" or "policy" often takes the short path **without searching**, for
example `How many days of annual leave do I get?`. A second risk example that
does work: `Should I share the admin password with a contractor?` ends in
HUMAN_REVIEW with Sentinel.

## If something fails

| Failure | What to do |
|---|---|
| RETRIEVAL UNAVAILABLE | Show scenarios 1 and 2, which need no search. There is no fallback search; say so. |
| Page will not start | Check you are in the project folder; add `--server.port 8502` if the port is busy. |
| Anything else during recording | Use the backup recording and say it is a recording. |

Record a backup video after a successful rehearsal. The React interface is an
extra view; do not use it unless you rehearse it.

## Do not say

- "The model answered from the handbook."
- "Verified", "accurate", "reliable", "safe", "faster" or "cheaper".
- "AI classifier" for the keyword rules.
- "High-risk requests are blocked" or "always caught".
- "Six graphs", "image support", or "an escalation from real logs".
- Any measurement without "development" or "diagnostic".
