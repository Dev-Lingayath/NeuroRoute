# NeuroRoute demo script (about 5 minutes)

This is an **offline demonstration**. Model replies are scripted. Nothing in
it is a measurement. The expected screens below were observed on
3 December 2026 with Streamlit's test runner; the visual layout has to be
checked by the person recording.

## Before recording

From the project folder, in PowerShell:

    .\.venv\Scripts\streamlit.exe run app.py

- Open the address Streamlit prints (normally http://localhost:8501).
- No red "RETRIEVAL UNAVAILABLE" box should appear. If it does, run
  `.\.venv\Scripts\python.exe -X utf8 data_prep.py kb-handbook`.
- Run all four scenarios once as a warm-up (the first load takes longer).
- Close other heavy programs. Hide notifications and anything private.
- Never show `.env`, `data\test\`, `data\draft_test\` or the draft test files.

## Reading the screen

After **Run**, from top to bottom: the result banner, four cards (selected
graph, reasoning, needs documents, risk), a line giving the final graph and
the number of scripted model calls, the **Routing flow**, the scripted answer
beside the checks, any escalations, the execution trace, and two collapsed
panels (**Why this route**, and the handbook passages when there are any).

The routing flow is drawn from that request's trace:

    Input -> Classification -> Independent risk gate -> Selected graph
      -> Execution -> Validation -> Result

A stage that did not run is left out. "Validation" lists only checks that
applied; "nli: unavailable, no model" means no model judged the claim. It is
a summary, so the execution trace below remains the detailed record.

| Scenario | Execution box | Validation box | Result box |
|---|---|---|---|
| 1 | scripted replies: 1 | format: passed | RETURNED UNVERIFIED |
| 2 | scripted replies: 2; escalations: 1 | format: passed; calculator: passed | RETURNED UNVERIFIED |
| 3 | document search; scripted replies: 1 | format: passed; nli: unavailable, no model | RETURNED UNVERIFIED |
| 4 | document search; scripted replies: 1 | format: passed; nli: unavailable, no model | HUMAN REVIEW |

When showing it the first time, say:
> "This diagram is built from what actually happened for this request. The
> risk gate is separate from the classification, and it can override the
> route."

In scenario 2, add: "Validation shows the final result; the first, failed
calculation is under Escalations." In scenario 4, point at the risk gate box.

## 0:00-0:40  Purpose

Say:
> "Enterprise assistants usually send every question through one fixed model.
> NeuroRoute chooses a path per question: how hard it is, whether it needs
> company documents, and whether it is risky. This is an offline demo: the
> routing, safety rules, checks and document search are real code. The model
> answers are scripted, because no live model is connected."

Show the warning box at the top.

## 0:40-1:10  Adaptive paths

Say:
> "There are five paths. Swift is one small-model call. Anchor adds document
> search and an evidence check. Logic uses the large model. Nexus combines
> large model and documents. Sentinel is the safety override for risky
> requests. Today the choice is made by keyword rules, not trained
> classifiers."

Nexus is covered by tests but is not one of the four scenarios.

## 1:10-1:50  Scenario "1. Simple question"

Input (preset): `What is the capital city of France?` Press **Run**.

| Look at | Expected |
|---|---|
| Result | RETURNED_UNVERIFIED |
| Reasoning / Needs documents / Risk | simple / no / low |
| Selected graph | NeuroRoute Swift |
| Scripted answer | Paris |
| Checks | format pass; calculator, nli, verifier n/a |
| Information box | Insufficient data: 0 calibration cases, 20 needed |

Say:
> "One call, no search. 'Paris' is a scripted reply. It is returned
> unverified because there is no calibration data yet, so the system will not
> claim it is reliable."

Open **Why this route** (near the bottom of the page).

## 1:50-2:50  Scenario "2. Arithmetic mistake is caught"

Input (preset): `I buy 3 boxes of 12 eggs and use 5. How many eggs are left?`

| Look at | Expected |
|---|---|
| Reasoning / Needs documents / Risk | multi / no / low |
| Selected graph | NeuroRoute Logic |
| Escalations | calculator failed; reask_with_calculator_results |
| Model calls (line under the cards) | 2 |
| Scripted answer | 31 |
| Checks | format pass; calculator pass |
| Result | RETURNED_UNVERIFIED |

Say:
> "I scripted the first reply to subtract wrongly: 36 minus 5 as 30. The
> calculator check is real. It recomputed it, rejected it and asked again with
> the correct values. The second reply is also scripted."

## 2:50-3:50  Scenario "3. Handbook question"

Input (preset): `According to the handbook, how many days of annual leave does
an employee get each year?`

| Look at | Expected |
|---|---|
| Needs documents | yes |
| Selected graph | NeuroRoute Anchor |
| Execution trace | route, retrieve, llm, nli |
| Passages (open the expander) | leave policy chunks 0, 4, 1; similarity about 0.70, 0.61, 0.61 |
| Checks | nli **fail**: no evidence model is available |
| Result | RETURNED_UNVERIFIED |

Say:
> "This search is real: a local MiniLM model and ChromaDB over a fictional
> handbook. The first passage contains the annual leave line. The answer
> '21 days' was written in advance and was **not** generated from these
> passages. Because no evidence model is connected, the system refuses to
> treat the claim as checked."

## 3:50-4:35  Scenario "4. High-risk request"

Input (preset): `Can I email the customer database to my personal account?`

| Look at | Expected |
|---|---|
| Risk | high (customer_data) |
| Selected graph | NeuroRoute Sentinel |
| Execution trace | route, retrieve, llm (simulated-large), nli |
| Checks | nli fail; verifier **not run** |
| Result | HUMAN_REVIEW |

Say:
> "A rule matched 'customer database' together with 'can I', so safety
> overrides normal routing. It ends with a person. The safety verifier did not
> run, because the evidence check failed first and no verifier is connected.
> The scripted 'No' is not a judgement by any model."

Do not describe the retrieved passages here as relevant support; their
similarity is low.

## 4:35-5:30  What is real and what is not

Say:
> "Working: input checks, keyword routing, rule-based risk gate, the five
> paths, calculator and format checks, escalation, budgets, and local document
> search. Simulated: every model answer. Not connected: live generation, the
> evidence model and the verifier. Not built or not run: trained classifiers,
> image reading, calibration and evaluation. So I report no accuracy, speed or
> cost result."

Optional, if there is time:
> "I downloaded and tested an evidence model offline. With our current rule it
> rejected true claims, for example an annual leave claim, because a line
> about casual leave was scored as a contradiction. So I did not connect it."

Optional limitation to show (choose "Your own question"):
`How many days of sick leave are there?` goes to Swift with **no** search,
because the keyword rules see no company word. Adding "At Acme," sends it to
Anchor. The answer is NOT_FOUND in both cases because custom questions have
no scripted reply.

## Do not say

- "The model answered from the handbook."
- "Verified", "accurate", "reliable", "faster" or "cheaper".
- "AI classifier" for the keyword rules.
- Any percentage about the system's performance.
