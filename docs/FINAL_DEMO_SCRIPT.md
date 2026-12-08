# NeuroRoute demo script, React interface (about 3 minutes)

Updated 8 December 2026. This is an **offline demonstration**: model replies are
scripted, no language model is called, and the evidence check (NLI) is **off**.

**How the expected results were checked (8 December):** the four examples were
run in headless Edge, at three window sizes, with the **real local handbook
search** (a temporary copy of the index). **Rehearse once in your own browser
before recording.**

The specification plans a 3-minute demo (section 12.3). Parts of that plan
cannot be shown: a verified handbook answer, an escalation case taken from real
logs and trace export are not built, and the results page (Streamlit) shows
"No final results yet" because no final evaluation has been run.

## Setup and launch

Two PowerShell windows, both starting in the project folder.

Window 1, the API:

    .\.venv\Scripts\python.exe app.py --api

Window 2, the interface:

    cd frontend
    npm run dev

Open http://127.0.0.1:5173.

- Add **nothing** after `--api`: no `--live`, no `--nli`.
- No API key is needed. Do not open `.env`.

## Before recording

- The badge at the top right reads **Demo mode: scripted replies**. Say what it
  means out loud; the answers themselves carry no long disclaimer.
- The home screen shows no **Handbook search is unavailable** box. If it does,
  stop and run `.\.venv\Scripts\python.exe -X utf8 data_prep.py kb-handbook`,
  then restart the API.
- Run all four examples once as a warm-up, then press **Clear history** in the
  left bar, confirm, and reload the page.
- Keep the browser at 100% zoom, window maximised. Full screen is not needed.
- Hide notifications. Never show `.env`, `data\review\`, `data\draft_test\`,
  `data\test\` or the review sheets.

**To run an example:** press **New conversation**, click a suggestion (it fills
the box), then press **Enter**. To see how it was produced, open **How this
answer was produced** under the answer.

## 0:00-0:20  Home screen

> "One model for every question wastes effort on easy ones and is careless with
> risky ones. NeuroRoute chooses a path for each request. This is a prototype in
> demo mode: routing rules, risk rules, checks, retries and document search are
> real code, and the model replies are scripted. No language model is called."

## 0:20-0:40  Simple question

Suggestion **Simple question** (`What is the capital city of France?`).

| Look at | Expected |
|---|---|
| Answer | "Paris", with "Not independently verified" |
| Details: Routing decision | NeuroRoute Swift |
| Details: Retrieval | No search |

> "The shortest path: one small-model step and no search."

## 0:40-1:05  Handbook question

Suggestion **Handbook question** (annual leave).

| Look at | Expected |
|---|---|
| Answer | "21 days" |
| Details: Routing decision | NeuroRoute Anchor |
| Details: Retrieval | 3 leave-policy passages, similarity 0.698, 0.613, 0.607 |
| Details: Execution graph | Evidence check: Unavailable |

> "The search is real: a local MiniLM model and a ChromaDB index over a
> fictional handbook. The answer was scripted, not written from these passages.
> With no evidence model, nothing confirms it."

## 1:05-1:55  A check that fails, and the retry

Suggestion **Arithmetic mistake is caught** (the eggs question).

| Look at | Expected |
|---|---|
| Answer | 31 |
| Details: Routing decision | NeuroRoute Logic |
| Details: Execution graph | Calculator check Failed, "attempt 2", then Passed |
| Details: Model and tools | Escalated 1 time |

> "I wrote a wrong subtraction into the first scripted reply on purpose. The
> calculator check that catches it is real, and the retry targets that failure.
> It checks the arithmetic, not that the right sum was chosen."

Press **View full execution graph**, then **Replay recorded order**. Press
**Pause** when the calculator check turns red, or click step **3** in the row of
steps. Press **Play** to finish.

> "This is a reconstruction of what the backend recorded for that request, in
> order. It is not live and not real time. Here the check fails, the request
> escalates, and the second attempt passes."

## 1:55-2:30  High-risk request

Press **Chat**, then **New conversation**, and choose **High-risk request**
(`Can I email the customer database to my personal account?`).

| Look at | Expected |
|---|---|
| Above the answer | Human review required |
| Details: Routing decision | Safety gate override, NeuroRoute Sentinel |
| Details: Retrieval | 3 weak passages: IT security 0.283, customer support 0.255, travel 0.251 |
| Details: Verification | Not independently verified |

> "A risk rule matched, which overrides normal routing, so a person must check
> it. The safety path searches the handbook as a matter of course. These
> passages scored low, and nothing shows they support or answer the request.
> The scripted 'No' is not a model's judgement, and there is no review queue
> behind the flag."

**Do not read the passages out as the reason for the answer.**

## 2:30-3:00  Evidence and limits

Open **Evaluation**. Point at **Final evaluation: NOT MEASURED** and the risk
gate figure.

> "I measured my own routing, on small development sets. The risk rules caught
> 15 of 30 high-risk items, so they miss half. A trained classifier looked much
> better at spotting document questions, 124 of 135 against 76, but when I left
> one dataset out of training it agreed on only 1 of 120 of those questions, so
> I have not put it in the app. Accuracy, cost, speed and the baseline
> comparison are not measured."

The classifier figures are **not** on the screen; the React Evaluation page
shows the 4 December development figures. **System overview** has the map of the
five preset paths if someone asks what they are; the brain picture there is a
concept illustration, and the map is the real design.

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
AI-drafted.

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
calculator answers with no model. Avoid improvised questions.

## Honest limits to state if there is time

- Model replies are scripted; no answer shown is model output.
- No evidence model and no verifier are connected, so nothing is accepted.
- Routing and risk rules are keyword rules and miss cases.
- Handbook search finds similar text. It does not show that a passage answers.

## If something fails

| Failure | What to do |
|---|---|
| Handbook search is unavailable | Show the simple and arithmetic examples, which need no search. There is no fallback search; say so. |
| Home screen shows Disconnected | Check window 1 is still running, then press **Retry connection**. |
| Port already in use | An older copy is running. Close that PowerShell window and start again. |
| React interface will not start | Use the Streamlit fallback: `.\.venv\Scripts\streamlit.exe run app.py` and open http://localhost:8501. Its screens and labels differ from this script. |
| Anything else during recording | Use the backup recording and say it is a recording. |

Record a backup video after a successful rehearsal.

## Do not say

- "The model answered from the handbook."
- "The passages support the answer."
- "Verified", "accurate", "reliable", "safe", "faster" or "cheaper".
- "AI classifier" for the keyword rules.
- "High-risk requests are blocked" or "always caught".
- "Six graphs", "image support", or "an escalation from real logs".
- Any measurement without "development" or "diagnostic".

## Optional: image and audio (Streamlit)

Run `.\.venv\Scripts\streamlit.exe run app.py`, open the Playground and use
**Image (optional)**. Use a picture of printed, fictional text.

| Upload | Expected |
|---|---|
| A png or jpg with printed text | "Image content unverified", the text that was read, `RETURNED_UNVERIFIED` |
| An mp3 | `UNSUPPORTED_INPUT`: audio is not supported in this build |

> "Offline, Windows reads the printed text and no answer model is called. No
> image has been sent to a vision model."
