# NeuroRoute: rules for Claude Code

Source of truth: docs/NeuroRoute_Specification.pdf (v3.0,
2 Dec 2026). Never invent a requirement. Never silently drop
a mandatory requirement.

## Financial rules (strict)

- The total API budget is INR 0.
- Never enable billing.
- Never use a paid API, and never use a model that has no
  free tier.
- Never assume that a free quota is sufficient. If a quota is
  insufficient, stop and report the limitation honestly. Do
  not work around it.
- Live API calls are off by default
  (LIVE_CALLS_ENABLED = False in config.py).
- Only explicitly approved free-tier models may be called,
  using an allow-list in config.py.
- A daily call cap, set from the user's AI Studio rate-limit
  page, must stop all calls when it is reached.
- Calls are cache-first: every eligible live call is cached and
  replayed on a repeat. A call whose prompt or reply looks like it
  holds a credential is not eligible.
- A minimum request interval is enforced and logged
  separately from retries and escalations.
- Local tests use the fake LLM client only
  (tests/conftest.py).
- Make no Gemini call without the user's explicit go-ahead
  in the current session.

## Safety rules

- Never read, print, log or commit .env or any API key.
- Never install, upgrade or remove packages without the
  user's approval.
- Never download ML models without the user's approval.
- Reuse the existing .venv (Python 3.11.9). Never delete or
  recreate it.
- Never run git add, commit, push or remote commands unless
  the user explicitly instructs it.
- Never commit anything in data/test/ before the user has
  personally reviewed it.

## Human-only content (never generate)

- The user writes all test questions, test answer keys,
  audit labels and NLI pair labels.
- The user does all blind grading. Claude must not pre-grade
  these answers.
- Non-test handbook, training and risk-bank content may be
  drafted by Claude for the user's review. This assistance
  must be disclosed in the README.

## Evaluation integrity

- After 3 December, only evaluate.py --final may open
  data/test/.
- Never run evaluate.py --final before the frozen
  configuration and the final-eval tag exist.
- Never fabricate results. Every reported number must come
  from metrics.json. Unmeasured values stay [TO MEASURE].

## Approved project decisions (2 December 2026)

- The test set has 170 questions: 20 high-risk and 10
  lookalikes. Splits are 450/150/150/170. The seed is 2026.
- Use the Balanced profile only. Economy and Thorough are cut.
- Offline routing optimisation is deferred.
- The image route is a stretch goal after all mandatory
  functionality works.
- There are exactly seven Python modules: config, llm_client,
  data_prep, router, executor, evaluate and app.
- For the large model, try gemini-3.5-flash first and verify
  real account availability.
- Resolutions R1 to R13 are recorded in the README change log.
- kb/manifest.json is tracked. Generated ChromaDB files in kb/
  are ignored.
- Always open files as UTF-8, and use pathlib for paths.

## Working style

- The user is a beginner. Explain each step in plain language
  before doing it.
- Show exact commands and file contents, then wait for approval
  before making changes.
- Keep a log of every file Claude helped write, for the README
  AI-assistance disclosure.
