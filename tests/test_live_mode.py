"""Live mode of app.py, with a FAKE model backend. The network is blocked
by conftest.py, databases are temporary and .env is never loaded."""
from __future__ import annotations

import json
import sqlite3
import sys
from contextlib import closing

import dotenv
import pytest

import app
import config
import data_prep
import executor
import llm_client
from test_app import fake_index, fake_search, this_computer_only  # noqa: F401

SIMPLE, SUMS, HANDBOOK, RISKY = (s.question for s in app.SCENARIOS.values())
SMALL = "fake-small"
LEAVE = "ANSWER: 21 days\nSTATEMENT: Annual leave is 21 days a year."
SCRIPTED = {reply for s in app.SCENARIOS.values() for reply in s.replies}


@pytest.fixture(autouse=True)
def live_process(configure, sandbox, fake_backend, fake_clock, monkeypatch):
    """What start_live_session() would change is restored after each test,
    and the demo allow-list names the fake model."""
    for name in ("LIVE_CALLS_ENABLED", "APPROVED_LIVE_MODELS",
                 "DAILY_CALL_CAP"):
        monkeypatch.setattr(config, name, getattr(config, name))
    monkeypatch.setattr(config, "THINKING_LEVEL", None, raising=False)
    monkeypatch.delattr(config, "THINKING_LEVEL")
    configure(LIVE_DEMO_MODELS=frozenset({SMALL}))
    fake_backend.default = LEAVE
    # A script must never be touched in live mode.
    monkeypatch.setattr(app, "ScriptedModel", None)


@pytest.fixture
def started():
    executor.start_live_session()


def ask(question):
    return app.run_live(question, app.load_retriever())


def attempts():
    return llm_client.LLMClient().attempts_today()


# ------------------------------------------------------- the settings
def test_demo_settings_are_narrow(monkeypatch):
    monkeypatch.undo()                       # the real config.py values
    assert config.LIVE_DEMO_MODELS == frozenset(
        {"gemini-3.1-flash-lite", "gemini-4-hydrogen"})
    assert config.LIVE_DEMO_ATTEMPT_LIMITS == {"small": 3, "large": 2}
    assert config.LIVE_DEMO_ATTEMPT_TOTAL == 5
    assert config.LIVE_ATTEMPT_LIMITS is None
    assert config.LIVE_DEMO_DAILY_CAP == 10
    assert config.LIVE_CALLS_ENABLED is False
    assert config.APPROVED_LIVE_MODELS == frozenset()
    assert config.DAILY_CALL_CAP is None


def test_start_live_session_uses_the_demo_settings(started):
    assert config.LIVE_CALLS_ENABLED is True
    assert config.APPROVED_LIVE_MODELS == frozenset({SMALL})
    assert config.DAILY_CALL_CAP == 10
    assert config.THINKING_LEVEL == "minimal"


# ------------------------------------------------------------ startup
@pytest.fixture
def startup(monkeypatch, this_computer_only):
    """Start the real screen and record .env loads and clients made."""
    seen = {"env": [], "clients": 0}
    monkeypatch.setattr(dotenv, "load_dotenv",
                        lambda *a, **k: seen["env"].append(a))
    real_init = llm_client.LLMClient.__init__

    def init(self):
        seen["clients"] += 1
        real_init(self)

    monkeypatch.setattr(llm_client.LLMClient, "__init__", init)

    def start(*flags):
        from streamlit.testing.v1 import AppTest

        monkeypatch.setattr(sys, "argv", ["app.py", *flags])
        return AppTest.from_file(app.__file__, default_timeout=60).run()

    return start, seen


def test_normal_start_and_run_make_no_call(startup, fake_backend):
    start, seen = startup
    page = start()
    page.selectbox[0].select_index(2).run()
    page.button[0].click().run()
    assert not page.exception
    assert "OFFLINE DEMONSTRATION" in page.warning[0].value
    assert any(s.value == "Scripted answer (not verified)"
               for s in page.subheader)
    assert (seen["env"], seen["clients"], fake_backend.count) == ([], 0, 0)
    assert config.LIVE_CALLS_ENABLED is False
    assert config.DAILY_CALL_CAP is None


def test_live_start_makes_no_call_until_run(startup, fake_backend):
    start, seen = startup
    page = start("--live")
    page.selectbox[0].select_index(2).run()
    page.text_area[0].input(HANDBOOK).run()
    assert not page.exception
    assert "LIVE MODE" in page.warning[0].value
    assert config.LIVE_CALLS_ENABLED is True
    assert seen["env"] and seen["env"][0][0] == config.PROJECT_ROOT / ".env"
    assert (seen["clients"], fake_backend.count) == (0, 0)

    page.button[0].click().run()
    assert not page.exception
    assert fake_backend.count == 1
    labels = [s.value for s in page.subheader]
    assert "Gemini answer: new API reply (NOT verified)" in labels

    page.button[0].click().run()
    assert fake_backend.count == 1
    labels = [s.value for s in page.subheader]
    assert ("Gemini answer: replayed from local cache, no new call "
            "(NOT verified)") in labels


# ------------------------------------------------- answers and labels
def test_new_and_cached_replies_are_labelled(started, fake_backend):
    first, passages, problem = ask(HANDBOOK)
    again, _, _ = ask(HANDBOOK)
    assert passages and problem is None
    assert first.status == again.status == "RETURNED_UNVERIFIED"
    assert first.answer == again.answer == "21 days"
    assert (fake_backend.count, attempts()) == (1, 1)
    assert first.totals["trace_saved"] is True
    new = app.answer_label(first, live=True)
    cached = app.answer_label(again, live=True)
    scripted = app.answer_label(first, live=False)
    assert "new API reply" in new and "cache" not in new
    assert "replayed from local cache" in cached
    assert scripted == "Scripted answer (not verified)"
    assert len({new, cached, scripted}) == 3


@pytest.mark.parametrize("question,status", [
    (SUMS, "ERROR"), (RISKY, "HUMAN_REVIEW")])
def test_large_model_is_never_called(started, fake_backend, question,
                                     status):
    trace, _, problem = ask(question)
    assert (trace.status, trace.answer) == (status, None)
    assert problem == "This step needs a model that is not approved."
    assert (fake_backend.count, attempts()) == (0, 0)


# -------------------------------------------------------------- errors
def transient(text):
    return [llm_client.TransientLLMError(text)] * 2   # first + retry


@pytest.mark.parametrize("script,message", [
    ([llm_client.LLMError("Gemini HTTP 400")], "(HTTP 400)"),
    ([llm_client.LLMError("Gemini HTTP 401")], "API key. (HTTP 401)"),
    ([llm_client.LLMError("Gemini HTTP 403")], "(HTTP 403)"),
    ([llm_client.LLMError("Gemini HTTP 404")], "(HTTP 404)"),
    ([llm_client.TransientLLMError("Gemini HTTP 429")],
     "quota reached. (HTTP 429)"),
    (transient("Gemini HTTP 503"), "server error. (HTTP 503)"),
    (transient("Gemini request exceeded its time limit"), "in time"),
    (transient("Gemini network error ConnectError"), "network"),
    ([llm_client.LLMError("GEMINI_API_KEY is not set.")], "No API key"),
    ([llm_client.LLMError("Gemini reply had no text.")], "empty"),
    ([llm_client.LLMError("Gemini reply not complete: SAFETY")], "cut off"),
    ([ValueError("SECRET-BODY")], "The model call failed."),
])
def test_errors_are_shown_and_never_replaced(started, fake_backend,
                                             configure, script, message):
    configure(RETRY_DELAYS_S=(0,))           # one retry, within budgets
    fake_backend.script = list(script)
    trace, _, problem = ask(HANDBOOK)
    assert trace.answer is None and trace.status == "ERROR"
    assert message in problem
    assert "SECRET-BODY" not in problem + str(trace.totals)
    assert not SCRIPTED & {trace.answer, trace.statement}


def test_the_screen_shows_the_error_and_no_scripted_answer(
        startup, fake_backend):
    start, _ = startup
    fake_backend.script = [llm_client.LLMError("Gemini HTTP 401")]
    page = start("--live")
    page.selectbox[0].select_index(2).run()
    page.button[0].click().run()
    assert not page.exception
    assert any("HTTP 401" in e.value for e in page.error)
    assert any("Nothing scripted" in i.value for i in page.info)
    assert not any("answer" in s.value.lower() for s in page.subheader)
    assert not page.code


# ----------------------------------------------------------- the cap
def test_daily_cap_stops_further_calls(configure, fake_backend):
    # the daily cap alone: lift the tighter experiment limit
    configure(LIVE_DEMO_DAILY_CAP=10, LIVE_DEMO_ATTEMPT_TOTAL=None,
              LIVE_DEMO_ATTEMPT_LIMITS={"small": 99})
    executor.start_live_session()
    fake_backend.default = "ANSWER: Paris"
    for number in range(10):
        trace, _, problem = ask(f"What is the capital of country {number}?")
        assert (problem, trace.answer) == (None, "Paris")
    trace, _, problem = ask("What is the capital of country eleven?")
    assert (trace.status, trace.answer) == ("ERROR", None)
    assert trace.totals["reason"] == "llm_blocked:CAP_REACHED"
    assert problem == "The daily call cap is reached."
    assert (fake_backend.count, attempts()) == (10, 10)
    cached, _, problem = ask("What is the capital of country 0?")
    assert (cached.answer, problem) == ("Paris", None)    # replay is free
    assert fake_backend.count == 10


def test_without_a_cap_nothing_is_sent(configure, fake_backend):
    configure(LIVE_DEMO_DAILY_CAP=None)
    executor.start_live_session()
    trace, _, problem = ask(SIMPLE)
    assert trace.status == "ERROR"
    assert problem == "The daily call cap is not set."
    assert fake_backend.count == 0


def test_run_live_without_the_live_switch_sends_nothing(fake_backend):
    trace, _, problem = ask(SIMPLE)
    assert (trace.status, trace.answer) == ("ERROR", None)
    assert problem == "Live calls are switched off."
    assert fake_backend.count == 0


# ------------------------------------------- counts against the backend
NOT_FOUND = "ANSWER: NOT_FOUND\nSTATEMENT: Not found."


def counts(trace):
    return tuple(trace.totals[k] for k in
                 ("api_calls", "cached_calls", "attempts", "retries"))


@pytest.mark.parametrize("script,sent,expected,rewrites", [
    ([LEAVE], 1, (1, 0, 1, 0), 0),
    ([llm_client.TransientLLMError("Gemini HTTP 503"), LEAVE],
     2, (1, 0, 2, 1), 0),
    (transient("Gemini HTTP 503"), 2, (0, 0, 2, 1), 0),
    ([llm_client.TransientLLMError("Gemini HTTP 429")], 1, (0, 0, 1, 0), 0),
    ([llm_client.LLMError("Gemini HTTP 401")], 1, (0, 0, 1, 0), 0),
    ([NOT_FOUND, "annual leave", LEAVE], 3, (3, 0, 3, 0), 1),
])
def test_counts_match_what_the_backend_received(
        started, fake_backend, configure, script, sent, expected, rewrites):
    configure(RETRY_DELAYS_S=(0,))
    fake_backend.script = list(script)
    trace, _, _ = ask(HANDBOOK)
    assert fake_backend.count == sent == trace.totals["attempts"] == attempts()
    assert counts(trace) == expected
    assert f"rewrites among these replies: {rewrites}." in app.live_counts(
        trace)


def test_cache_hits_are_not_counted_as_sends(started, fake_backend):
    fake_backend.script = [NOT_FOUND, "annual leave", LEAVE]
    ask(HANDBOOK)
    again, _, _ = ask(HANDBOOK)
    assert fake_backend.count == 3                 # nothing new was sent
    assert counts(again) == (0, 3, 0, 0)
    stages = dict(app.flow_stages(again, live=True))
    assert "Gemini replies: 3" in stages["Execution"]      # rewrite too


def test_a_missing_count_is_not_shown_as_zero(started):
    trace, _, _ = ask(HANDBOOK)
    for key in ("api_calls", "cached_calls", "attempts", "retries"):
        del trace.totals[key]
    text = app.live_counts(trace)
    assert text.count("not recorded") == 4
    assert "New API replies: 0" not in text and "Cache hits: 0" not in text


def test_the_screen_shows_the_counts(startup, fake_backend):
    start, _ = startup
    fake_backend.script = [NOT_FOUND, "annual leave", LEAVE]
    page = start("--live")
    page.selectbox[0].select_index(2).run()
    page.button[0].click().run()
    assert fake_backend.count == 3
    assert any("New API replies: 3. Cache hits: 0. Query rewrites among "
               "these replies: 1. API attempts counted towards the daily "
               "cap: 3, of which retries: 0" in c.value for c in page.caption)


# --------------------------------------------- an answer, then a failure
BAD_SUM = "<calc>2+2</calc> = 5\nANSWER: 5"


class AnswersThenFails:
    """First call returns a wrong sum; the next one raises."""

    def __init__(self, later):
        self.calls, self.later = 0, later

    def call(self, model_key, prompt, **_kwargs):
        self.calls += 1
        if self.calls == 1:
            return BAD_SUM, config.Step(node="llm", model=SMALL)
        raise self.later


@pytest.mark.parametrize("later,status", [
    (llm_client.LLMError("Gemini HTTP 401"), "ERROR"),
    (llm_client.LLMBudgetError("budget_time"), "RETURNED_UNVERIFIED"),
    (llm_client.LLMBudgetError("budget_calls"), "RETURNED_UNVERIFIED"),
])
def test_an_answer_kept_after_a_failure_is_marked(later, status):
    llm = executor.LiveLLM(inner=AnswersThenFails(later))
    trace, _, problem = app.run_live(SIMPLE, app.load_retriever(), llm)
    assert (trace.status, trace.answer, llm.inner.calls) == (status, "5", 2)
    assert problem and app.stopped_early(trace, problem)
    label = app.answer_label(trace, True, problem)
    assert label.startswith("EARLIER Gemini answer")
    assert "later step FAILED" in label
    # Even without the message, the trace alone marks it.
    assert app.answer_label(trace, True).startswith("EARLIER")
    assert "attempts" not in trace.totals          # this fake has no log
    assert "daily cap: not recorded" in app.live_counts(trace)


@pytest.mark.parametrize("later,words", [
    (llm_client.LLMBlockedError("MODEL_NOT_ALLOWED", "x"), "not approved"),
    (llm_client.LLMError("Gemini HTTP 401"), "HTTP 401"),
    (llm_client.LLMBudgetError("budget_time"), "time or call limit"),
])
def test_the_screen_marks_an_earlier_answer(startup, fake_backend,
                                            monkeypatch, later, words):
    start, _ = startup
    fake_backend.default = BAD_SUM
    real_call, made = llm_client.LLMClient.call, []

    def call(self, *args, **kwargs):
        made.append(1)
        if len(made) > 1:                    # the step after the answer
            raise later
        return real_call(self, *args, **kwargs)

    monkeypatch.setattr(llm_client.LLMClient, "call", call)
    page = start("--live")
    page.selectbox[0].select_index(0).run()
    page.button[0].click().run()
    assert not page.exception and fake_backend.count == 1
    labels = [s.value for s in page.subheader]
    assert ("EARLIER Gemini answer, kept after a later step FAILED: new API "
            "reply (NOT verified)") in labels
    assert not any(x.startswith("Gemini answer") for x in labels)
    errors = " | ".join(e.value for e in page.error)
    assert "NOT the result of a successful request" in errors
    assert words in errors
    assert "Checks not passed by this answer: calculator" in errors
    assert not page.success


def test_a_latest_answer_that_fails_a_check_is_flagged(startup, fake_backend):
    """No step fails here: escalation just runs out. The answer is the
    latest one, so it is not called earlier, but its failure is shown."""
    start, _ = startup
    fake_backend.default = BAD_SUM
    page = start("--live")
    page.selectbox[0].select_index(0).run()
    page.button[0].click().run()
    assert not page.exception and fake_backend.count == 2
    errors = " | ".join(e.value for e in page.error)
    assert "Checks not passed by this answer: calculator" in errors
    assert "successful request" not in errors and not page.success


def test_a_completed_request_is_not_marked(started):
    trace, _, problem = ask(HANDBOOK)
    assert not app.stopped_early(trace, problem)
    assert app.answer_label(trace, True, problem).startswith("Gemini answer")


# ------------------------------------------------------ the saved trace
def saved_traces():
    with closing(sqlite3.connect(config.CALLS_DB_PATH)) as conn:
        rows = conn.execute(
            "SELECT request_id, trace_json FROM traces").fetchall()
    return [(request_id, json.loads(text)) for request_id, text in rows]


@pytest.mark.parametrize("script,sends,retries", [
    ([LEAVE], 1, 0),
    ([llm_client.TransientLLMError("Gemini HTTP 503"), LEAVE], 2, 1),
    (transient("Gemini HTTP 503"), 2, 1),
    ([llm_client.TransientLLMError("Gemini HTTP 429")], 1, 0),
    ([llm_client.LLMError("Gemini HTTP 401")], 1, 0),
    ([NOT_FOUND, "annual leave", LEAVE], 3, 0),
])
def test_the_saved_trace_has_the_attempt_counts(
        started, fake_backend, configure, script, sends, retries):
    configure(RETRY_DELAYS_S=(0,))
    fake_backend.script = list(script)
    trace, _, _ = ask(HANDBOOK)
    (request_id, saved), = saved_traces()          # exactly one record
    assert request_id == trace.request_id
    assert fake_backend.count == sends
    assert (saved["totals"]["attempts"],
            saved["totals"]["retries"]) == (sends, retries)
    for key in ("attempts", "retries", "api_calls", "cached_calls"):
        assert saved["totals"][key] == trace.totals[key]


def test_each_request_saves_only_its_own_counts(started, fake_backend):
    first, _, _ = ask(HANDBOOK)
    again, _, _ = ask(HANDBOOK)                    # from the cache
    saved = dict(saved_traces())
    assert len(saved) == 2 and fake_backend.count == 1
    assert saved[first.request_id]["totals"]["attempts"] == 1
    assert saved[again.request_id]["totals"]["attempts"] == 0
    assert saved[again.request_id]["totals"]["cached_calls"] == 1


def test_an_unreadable_attempt_log_is_unknown_not_zero(
        started, monkeypatch):
    def broken(self):
        raise sqlite3.OperationalError("locked")

    monkeypatch.setattr(llm_client.LLMClient, "attempt_log", broken)
    llm = executor.LiveLLM()
    trace = config.Trace(request_id="x", query=config.Query("x", SIMPLE))
    executor._count_attempts(trace, llm)
    assert "attempts" not in trace.totals and "retries" not in trace.totals


# -------------------------------------- search fails after an answer
NO_STATEMENT = "ANSWER: 21 days"       # fails the format check: try again


@pytest.fixture
def search_fails_second_time(monkeypatch):
    real_search, searches = data_prep.HandbookRetriever.__call__, []

    def search(self, query, k):
        searches.append(query)
        if len(searches) > 1:
            raise RuntimeError("SECRET-DETAIL")
        return real_search(self, query, k)

    monkeypatch.setattr(data_prep.HandbookRetriever, "__call__", search)
    return searches


def test_search_failure_after_an_answer_is_not_a_success(
        started, fake_backend, search_fails_second_time):
    fake_backend.default = NO_STATEMENT
    trace, passages, problem = ask(HANDBOOK)
    assert len(search_fails_second_time) == 2 and fake_backend.count == 1
    assert (trace.status, trace.answer) == ("ERROR", "21 days")
    assert trace.totals["reason"] == "retrieval_failed: RuntimeError"
    assert problem is None and app.stopped_early(trace, problem)
    assert app.answer_label(trace, True, problem).startswith("EARLIER")
    assert passages                         # those of the first search
    (_, saved), = saved_traces()
    assert (saved["status"], saved["totals"]["attempts"]) == ("ERROR", 1)
    assert "SECRET-DETAIL" not in json.dumps(saved)


def test_the_screen_shows_the_search_failure(
        startup, fake_backend, search_fails_second_time):
    start, _ = startup
    fake_backend.default = NO_STATEMENT
    page = start("--live")
    page.selectbox[0].select_index(2).run()
    page.button[0].click().run()
    assert not page.exception and fake_backend.count == 1
    labels = [s.value for s in page.subheader]
    assert "Result: ERROR" in labels
    assert ("EARLIER Gemini answer, kept after a later step FAILED: new API "
            "reply (NOT verified)") in labels
    assert not any(x.startswith("Gemini answer") for x in labels)
    errors = " | ".join(e.value for e in page.error)
    assert "NOT the result of a successful request" in errors
    assert "retrieval_failed: RuntimeError" in errors
    assert "SECRET-DETAIL" not in errors and not page.success


def test_the_screen_details_label_new_then_cached(startup, fake_backend):
    from test_trace_view import shown

    start, _ = startup
    page = start("--live")
    page.selectbox[0].select_index(0).run()
    page.button[0].click().run()
    assert not page.exception
    first = shown(page)
    assert "New API reply" in first and "Live (Gemini)" in first
    page.button[0].click().run()
    assert fake_backend.count == 1
    assert "Cache replay (no new call)" in shown(page)
