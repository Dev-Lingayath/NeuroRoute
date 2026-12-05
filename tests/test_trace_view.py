"""How the Streamlit page presents what a trace already holds.

Synthetic only: scripted or fake models, fake embeddings, no network.
Live-mode page tests belong in test_live_mode.py, which keeps them away
from the real settings and log files."""
from __future__ import annotations

import pytest

import app
import config
import executor
import llm_client
from test_app import (FOUR, ONE, THREE, TWO, fake_index,  # noqa: F401
                      fake_search, run, this_computer_only)


@pytest.fixture(autouse=True)
def _never_the_real_files(sandbox):
    """Temporary databases for every test here."""


def shown(page) -> str:
    """The text of the page's headings, notes, tables and metrics."""
    parts = [e.value for kind in (page.subheader, page.caption, page.error,
                                  page.markdown, page.info) for e in kind]
    parts += [e.value.to_string() for kind in (page.table, page.dataframe)
              for e in kind]
    parts += [f"{m.label}={m.value}" for m in page.metric]
    return "\n".join(parts).replace("\\", "")          # table escapes


def offline_page(index):
    from streamlit.testing.v1 import AppTest

    page = AppTest.from_file(app.__file__, default_timeout=60).run()
    page.selectbox[0].select_index(index).run()
    page.button[0].click().run()
    assert not page.exception
    return page


# ------------------------------------------------------- missing values
def test_missing_values_are_not_shown_as_zero():
    trace = config.Trace(request_id="r", query=None)
    trace.steps = [config.Step(node="route"),
                   config.Step(node="llm", model="m")]
    overview = app.overview_rows(trace, live=True)
    for key in ("Status", "Selected graph", "Final graph", "Reasoning",
                "Risk", "Total time"):
        assert overview[key] == app.NOT_RECORDED
    usage = app.usage_rows(trace, live=True)
    assert set(usage.values()) == {app.NOT_RECORDED}
    route, reply = app.step_details(trace, live=True)
    assert route["duration"] == app.NOT_RECORDED
    for key in ("duration", "tokens in", "tokens out", "thinking",
                "shadow cost"):
        assert reply[key] == app.NOT_RECORDED
    assert app.routing_rows(trace) == [] and app.retrieval_rows(trace) == []


def test_a_recorded_zero_count_stays_zero():
    trace = config.Trace(request_id="r", query=None)
    trace.totals = {"api_calls": 0, "cached_calls": 0, "attempts": 0,
                    "retries": 0}
    usage = app.usage_rows(trace, live=True)
    assert usage["New API replies"] == usage["Retries"] == "0"


def test_partly_reported_tokens_are_marked():
    trace = config.Trace(request_id="r", query=None)
    trace.steps = [config.Step(node="llm", model="m", tokens_in=12),
                   config.Step(node="llm", model="m")]
    assert app.usage_rows(trace, live=True)["Input tokens"] == (
        "12 (some replies not recorded)")


# ---------------------------------------------------------------- cache
def test_a_cached_reply_is_not_called_new():
    trace = config.Trace(request_id="r", query=None)
    trace.steps = [config.Step(node="llm", model="m", cached=True, ms=812.0,
                               tokens_in=5, tokens_out=2, shadow_usd=0.1)]
    row = app.step_details(trace, live=True)[0]
    assert row["source"] == "Cache replay (no new call)"
    assert "original call, not this request" in row["duration"]


# -------------------------------------------------------------- offline
def test_scripted_replies_are_not_presented_as_api_use():
    trace, _ = run(TWO)
    assert trace.totals["api_calls"] == 2          # the engine's counter
    usage = app.usage_rows(trace)
    assert usage["Scripted replies"] == "2"
    for key in ("New API replies", "Cache hits", "API attempts", "Retries",
                "Input tokens", "Shadow cost (estimate)"):
        assert usage[key] == app.NOT_APPLICABLE
    sources = {r["source"] for r in app.step_details(trace)}
    assert sources == {"No model reply", "Scripted (no real model)"}


def test_offline_page_for_a_normal_request(this_computer_only):
    text = shown(offline_page(0))
    for part in ("Result: RETURNED_UNVERIFIED", "Recorded execution steps",
                 "Offline", "Scripted replies=1", "No retrieval step was "
                 "recorded", "No escalation was recorded"):
        assert part in text, part
    assert "timeline" not in text.replace("Not a complete timeline", "")
    assert "New API reply" not in text and "verified)" in text


# --------------------------------------------------------------- checks
def test_failed_and_passed_checks_look_different():
    trace, _ = run(THREE)
    rows = {r["check"]: r["status"] for r in app.check_rows(trace)}
    assert "red-badge" in rows["nli"] and "Failed" in rows["nli"]
    assert "green-badge" in rows["format"] and "Passed" in rows["format"]
    assert "gray-badge" in rows["calculator"]


def test_model_text_in_a_reason_stays_plain_text():
    trace = config.Trace(request_id="r", query=None)
    trace.checks = {"x": config.CheckResult(
        "x", "fail", "![a](http://evil.example/p.png)")}
    assert "![a](" not in app.check_rows(trace)[0]["why"]


# ----------------------------------------------- escalation and retrieval
def test_escalation_summary_shows_only_what_was_recorded(this_computer_only):
    trace, _ = run(TWO)
    rows = app.escalation_rows(trace)
    assert len(rows) == len(trace.escalations) == 1
    assert rows[0]["action"] == "reask_with_calculator_results"
    assert "calculator: fail" in rows[0]["checks before"]
    assert set(rows[0]) == {"n", "reason code", "action", "checks before"}
    assert "This is a summary" in shown(offline_page(1))


def test_retrieval_rows_come_from_the_step():
    trace, passages = run(THREE)
    row = app.retrieval_rows(trace)[-1]
    step = [s for s in trace.steps if s.node == "retrieve"][-1]
    assert row["passage IDs"] == ", ".join(step.detail["ids"])
    assert row["top-k"] == str(step.detail["top_k"])
    assert "title" not in row and "source" not in row


# --------------------------------------------- unverified and failed runs
def test_no_unaccepted_status_is_labelled_verified():
    for status, (words, colour) in app.VERIFICATION.items():
        if status != "ACCEPTED":
            assert colour != "green" and "accepted" not in words.lower()


def test_high_risk_page_says_not_verified(this_computer_only):
    page = offline_page(3)
    assert any("Human review: not verified" in m.value for m in page.markdown)
    assert not page.success


class AnswersThenBlocked:
    provenance = {"name": "x"}

    def __init__(self):
        self.calls = 0

    def call(self, model_key, prompt, **_kwargs):
        self.calls += 1
        if self.calls > 1:
            raise llm_client.LLMBlockedError("MODEL_NOT_ALLOWED", "x")
        return "<calc>2+2</calc> = 5\nANSWER: 5", config.Step(
            node="llm", model="simulated-small")


def test_an_earlier_answer_is_marked_offline_too(
        this_computer_only, monkeypatch):
    from streamlit.testing.v1 import AppTest

    def script(path):
        import streamlit as st

        import app as page_app
        import config as settings
        import executor as engine
        from test_trace_view import AnswersThenBlocked as Model

        trace = engine.run(
            settings.Query("q", "What colour is it?"),
            engine.Components(llm=Model()))
        page_app.show_result(st, trace, [])

    page = AppTest.from_function(script, args=("",),
                                 default_timeout=60).run()
    assert not page.exception
    assert page.subheader[0].value == "Result: ERROR"
    errors = " | ".join(e.value for e in page.error)
    assert "NOT the result of a successful request" in errors
    assert "may belong to an earlier attempt" in shown(page)
    assert not page.success
