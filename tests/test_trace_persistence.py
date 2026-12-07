"""Stored execution events, trace metadata, outcome kinds and an
interrupted verifier re-ask.

TEST DOUBLES ONLY: the fake model backend, a fake retriever, a fake
evidence scorer and a fake clock, with temporary databases. Nothing here
measures answer quality."""
from __future__ import annotations

import dataclasses
import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest

import app
import config
import executor
import llm_client
from test_executor import GROUNDED, nli, setup, verdict  # noqa: F401
from test_executor_run import (FAST_Q, GROUNDED_Q, RISK_Q,  # noqa: F401
                               go, small_profile)
from test_react_lifecycle import comp, node, rows, run, synth  # noqa: F401
from test_trace_checks import NO_ANSWER, slow_replies

BLOCK = llm_client.LLMBlockedError("DAILY_CAP", "synthetic")


def stored(request_id):
    records, note = app.load_stored_traces(path=config.CALLS_DB_PATH)
    assert note is None
    return next(r["trace"] for r in records
                if r["trace"].request_id == request_id)


def fail_on(components, number, error):
    """The model call with this number (1 = first) raises instead."""
    real, seen = components.llm.call, []

    def call(*args, **kwargs):
        seen.append(1)
        if len(seen) == number:
            raise error
        return real(*args, **kwargs)

    components.llm.call = call


def check_sequence(events):
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    times = [e["t_ms"] for e in events]
    assert times == sorted(times)
    assert events[-1]["type"] == "execution_terminated"
    assert events[-1]["events_emitted"] == len(events)


# ------------------------------------------------------------- events
def test_stored_events_are_the_ones_a_watcher_received(setup):
    seen = []
    trace = go(setup(NO_ANSWER, GROUNDED), GROUNDED_Q, observer=seen.append)
    saved = stored(trace.request_id)
    assert saved.events == trace.events == seen
    check_sequence(saved.events)
    kinds = [e["type"] for e in saved.events]
    assert kinds[0] == "graph_composed" and "escalation_requested" in kinds


def test_a_watcher_hears_of_the_end_only_after_the_trace_is_saved(setup):
    rows_when_told = []

    def watch(event):
        if event["type"] == "execution_terminated":
            records, _ = app.load_stored_traces(path=config.CALLS_DB_PATH)
            rows_when_told.append(len(records))

    go(setup(GROUNDED), GROUNDED_Q, observer=watch)
    assert rows_when_told == [1]


def test_events_are_stored_without_a_watcher_and_without_a_thread(setup):
    before = threading.active_count()
    trace = go(setup(GROUNDED), GROUNDED_Q)
    assert threading.active_count() == before
    check_sequence(stored(trace.request_id).events)


def test_a_hostile_or_stuck_watcher_cannot_change_the_stored_events(
        setup, monkeypatch):
    monkeypatch.setattr(config, "OBSERVER_QUEUE_MAX", 2)
    monkeypatch.setattr(config, "OBSERVER_FLUSH_SECONDS", 0.2)
    release = threading.Event()

    def vandal(event):
        event.clear()
        release.wait(30)

    try:
        trace = go(setup(GROUNDED), GROUNDED_Q, observer=vandal)
    finally:
        release.set()
    events = stored(trace.request_id).events
    assert all(e["type"] for e in events)
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))


def test_stored_events_hold_no_question_answer_or_passage_text(setup):
    trace = go(setup(GROUNDED), GROUNDED_Q)
    text = json.dumps(stored(trace.request_id).events)
    for private in (GROUNDED_Q, "Visitors wear a badge", "ANSWER: Yes"):
        assert private not in text


def test_a_routing_error_stores_its_one_event(setup, monkeypatch):
    def broken(*_args, **_kwargs):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(executor.router, "route_with_explanation", broken)
    trace = go(setup(), FAST_Q)
    saved = stored(trace.request_id)
    assert [e["type"] for e in saved.events] == ["execution_terminated"]
    assert saved.totals["stop_kind"] == "error"


def test_baseline_runs_store_events_too(setup, configure):
    configure(BASELINE_MODE_ENABLED=True)
    trace = executor.run_baseline(config.Query("q", GROUNDED_Q),
                                  setup(GROUNDED), "grounded")
    saved = stored(trace.request_id)
    check_sequence(saved.events)
    assert saved.events[0]["type"] == "graph_composed"
    assert saved.started_at


# ------------------------------------------------------------ metadata
def test_a_trace_has_a_start_time_and_schema_version(setup):
    before = datetime.now(timezone.utc) - timedelta(seconds=1)
    trace = go(setup(GROUNDED), GROUNDED_Q)
    after = datetime.now(timezone.utc) + timedelta(seconds=1)
    saved = stored(trace.request_id)
    assert before <= datetime.fromisoformat(saved.started_at) <= after
    assert saved.started_at == trace.started_at
    assert saved.schema_version == config.TRACE_SCHEMA_VERSION == 2


def old_row(trace):
    """The JSON a version 1 trace would hold: none of the new keys."""
    data = json.loads(json.dumps(dataclasses.asdict(trace), default=str))
    for key in ("schema_version", "started_at", "events"):
        del data[key]
    del data["totals"]["stop_kind"]
    for record in data["node_runs"]:
        del record["failure_kind"]
    return data


def test_an_old_row_in_an_existing_database_stays_readable(setup):
    first = go(setup(GROUNDED), GROUNDED_Q)
    data = old_row(first)
    data["request_id"] = "old-row"
    with closing(sqlite3.connect(config.CALLS_DB_PATH)) as conn:
        conn.execute("INSERT INTO traces (request_id, timestamp, trace_json)"
                     " VALUES (?, ?, ?)", ("old-row", 0.0, json.dumps(data)))
        conn.commit()
    second = go(setup(GROUNDED), GROUNDED_Q)      # the same database

    old = stored("old-row")
    assert (old.schema_version, old.started_at, old.events) == (1, None, [])
    assert old.node_runs and all(r.failure_kind is None for r in old.node_runs)
    assert app.composition_out(old).runs
    detail = app.trace_detail({"key": "stored-old-row", "source": "stored",
                               "at": 0.0, "trace": old}, [])
    assert detail["status"] == first.status
    assert stored(second.request_id).schema_version == 2


# ------------------------------------------------------ outcome kinds
def failed_nodes(trace):
    return [(r.kind, r.failure_kind) for r in trace.node_runs
            if r.status == config.NODE_FAILED]


def outcome(trace):
    saved = stored(trace.request_id)
    assert failed_nodes(saved) == failed_nodes(trace)
    events = [(e["kind"], e["failure_kind"]) for e in saved.events
              if e["type"] == "node_failed"]
    assert events == failed_nodes(trace)
    assert saved.events[-1]["stop_kind"] == saved.totals["stop_kind"]
    return trace.status, trace.totals["stop_kind"], failed_nodes(trace)


def test_a_failed_check_is_a_check_failure_not_an_interruption(setup):
    trace = go(setup(NO_ANSWER, NO_ANSWER + " again", retriever=None), FAST_Q)
    assert outcome(trace) == (
        "RETURNED_UNVERIFIED", None,
        [("format_check", "check_failed"), ("format_check", "check_failed")])


def test_a_time_limit_is_a_limit(setup):
    now = [0.0]
    components = setup(GROUNDED, clock=lambda: now[0])
    slow_replies(components, now, 1)
    trace = go(components, GROUNDED_Q)
    assert outcome(trace) == ("RETURNED_UNVERIFIED", "limit",
                              [("nli_check", "limit")])
    assert "nli" not in trace.checks and trace.totals["failures"] == []


def test_a_planner_budget_stop_is_a_limit(setup, configure):
    small_profile(configure, max_calls=1)
    trace = go(setup(NO_ANSWER, retriever=None), FAST_Q)
    assert trace.totals["reason"] == "budget_calls"
    assert outcome(trace) == ("RETURNED_UNVERIFIED", "limit",
                              [("format_check", "check_failed")])


def test_a_safety_block_is_a_block(setup):
    components = setup()
    fail_on(components, 1, BLOCK)
    trace = go(components, FAST_Q)
    assert outcome(trace) == ("ERROR", "blocked", [("llm_small", "blocked")])
    assert trace.checks == {} and trace.totals["failures"] == []


@pytest.mark.parametrize("error,reason", [
    (RuntimeError("synthetic"), "internal_error:RuntimeError"),
    (llm_client.LLMError("synthetic"), "llm_error")])
def test_a_broken_call_is_an_error(setup, error, reason):
    components = setup()
    fail_on(components, 1, error)
    trace = go(components, FAST_Q)
    assert trace.totals["reason"] == reason
    assert outcome(trace) == ("ERROR", "error", [("llm_small", "error")])


def test_a_check_with_no_model_is_an_error_not_a_verdict(setup):
    trace = go(setup(GROUNDED, nli=None), GROUNDED_Q)
    assert ("nli_check", "error") in failed_nodes(trace)
    assert trace.checks["nli"].status == "fail"        # rule unchanged


def test_the_node_table_names_the_kind(setup):
    components = setup()
    fail_on(components, 1, BLOCK)
    table = app.run_rows(go(components, FAST_Q).node_runs)
    assert table[0]["status"] == "Failed"
    assert table[0]["failure kind"] == "blocked"


# ------------------------------------------ the interrupted re-ask
def stop_the_reask(components, how, now, configure):
    if how == "blocked":
        fail_on(components, 3, BLOCK)       # answer, review, RE-ASK
    elif how == "limit":
        slow_replies(components, now, 2)
    else:
        fail_on(components, 3, llm_client.LLMError("synthetic"))


@pytest.mark.parametrize("how", ["blocked", "limit", "error"])
@pytest.mark.parametrize("question", [GROUNDED_Q, RISK_Q])
def test_an_interrupted_reask_reads_as_attempted_not_completed(
        setup, configure, how, question):
    now = [0.0]
    components = setup(GROUNDED, "not json", clock=lambda: now[0])
    stop_the_reask(components, how, now, configure)
    trace = go(components, question)

    check = trace.checks["verifier"]
    assert check.status == "n/a"                       # no verdict invented
    assert check.reason.startswith("attempted, not completed")
    assert (check.detail["incomplete"], check.detail["reviews"],
            check.detail["stopped_by"]) == (True, 1, how)
    assert not [f for f in trace.totals["failures"]
                if f["check"] == "verifier"]
    assert trace.status != "ACCEPTED"
    if question == RISK_Q:
        assert trace.status == "HUMAN_REVIEW"
    assert ("verify", how) in failed_nodes(trace)
    assert stored(trace.request_id).checks["verifier"].reason == check.reason
    row = next(r for r in app.check_rows(trace) if r["check"] == "verifier")
    assert row["status"] == app.INCOMPLETE_BADGE


def test_a_verifier_stopped_before_any_reply_still_reads_not_run(setup):
    components = setup(GROUNDED)
    fail_on(components, 2, BLOCK)
    trace = go(components, GROUNDED_Q)
    assert trace.checks["verifier"].reason == "not run"
    assert "incomplete" not in trace.checks["verifier"].detail


def test_two_unreadable_replies_are_still_the_same_failure(setup):
    trace = go(setup(GROUNDED, "not json", "still not json"), GROUNDED_Q)
    check = trace.checks["verifier"]
    assert (check.status, check.detail["code"]) == ("fail", "unreadable")
    assert trace.totals["reason"] == "verifier_unreadable"
    assert ("verify", "check_failed") in failed_nodes(trace)


def test_a_reask_that_succeeds_is_unaffected(setup):
    trace = go(setup(GROUNDED, "not json", verdict()), GROUNDED_Q)
    assert trace.checks["verifier"].status == "pass"
    assert "incomplete" not in trace.checks["verifier"].detail


# ------------------------------------------------------ browser labels
@pytest.mark.parametrize("kind", ["limit", "blocked", "error"])
def test_the_browser_does_not_call_an_interruption_a_failure(node, kind):
    got = rows(node, synth(composition=comp([
        run("nli_check", "failed", error="stopped", failure_kind=kind),
        run("verify", "failed", error="stopped", failure_kind=kind)]),
        checks=[{"name": "verifier", "status": "n/a",
                 "reason": "attempted, not completed: x"}]))
    for row in (got["nli"], got["verify"]):
        assert row["disposition"] == "unavailable"
        assert row["value"] == "Not completed"
    assert got["verify"]["detail"] == "attempted, not completed: x"


def test_the_browser_still_calls_a_verdict_a_failure(node):
    got = rows(node, synth(composition=comp([
        run("verify", "failed", failure_kind="check_failed")]),
        checks=[{"name": "verifier", "status": "fail", "reason": "no"}]))
    assert got["verify"]["disposition"] == "failed"
