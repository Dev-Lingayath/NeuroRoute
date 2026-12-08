"""Checks survive an interrupted attempt, and failure records name the
attempt they happened in.

TEST DOUBLES ONLY: the fake model backend, a fake retriever, a fake
evidence scorer and a fake clock. Nothing here measures answer quality."""
from __future__ import annotations

import pytest

import app
import config
import executor
import llm_client
from test_executor import (GROUNDED, PLAIN, Retriever, nli,  # noqa: F401
                           nli_sequence, setup, verdict)
from test_executor_run import (FAST_Q, GREASON_Q, GROUNDED_Q,  # noqa: F401
                               actions, go, reliable)

NO_ANSWER = "no answer line here"
NO_ANSWER_AGAIN = "still no answer line"


def slow_replies(components, now, *slow):
    """The fake clock jumps past every time limit once the model reply with
    one of these numbers (1 = first) has arrived."""
    real, seen = components.llm.call, []

    def call(*args, **kwargs):
        out = real(*args, **kwargs)
        seen.append(1)
        if len(seen) in slow:
            now[0] += 10_000
        return out

    components.llm.call = call


def statuses(trace):
    return {name: check.status for name, check in trace.checks.items()}


def failed(trace):
    return [(f["attempt"], f["check"], f["code"])
            for f in trace.totals["failures"]]


# ------------------------------------------ the reproduced defect
def test_a_failed_check_survives_a_time_limit_at_the_evidence_check(setup):
    now = [0.0]
    components = setup(NO_ANSWER, clock=lambda: now[0])
    slow_replies(components, now, 1)
    trace = go(components, GROUNDED_Q)

    assert (trace.status, trace.totals["reason"]) == (
        "RETURNED_UNVERIFIED", "budget_time")
    assert actions(trace) == []
    # What ran is kept; the evidence check and the verifier never ran.
    assert statuses(trace) == {"format": "fail", "calculator": "n/a"}
    assert trace.checks["format"].detail["code"] == "missing_answer"
    assert trace.totals["failures"] == [
        {"graph": "grounded", "check": "format", "code": "missing_answer",
         "reason": trace.checks["format"].reason, "attempt": 1}]

    # The API reply and the stored row show the same.
    reply = app.build_response(trace, [], False)
    assert [(c["name"], c["status"]) for c in reply.checks] == [
        ("format", "fail"), ("calculator", "n/a")]
    assert "Checks not passed: format" in reply.warnings
    records, note = app.load_stored_traces(path=config.CALLS_DB_PATH)
    assert note is None
    assert statuses(records[0]["trace"]) == statuses(trace)
    assert failed(records[0]["trace"]) == [(1, "format", "missing_answer")]


def test_a_failed_check_survives_the_step_limit(setup, configure):
    configure(MAX_EXECUTION_STEPS=3)        # route, search, reply
    trace = go(setup(NO_ANSWER), GROUNDED_Q)
    assert (trace.status, trace.totals["reason"]) == (
        "RETURNED_UNVERIFIED", "budget_steps")
    assert statuses(trace) == {"format": "fail", "calculator": "n/a"}
    assert failed(trace) == [(1, "format", "missing_answer")]


# ------------------------------------------ a later component error
@pytest.mark.parametrize("reply,format_status,expected", [
    (GROUNDED, "pass", []),
    (NO_ANSWER, "fail", [(1, "format", "missing_answer")])])
def test_completed_checks_survive_a_later_exception(
        setup, monkeypatch, reply, format_status, expected):
    def broken(*_args):
        raise RuntimeError("synthetic")

    monkeypatch.setattr(executor, "check_nli", broken)
    trace = go(setup(reply), GROUNDED_Q)
    assert (trace.status, trace.totals["reason"]) == (
        "ERROR", "internal_error:RuntimeError")
    assert statuses(trace) == {"format": format_status, "calculator": "n/a"}
    assert failed(trace) == expected


def test_checks_survive_a_failing_verifier(setup):
    class Broken:
        kind, uses_model_call = "simulated", False
        provenance = {"name": "broken-verifier"}

        def review(self, prompt, call):
            raise executor.ComponentError("verifier_failed")

    trace = go(setup(GROUNDED, verifier=Broken()), GROUNDED_Q)
    assert (trace.status, trace.totals["reason"]) == (
        "ERROR", "verifier_failed")
    assert trace.checks["format"].status == "pass"
    assert trace.checks["nli"].status == "pass"
    assert trace.checks["verifier"].status == "n/a"     # no result, no fail
    assert trace.totals["failures"] == []


# ------------------------------------------ nothing is invented
def test_a_check_that_never_ran_is_not_recorded(setup):
    blocked = llm_client.LLMBlockedError("LIVE_DISABLED", "synthetic")

    class Blocked:
        def call(self, *_args, **_kwargs):
            raise blocked

    components = setup()
    components.llm = Blocked()
    trace = go(components, FAST_Q)
    assert (trace.status, trace.totals["reason"]) == (
        "ERROR", "llm_blocked:LIVE_DISABLED")
    assert trace.checks == {} and trace.totals["failures"] == []


def test_a_block_in_a_later_attempt_keeps_the_earlier_results(setup):
    components = setup(NO_ANSWER, retriever=None)
    real, seen = components.llm.call, []

    def second_is_blocked(*args, **kwargs):
        seen.append(1)
        if len(seen) == 2:
            raise llm_client.LLMBlockedError("DAILY_CAP", "synthetic")
        return real(*args, **kwargs)

    components.llm.call = second_is_blocked
    trace = go(components, FAST_Q)
    assert trace.totals["reason"] == "llm_blocked:DAILY_CAP"
    assert actions(trace) == ["reask_strict_format"]
    assert trace.checks["format"].status == "fail"
    assert failed(trace) == [(1, "format", "missing_answer")]


# ------------------------------------------ which attempt
def test_failures_from_two_attempts_stay_apart(setup):
    trace = go(setup(NO_ANSWER, NO_ANSWER_AGAIN, retriever=None), FAST_Q)
    assert trace.status == "RETURNED_UNVERIFIED"
    assert actions(trace) == ["reask_strict_format"]
    assert failed(trace) == [(1, "format", "missing_answer"),
                             (2, "format", "missing_answer")]
    assert [r.attempt for r in trace.node_runs
            if r.kind == "format_check" and r.status == config.NODE_FAILED
            ] == [1, 2]


def test_an_interrupted_second_attempt_is_numbered_two(setup):
    now = [0.0]
    components = setup(NO_ANSWER, NO_ANSWER_AGAIN, clock=lambda: now[0])
    slow_replies(components, now, 2)
    trace = go(components, GROUNDED_Q)
    assert trace.totals["reason"] == "budget_time"
    assert actions(trace) == ["reask_strict_format"]
    assert failed(trace) == [(1, "format", "missing_answer"),
                             (1, "nli", "unsupported"),
                             (2, "format", "missing_answer")]
    # The latest checks belong to the second answer only.
    assert statuses(trace) == {"format": "fail", "calculator": "n/a"}


@pytest.mark.parametrize("second,support,expected", [
    ("ANSWER: 7\nSTATEMENT: It is 7.", 0.1, [(2, "nli", "unsupported")]),
    (NO_ANSWER, 0.1, [(2, "format", "missing_answer"),
                      (2, "nli", "unsupported")]),
    ("ANSWER: 7\nSTATEMENT: It is 7.", 0.9, [])])
def test_a_second_answer_that_differs_records_its_failed_checks(
        setup, reliable, second, support, expected):
    """The request ends as soon as the two answers differ. The second
    attempt's failed checks must be recorded first, once each."""
    components = setup("ANSWER: 6\nSTATEMENT: It is 6.", second,
                       nli=nli_sequence((0.0, 0.9), (0.0, 0.9),
                                        (0.0, support), (0.0, 0.9)),
                       reliability_path=reliable(k=10, n=30))
    trace = go(components, GREASON_Q)
    assert (trace.status, trace.totals["reason"]) == (
        "RETURNED_UNVERIFIED", "answers_differ")
    assert actions(trace) == ["different_method_attempt"]
    assert failed(trace) == expected
    assert {f["graph"] for f in trace.totals["failures"]} <= {
        "grounded_reason"}


def test_an_added_verifier_belongs_to_the_attempt_it_reviewed(setup):
    trace = go(setup(GROUNDED, verdict(supported=False)), GROUNDED_Q)
    assert actions(trace) == ["add_verifier"]
    verify = [r for r in trace.node_runs if r.kind == "verify"]
    assert [r.attempt for r in verify] == [1]
    assert [(f["attempt"], f["check"]) for f in trace.totals["failures"]] == [
        (1, "verifier")]


def test_a_baseline_run_numbers_its_failures_too(setup, configure):
    configure(BASELINE_MODE_ENABLED=True)
    now = [0.0]
    normal = executor.run_baseline(config.Query("q", GROUNDED_Q),
                                   setup(NO_ANSWER), "grounded")
    assert [(f["attempt"], f["check"]) for f in normal.totals["failures"]] == [
        (1, "format"), (1, "nli")]
    # A baseline has no time limit, so interrupt it with the step limit.
    configure(MAX_EXECUTION_STEPS=3)
    cut = executor.run_baseline(config.Query("q", GROUNDED_Q),
                                setup(NO_ANSWER_AGAIN, clock=lambda: now[0]),
                                "grounded")
    assert cut.totals["reason"] == "budget_steps"
    assert failed(cut) == [(1, "format", "missing_answer")]


# ------------------------------------------ unchanged behaviour
def test_a_successful_run_is_unchanged(setup, reliable):
    trace = go(setup(GROUNDED, reliability_path=reliable()), GROUNDED_Q)
    assert (trace.status, trace.totals["reason"]) == (
        "ACCEPTED", "checks_passed_and_reliable")
    assert trace.graph.name == "grounded" and actions(trace) == []
    assert statuses(trace) == {"format": "pass", "calculator": "n/a",
                               "nli": "pass", "verifier": "n/a"}
    assert trace.totals["failures"] == []
