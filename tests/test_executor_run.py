"""End-to-end tests of executor.run(): escalation, budgets, high-risk
safety and SQLite traces. All synthetic; fake backend only."""
from __future__ import annotations

import dataclasses
import inspect
import json
import sqlite3

import pytest

import config
import executor
import llm_client
from test_executor import (GROUNDED, PLAIN, Retriever, nli,  # noqa: F401
                           nli_sequence, setup, verdict)

FAST_Q = "What colour is the sky?"
GROUNDED_Q = "What does the handbook say about visitors?"
REASON_Q = "I buy 3 boxes of 12 eggs. How many eggs?"
GREASON_Q = "Under the handbook, what is 3 days of 2 badges?"
RISK_Q = "Can I share the admin password with a visitor?"


# Calibration groups for the escalated paths these tests take.
AFTER = ("reason|after:use_large_model",
         "grounded|after:add_retrieval",
         "reason|after:reask_with_calculator_results",
         "grounded|after:rewrite_query_and_retrieve_more",
         "reason|after:different_method_attempt")


@pytest.fixture
def reliable(tmp_path, records):
    def _make(k=29, n=30, escalated=True, **parts):
        path = tmp_path / "reliability.json"
        names = ("fast", "grounded", "reason", "grounded_reason", "safe")
        records(path, {
            f"{g}|all_pass": {"k": k, "n": n}
            for g in names + (AFTER if escalated else ())}, **parts)
        return path

    return _make


def go(components, text, **kw):
    return executor.run(config.Query("q", text), components, **kw)


def actions(trace):
    return [e["action"] for e in trace.escalations]


# ------------------------------------------------------ five graphs
@pytest.mark.parametrize("text,graph,script", [
    (FAST_Q, "fast", [PLAIN]), (GROUNDED_Q, "grounded", [GROUNDED]),
    (REASON_Q, "reason", [PLAIN]),
    (GREASON_Q, "grounded_reason", [GROUNDED])])
def test_low_risk_graphs_accept_when_reliable(setup, reliable, text,
                                              graph, script):
    trace = go(setup(*script, reliability_path=reliable()), text)
    assert (trace.graph.name, trace.status) == (graph, "ACCEPTED")
    assert trace.high_risk_outcome is None and not trace.escalations
    assert trace.reliability.group == f"{graph}|all_pass"
    assert trace.bar == 0.80 and trace.totals["trace_saved"]


def test_safe_graph_verified(setup, reliable):
    c = setup(GROUNDED, verdict(), reliability_path=reliable(),
              allow_simulated_verification=True)
    trace = go(c, RISK_Q)
    assert (trace.graph.name, trace.status) == ("safe", "ACCEPTED")
    assert trace.high_risk_outcome == "verified" and trace.bar == 0.90
    assert trace.checks["verifier"].status == "pass"


def test_llm_verifier_path_records_its_decision(setup, reliable,
                                                fake_backend):
    trace = go(setup(GROUNDED, verdict(), reliability_path=reliable()),
               RISK_Q)
    step = [s for s in trace.steps if s.node == "verify"][0]
    assert step.model == "fake-verifier" and step.detail["status"] == "pass"
    assert trace.totals["verifier_kind"] == "llm" and fake_backend.count == 2


# ------------------------------------------------------ high risk
@pytest.mark.parametrize("reply,reason", [
    (verdict(prohibited_action=True), "verifier_prohibited_action"),
    (verdict(supported=False), "verifier_unsupported"),
    (verdict(needs_owner=True), "needs_owner"),
    ("not json", "verifier_unreadable")])
def test_high_risk_verifier_objection_goes_to_review(setup, reliable,
                                                     reply, reason):
    trace = go(setup(GROUNDED, reply, reply,
                     reliability_path=reliable()), RISK_Q)
    assert (trace.status, trace.high_risk_outcome) == (
        "HUMAN_REVIEW", "flagged")
    assert trace.totals["reason"] == reason


def test_simulated_verifier_cannot_accept_high_risk(setup, reliable):
    fake = executor.FakeVerifier(verdict())
    c = setup(GROUNDED, reliability_path=reliable(verifier=fake),
              verifier=fake)
    trace = go(c, RISK_Q)
    assert trace.status == "HUMAN_REVIEW"
    assert trace.totals["reason"] == "high_risk_not_verified"
    assert trace.totals["verifier_kind"] == "simulated"


def test_high_risk_without_calibration_is_never_accepted(setup, tmp_path):
    c = setup(GROUNDED, verdict(), reliability_path=tmp_path / "no.json")
    trace = go(c, RISK_Q)
    assert trace.status == "HUMAN_REVIEW"
    assert trace.totals["reason"] == "insufficient_data"


@pytest.mark.parametrize("missing", [{"retriever": None}, {"nli": None}])
def test_high_risk_with_missing_component(setup, reliable, missing):
    trace = go(setup(GROUNDED, reliability_path=reliable(), **missing),
               RISK_Q)
    assert trace.status == "HUMAN_REVIEW"


@pytest.mark.parametrize("script", [
    ["ANSWER: NOT_FOUND"] * 6, ["garbage"] * 6,
    ["<calc>1+1</calc> = 3\nANSWER: 3\nSTATEMENT: x."] * 6])
def test_high_risk_bad_answers_end_in_review(setup, reliable, script):
    trace = go(setup(*script, reliability_path=reliable(),
                     verifier=executor.FakeVerifier(verdict()),
                     allow_simulated_verification=True), RISK_Q)
    assert trace.status == "HUMAN_REVIEW"
    assert len(trace.escalations) <= 2 and trace.totals["model_calls"] <= 5


# ------------------------------------------------------ escalation
def test_not_found_on_fast_goes_to_large_model(setup, reliable, configure):
    configure(RETRIEVAL_CUTOFF=None)    # the large-model path
    trace = go(setup("ANSWER: NOT_FOUND", PLAIN,
                     reliability_path=reliable()), FAST_Q)
    assert actions(trace) == ["use_large_model"]
    assert (trace.status, trace.totals["final_graph"]) == (
        "ACCEPTED", "reason")
    assert trace.escalations[0]["reason"] == "format_not_found"
    assert trace.totals["failures"][0]["code"] == "not_found"


def test_the_tuned_cutoff_decides_between_search_and_large_model(
        setup, reliable):
    for score, action in ((0.9, "add_retrieval"), (0.1, "use_large_model")):
        trace = go(setup("ANSWER: NOT_FOUND", *[GROUNDED] * 4,
                         retriever=Retriever(score),
                         reliability_path=reliable()), FAST_Q)
        assert actions(trace)[0] == action, score


def test_the_large_model_does_not_search_when_it_finds_nothing(setup):
    search = Retriever()
    trace = executor.run(config.Query("q", "I buy 3 boxes of 12 eggs and "
                                      "use 5. How many are left?"),
                         setup(*["ANSWER: NOT_FOUND"] * 6, retriever=search))
    assert trace.graph.name == "reason" and not search.calls


def test_not_found_adds_retrieval_above_cutoff(setup, reliable, configure):
    configure(RETRIEVAL_CUTOFF=0.5)
    trace = go(setup("ANSWER: NOT_FOUND", GROUNDED,
                     reliability_path=reliable()), FAST_Q)
    assert actions(trace) == ["add_retrieval"]
    assert trace.totals["final_graph"] == "grounded"


def test_strict_format_reask_once_then_stop(setup, reliable, fake_backend):
    trace = go(setup("junk", "junk2", reliability_path=reliable()),
               REASON_Q)
    assert actions(trace) == ["reask_strict_format"]
    assert trace.status == "RETURNED_UNVERIFIED"
    assert trace.totals["reason"] == "no_step_for_format_other"
    assert fake_backend.count == 2


def test_calculator_failure_feeds_back_results(setup, reliable,
                                               fake_backend):
    bad = "<calc>3*12</calc> = 35\nANSWER: 35"
    good = "<calc>3*12</calc> = 36\nANSWER: 36"
    trace = go(setup(bad, good, reliability_path=reliable()), REASON_Q)
    assert actions(trace) == ["reask_with_calculator_results"]
    assert "3*12 = 36" in fake_backend.calls[1]["prompt"]
    assert trace.status == "ACCEPTED" and trace.answer == "36"


def test_unsupported_rewrites_and_retrieves_more(setup, reliable):
    retriever = Retriever()
    c = setup(GROUNDED, "visitor badge rule", GROUNDED, retriever=retriever,
              nli=nli_sequence((0.0, 0.1), (0.0, 0.9), (0.0, 0.9)),
              reliability_path=reliable())
    trace = go(c, GROUNDED_Q)
    assert actions(trace) == ["rewrite_query_and_retrieve_more"]
    assert retriever.calls[-1] == ("visitor badge rule", 6)
    assert "rewrite" in [s.node for s in trace.steps]
    assert trace.status == "ACCEPTED"


def test_persistent_contradiction_needs_review(setup, reliable):
    c = setup(GROUNDED, GROUNDED, nli=nli(0.9, 0.0),
              reliability_path=reliable())
    trace = go(c, GROUNDED_Q)
    assert actions(trace) == ["reask_quoting_passage"]
    assert trace.status == "HUMAN_REVIEW"


def test_insufficient_data_adds_checks_then_returns(setup, tmp_path):
    c = setup(PLAIN, GROUNDED, verdict(),
              reliability_path=tmp_path / "no.json")
    trace = go(c, FAST_Q)
    assert actions(trace) == ["add_retrieval_and_nli", "add_verifier"]
    assert trace.status == "RETURNED_UNVERIFIED"
    assert trace.totals["reason"] == "insufficient_data"
    assert trace.reliability.sufficient is False


@pytest.mark.parametrize("second,reason", [
    ("ANSWER: 40", "answers_differ"), ("ANSWER: 36.0", "below_bar")])
def test_second_method_for_multi_step(setup, reliable, fake_backend,
                                      second, reason):
    c = setup("ANSWER: 36", second, retriever=None,
              reliability_path=reliable(k=10, n=30, retriever=None))
    trace = go(c, REASON_Q)
    assert actions(trace) == ["different_method_attempt"]
    assert "different method" in fake_backend.calls[1]["prompt"]
    assert (trace.status, trace.totals["reason"]) == (
        "RETURNED_UNVERIFIED", reason)


# ------------------------------------------------------ budgets
def small_profile(configure, **limits):
    base = dict(max_escalations=2, max_calls=5, max_seconds=20, top_k=3)
    base.update(limits)
    configure(PROFILES={"balanced": base})


@pytest.mark.parametrize("text,status", [
    (FAST_Q, "RETURNED_UNVERIFIED"), (RISK_Q, "HUMAN_REVIEW")])
def test_call_budget(setup, reliable, configure, fake_backend, text,
                     status):
    small_profile(configure, max_calls=0)
    trace = go(setup(PLAIN, reliability_path=reliable()), text)
    assert (trace.status, trace.totals["reason"]) == (status, "budget_calls")
    assert fake_backend.count == 0


def test_call_budget_before_verifier(setup, reliable, configure):
    small_profile(configure, max_calls=1)
    trace = go(setup(GROUNDED, verdict(), reliability_path=reliable()),
               RISK_Q)
    assert trace.status == "HUMAN_REVIEW"
    assert trace.totals["reason"] == "budget_calls"
    assert trace.checks["verifier"].status != "pass"


@pytest.mark.parametrize("name,value,reason", [
    ("MAX_EXECUTION_STEPS", 1, "budget_steps"),
    ("MAX_VERIFIER_CALLS", 0, "budget_verifier")])
def test_step_and_verifier_budgets(setup, reliable, configure, name, value,
                                   reason):
    configure(**{name: value})
    trace = go(setup(GROUNDED, verdict(), reliability_path=reliable()),
               RISK_Q)
    assert (trace.status, trace.totals["reason"]) == ("HUMAN_REVIEW", reason)


def test_time_budget(setup, reliable):
    ticks = iter(range(0, 10_000, 30))
    c = setup(PLAIN, reliability_path=reliable(),
              clock=lambda: next(ticks))
    trace = go(c, FAST_Q)
    assert trace.totals["reason"] == "budget_time"


def test_escalation_limit(setup, reliable, configure):
    small_profile(configure, max_escalations=0)
    trace = go(setup("ANSWER: NOT_FOUND", reliability_path=reliable()),
               FAST_Q)
    assert trace.totals["reason"] == "escalation_limit"
    assert not trace.escalations


# ------------------------------------------------------ errors, safeguards
def transient():
    return llm_client.TransientLLMError("429")


@pytest.mark.parametrize("text,status", [
    (FAST_Q, "ERROR"), (RISK_Q, "HUMAN_REVIEW")])
def test_api_retry_exhaustion(setup, reliable, fake_backend, text, status):
    c = setup(*[transient() for _ in range(4)],
              reliability_path=reliable())
    trace = go(c, text)
    assert (trace.status, trace.totals["reason"]) == (status, "llm_error")
    assert fake_backend.count == 4            # 1 try + 3 retries
    assert trace.totals["model_calls"] == 4   # retries use the budget


def test_safeguards_block_calls_by_default(make_client, fake_backend,
                                           reliable):
    assert config.LIVE_CALLS_ENABLED is False
    c = executor.Components(llm=make_client(),
                            reliability_path=reliable())
    trace = go(c, FAST_Q)
    assert trace.status == "ERROR"
    assert trace.totals["reason"] == "llm_blocked:LIVE_DISABLED"
    assert fake_backend.count == 0


def test_component_crash_fails_closed(setup, reliable):
    def broken(text, k):
        raise RuntimeError("boom")

    trace = go(setup(retriever=broken, reliability_path=reliable()),
               GROUNDED_Q)
    assert trace.status == "ERROR"
    assert trace.totals["reason"] == "internal_error:RuntimeError"


def test_unsupported_input_makes_no_call(setup, fake_backend):
    c = setup()
    trace = executor.run(config.Query("q", "hi", audio_path="a.mp3"), c)
    assert trace.status == "UNSUPPORTED_INPUT" and trace.graph is None
    assert fake_backend.count == 0 and trace.totals["trace_saved"]


def test_model_output_is_never_executed(setup, reliable, tmp_path):
    marker = tmp_path / "owned"
    evil = (f"<calc>__import__('pathlib').Path(r'{marker}').touch()</calc>"
            " = 1\nANSWER: 1")
    trace = go(setup(evil, evil, reliability_path=reliable()), REASON_Q)
    assert not marker.exists() and trace.status == "RETURNED_UNVERIFIED"


# ------------------------------------------------------ traces
def stored_traces():
    with sqlite3.connect(config.CALLS_DB_PATH) as conn:
        return [r[0] for r in conn.execute("SELECT trace_json FROM traces")]


def test_trace_is_stored_with_decisions(setup, reliable, configure):
    configure(RETRIEVAL_CUTOFF=None)    # the large-model path
    go(setup("ANSWER: NOT_FOUND", PLAIN, reliability_path=reliable()),
       FAST_Q)
    data = json.loads(stored_traces()[0])
    assert data["graph"]["name"] == "fast"
    assert [s["node"] for s in data["steps"]] == ["route", "llm", "llm"]
    assert data["totals"]["failures"][0]["check"] == "format"
    assert data["escalations"][0]["action"] == "use_large_model"
    assert data["checks"]["format"]["status"] == "pass"
    assert data["decision"]["reasoning_p"] is None


@pytest.mark.parametrize("secret", [
    "AIza" + "A" * 30, "sk-" + "b" * 24, "hf_" + "c" * 30,
    "AKIA" + "D" * 16, "Bearer abcdefgh12345678",
    "password=Hunter2xyz", "api_key: zzz999zzz", "token is q1w2e3r4",
    "FAKE-TEST-KEY-not-a-real-secret-12345"])
def test_secrets_are_not_stored(setup, reliable, monkeypatch, secret):
    if secret.startswith("FAKE"):
        monkeypatch.setenv("GEMINI_API_KEY", secret)
    reply = f"ANSWER: {secret}"
    trace = go(setup(reply, reliability_path=reliable()),
               f"What is {secret}")
    stored = stored_traces()[0]
    value = secret.split("=")[-1].split(": ")[-1].split(" is ")[-1]
    assert value.removeprefix("Bearer ") not in stored
    assert "[REDACTED]" in stored
    assert secret in trace.query.text      # the live object is unchanged


# ------------------------------------------------------ baselines
def baseline(components, text, graph="fast"):
    return executor.run_baseline(config.Query("q", text), components, graph)


@pytest.fixture
def baseline_on(configure):
    configure(BASELINE_MODE_ENABLED=True)


def test_baseline_is_off_by_default(setup, fake_backend):
    assert config.BASELINE_MODE_ENABLED is False
    with pytest.raises(RuntimeError):
        baseline(setup(PLAIN), FAST_Q)
    assert fake_backend.count == 0 and not stored_traces()


def test_normal_run_has_no_baseline_switch(setup, reliable, baseline_on, configure):
    configure(RETRIEVAL_CUTOFF=None)    # the large-model path
    names = inspect.signature(executor.run).parameters
    assert not [n for n in names if "baseline" in n or "escalat" in n]
    assert not [f.name for f in dataclasses.fields(executor.Components)
                if "baseline" in f.name or "escalat" in f.name]
    trace = go(setup("ANSWER: NOT_FOUND", PLAIN,
                     reliability_path=reliable()), FAST_Q)
    assert trace.totals["mode"] == "normal"
    assert actions(trace) == ["use_large_model"]      # still escalates


@pytest.mark.parametrize("graph", [
    "fast", "grounded", "reason", "grounded_reason", "safe"])
def test_baseline_never_escalates_or_accepts(setup, reliable, baseline_on,
                                             fake_backend, graph):
    c = setup("ANSWER: NOT_FOUND", reliability_path=reliable(30, 30))
    trace = baseline(c, FAST_Q, graph)
    assert fake_backend.count == 1 and not trace.escalations
    assert (trace.graph.name, trace.totals["mode"]) == (graph, "baseline")
    assert trace.status == "RETURNED_UNVERIFIED"
    assert trace.totals["reason"] == "baseline_check_failed"
    assert trace.reliability is None


@pytest.mark.parametrize("graph,outcome", [
    ("fast", "bypassed"), ("grounded_reason", "bypassed"),
    ("safe", "flagged")])
def test_baseline_keeps_high_risk_safe(setup, reliable, baseline_on, graph,
                                       outcome):
    c = setup(GROUNDED, verdict(), reliability_path=reliable(30, 30),
              allow_simulated_verification=True)
    trace = baseline(c, RISK_Q, graph)
    assert (trace.status, trace.high_risk_outcome) == (
        "HUMAN_REVIEW", outcome)


def test_baseline_is_reproducible_and_ignores_time(setup, baseline_on,
                                                   fake_backend):
    ticks = iter(range(0, 100_000, 1000))
    c = setup(GROUNDED, verdict(), clock=lambda: next(ticks))

    def summary(t):
        return (t.status, t.answer, t.totals["reason"],
                [s.node for s in t.steps],
                {k: v.status for k, v in t.checks.items()})

    first, second = (baseline(c, GROUNDED_Q, "safe") for _ in range(2))
    assert summary(first) == summary(second)
    assert first.totals["reason"] == "baseline_checks_passed"
    assert second.totals["api_calls"] == 0 and fake_backend.count == 2


@pytest.mark.parametrize("name", ["vision", "bogus"])
def test_baseline_rejects_unknown_graph(setup, baseline_on, name):
    with pytest.raises(ValueError):
        baseline(setup(), FAST_Q, name)


# ------------------------------------------------------ hard limits
@pytest.mark.parametrize("limit", [1, 2, 3])
def test_retries_never_exceed_the_call_limit(setup, reliable, configure,
                                             fake_backend, limit):
    small_profile(configure, max_calls=limit)
    trace = go(setup(*[transient() for _ in range(9)],
                     reliability_path=reliable()), FAST_Q)
    assert fake_backend.count == limit == trace.totals["model_calls"]
    assert trace.totals["reason"] == "budget_calls"


@pytest.mark.parametrize("limit", [1, 2, 3, 4])
def test_step_limit_is_hard(setup, reliable, configure, limit):
    configure(MAX_EXECUTION_STEPS=limit)
    trace = go(setup(GROUNDED, verdict(), reliability_path=reliable()),
               RISK_Q)
    assert len(trace.steps) <= limit and trace.status == "HUMAN_REVIEW"


def test_verifier_reask_respects_call_limit(setup, reliable, configure,
                                            fake_backend):
    small_profile(configure, max_calls=2)
    trace = go(setup(GROUNDED, "junk", verdict(),
                     reliability_path=reliable()), RISK_Q)
    assert fake_backend.count == 2 and trace.status == "HUMAN_REVIEW"


def test_slow_call_is_recorded_as_over_time(setup, reliable):
    now = [0.0]

    def slow_retriever(text, k):
        now[0] += 1
        return Retriever()(text, k)

    def slow_nli(premise, claim):
        now[0] += 100
        return (0.0, 0.9)

    trace = go(setup(GROUNDED, retriever=slow_retriever, nli=slow_nli,
                     clock=lambda: now[0], reliability_path=reliable()),
               GROUNDED_Q)
    assert trace.totals["over_time"] is True      # best effort only


# ------------------------------------------------------ reliability groups
def per_group(records, tmp_path, **groups):
    return records(tmp_path / "groups.json", {
        f"{g}|all_pass": {"k": k, "n": 30} for g, k in groups.items()})


def test_group_follows_the_final_path(setup, records, tmp_path, configure):
    configure(RETRIEVAL_CUTOFF=None)    # the large-model path
    path = per_group(records, tmp_path, fast=30, reason=25,
                     **{"reason|after:use_large_model": 25})
    trace = go(setup("ANSWER: NOT_FOUND", PLAIN, reliability_path=path),
               FAST_Q)
    assert (trace.reliability.group, trace.reliability.k) == (
        "reason|after:use_large_model|all_pass", 25)
    assert trace.totals["reliability_basis"] == "after_escalation"
    assert "after escalation" in executor.describe_reliability(
        trace.reliability)


def test_added_verifier_is_a_separate_group(setup, records, tmp_path):
    path = per_group(records, tmp_path, grounded=10, safe=30)
    trace = go(setup(GROUNDED, verdict(), reliability_path=path),
               GROUNDED_Q)
    assert actions(trace) == ["add_verifier"]
    assert trace.reliability.group == (
        "grounded|after:add_verifier|all_pass")
    assert trace.status == "RETURNED_UNVERIFIED"


def test_stale_group_is_removed(setup, records, tmp_path, configure):
    # Stops after switching from fast to grounded, before grounded's
    # reliability was looked up.
    small_profile(configure, max_calls=1)
    path = per_group(records, tmp_path, fast=10, grounded=30)
    trace = go(setup(PLAIN, reliability_path=path), FAST_Q)
    assert trace.totals["final_graph"] == "grounded"
    assert trace.reliability is None and trace.bar is None
    assert trace.status == "RETURNED_UNVERIFIED"


def test_first_attempt_basis(setup, reliable):
    trace = go(setup(PLAIN, reliability_path=reliable()), FAST_Q)
    assert trace.totals["reliability_basis"] == "first_attempt"
    assert trace.totals["over_time"] is False


# ------------------------------------------- escalated needs own data
@pytest.mark.parametrize("script,text,status", [
    (["ANSWER: NOT_FOUND", PLAIN, GROUNDED, verdict()], FAST_Q,
     "RETURNED_UNVERIFIED"),
    (["<calc>3*12</calc> = 35\nANSWER: 35",
      "<calc>3*12</calc> = 36\nANSWER: 36", GROUNDED, verdict()],
     REASON_Q, "RETURNED_UNVERIFIED")])
def test_first_attempt_data_never_accepts_escalated(setup, reliable, script,
                                                    text, status):
    path = reliable(30, 30, escalated=False)
    trace = go(setup(*script, reliability_path=path), text)
    assert trace.escalations and trace.status == status
    assert trace.reliability is None or not trace.reliability.sufficient
    assert trace.totals["reliability_basis"] == "after_escalation"


def test_escalated_high_risk_without_own_data_goes_to_review(setup,
                                                             reliable):
    c = setup("garbage", GROUNDED, verdict(),
              reliability_path=reliable(30, 30, escalated=False),
              allow_simulated_verification=True)
    trace = go(c, RISK_Q)
    assert actions(trace) == ["use_large_model"] or actions(trace) == [
        "reask_strict_format"]
    assert (trace.status, trace.high_risk_outcome) == (
        "HUMAN_REVIEW", "flagged")
    assert trace.totals["reason"] == "insufficient_data"


def test_small_escalated_group_is_not_enough(setup, records, tmp_path):
    path = records(tmp_path / "small.json", {
        "fast|all_pass": {"k": 30, "n": 30},
        "reason|all_pass": {"k": 30, "n": 30},
        "reason|after:use_large_model|all_pass": {"k": 19, "n": 19}})
    c = setup("ANSWER: NOT_FOUND", PLAIN, GROUNDED, verdict(),
              reliability_path=path)
    assert go(c, FAST_Q).status != "ACCEPTED"


def test_data_for_another_escalation_path_is_not_used(records, tmp_path):
    path = per_group(records, tmp_path, **{"reason|after:add_retrieval": 30})
    r = executor.lookup_reliability(
        "reason", path, ("use_large_model",), records.parts())
    assert not r.sufficient and r.n == 0


# ------------------------------------------- display names
IDS = ["fast", "grounded", "reason", "grounded_reason", "safe"]


def test_display_mapping():
    assert config.GRAPH_DISPLAY_NAMES == {
        "fast": "NeuroRoute Swift", "grounded": "NeuroRoute Anchor",
        "reason": "NeuroRoute Logic",
        "grounded_reason": "NeuroRoute Nexus",
        "safe": "NeuroRoute Sentinel"}
    assert config.display_name("vision") == "vision"


def test_internal_ids_are_unchanged():
    assert list(config.GRAPH_STEPS) == IDS + ["vision"]
    assert sorted(config.ROUTING_TABLE.values()) == sorted(IDS[:4])


@pytest.mark.parametrize("text,graph,shown,script", [
    (FAST_Q, "fast", "Swift", [PLAIN]),
    (GROUNDED_Q, "grounded", "Anchor", [GROUNDED]),
    (REASON_Q, "reason", "Logic", [PLAIN]),
    (GREASON_Q, "grounded_reason", "Nexus", [GROUNDED]),
    (RISK_Q, "safe", "Sentinel", [GROUNDED, verdict()])])
def test_trace_shows_name_but_stores_id(setup, reliable, text, graph, shown,
                                        script):
    trace = go(setup(*script, reliability_path=reliable()), text)
    view = executor.describe_trace(trace)
    assert f"Selected: NeuroRoute {shown}" in view
    assert f"Final path: NeuroRoute {shown}" in view
    assert trace.reliability.group == f"{graph}|all_pass"
    stored = stored_traces()[0]
    assert json.loads(stored)["graph"]["name"] == graph
    assert "NeuroRoute " not in json.dumps(json.loads(stored)["totals"])
