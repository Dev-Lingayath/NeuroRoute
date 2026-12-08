"""Phase 4A: dynamic recomposition during escalation.

TEST DOUBLES ONLY: the fake model backend, fake retriever and scorer and
synthetic reliability data. They show how the planner decides; they say
nothing about how a real model fails."""
from __future__ import annotations

import dataclasses
import json

import pytest

import app
import config
import executor
import llm_client
import router
from test_executor import (GROUNDED, PLAIN, Retriever, nli,  # noqa: F401
                           nli_sequence, setup, verdict)
from test_executor_run import (FAST_Q, GROUNDED_Q, REASON_Q, RISK_Q,  # noqa
                               actions, go, reliable, small_profile)

State = executor.State
Plan = executor.Plan
FAST = State(False, "small", False, 3, False, "q")
GROUNDED_STATE = dataclasses.replace(FAST, use_retrieval=True)
REASON = dataclasses.replace(FAST, model="large")
SAFE = State(True, "large", True, 3, True, "q")


def req(state=FAST, **kw):
    base = dict(
        state=state, failure=None, wanted=None, checks={}, used=frozenset(),
        history=frozenset({executor.path_signature(state)}),
        escalations_used=0, max_escalations=2, can_retrieve=True,
        top_score=None, verifier_uses_model=True, verifier_calls=0,
        calls_left=5, steps_left=30, seconds_left=20.0, text="question")
    base.update(kw)
    return executor.RecomposeRequest(**base)


CALC = {"calculator": config.CheckResult(
    "calculator", "fail", "x", {"tags": [], "code": "wrong"})}


def decisions(trace):
    return trace.totals["recomposition"]


# =================================================================
# The planner alone (pure)
# =================================================================
@pytest.mark.parametrize("failure,state,action,field,value", [
    ("format_not_found", FAST, "use_large_model", "model", "large"),
    ("format_other", FAST, "reask_strict_format", "model", "small"),
    ("calculator", REASON, "reask_with_calculator_results", "model",
     "large"),
    ("nli_contradiction", GROUNDED_STATE, "reask_quoting_passage",
     "use_retrieval", True),
    ("nli_unsupported", GROUNDED_STATE, "rewrite_query_and_retrieve_more",
     "top_k", config.ESCALATION_TOP_K)])
def test_each_failure_gets_its_own_step(failure, state, action, field,
                                        value):
    out = executor.recompose(req(state, failure=failure, checks={
        "calculator": config.CheckResult(
            "calculator", "fail", "x", {"tags": []})}))
    assert not out.stop and out.action == action
    assert getattr(out.state, field) == value
    assert out.kind == "attempt" and out.trigger == failure


def test_a_model_failure_leads_to_a_different_model_path():
    out = executor.recompose(req(FAST, failure="format_not_found"))
    assert (out.from_graph, out.to_graph) == ("fast", "reason")
    assert "llm_large" in out.nodes and "llm_small" not in out.nodes


def test_the_decisions_differ_between_failures():
    seen = {executor.recompose(req(GROUNDED_STATE, failure=f,
                                   checks=CALC)).action
            for f in ("format_other", "nli_contradiction",
                      "nli_unsupported", "calculator")}
    assert len(seen) == 4


@pytest.mark.parametrize("failure", ["verifier", "nli_unavailable"])
def test_unavailable_checks_are_never_replaced_by_a_weaker_one(failure):
    out = executor.recompose(req(SAFE, failure=failure))
    assert out.stop and out.stop_reason == f"no_step_for_{failure}"
    assert out.state is None


def test_an_unknown_failure_stops():
    out = executor.recompose(req(failure="never_heard_of_it"))
    assert out.stop and out.stop_reason == "no_step_for_never_heard_of_it"


def test_a_failure_is_dealt_with_once():
    out = executor.recompose(req(failure="format_other",
                                 used=frozenset({"format_other"})))
    assert out.stop and out.stop_reason == "no_step_for_format_other"


def test_retrieval_is_added_only_when_it_can_work(configure):
    configure(RETRIEVAL_CUTOFF=0.5)
    good = executor.recompose(req(FAST, failure="format_not_found",
                                  top_score=0.9))
    assert good.action == "add_retrieval" and good.state.use_retrieval
    for kw in (dict(can_retrieve=False), dict(top_score=0.1),
               dict(top_score=None)):
        out = executor.recompose(req(FAST, failure="format_not_found",
                                     **{"top_score": 0.9, **kw}))
        assert out.action == "use_large_model"      # the other route


def test_added_checks_are_requested_not_guessed():
    verifier = executor.recompose(req(GROUNDED_STATE, wanted="add_verifier"))
    assert verifier.kind == "add_check" and verifier.state.use_verifier
    search = executor.recompose(req(FAST, wanted="add_retrieval_and_nli"))
    assert search.kind == "attempt" and search.state.use_retrieval
    assert search.instruction == "Use only the passages."
    other = executor.recompose(req(REASON, wanted="different_method_attempt"))
    assert other.instruction == executor._SECOND_METHOD
    assert other.state == REASON                    # same nodes, new method


def test_the_tool_falls_back_to_a_small_model():
    tool = dataclasses.replace(FAST, use_tool=True)
    out = executor.recompose(req(tool, wanted="tool_failed",
                                 escalations_used=2))   # exempt
    assert not out.stop and out.state.model == "small"
    assert not out.state.use_tool and "calc_check" in out.nodes


# ---------------------------------------------------- safety
def propose(monkeypatch, state, instruction="x"):
    monkeypatch.setattr(executor, "next_escalation",
                        lambda *a, **k: Plan("bad", state, instruction))


@pytest.mark.parametrize("old,new,reason", [
    (SAFE, dataclasses.replace(SAFE, high_risk=False), "high_risk_downgrade"),
    (SAFE, dataclasses.replace(SAFE, use_verifier=False), "verifier_dropped"),
    (SAFE, dataclasses.replace(SAFE, use_retrieval=False), "evidence_dropped"),
    (SAFE, dataclasses.replace(SAFE, model="small"), "model_downgrade"),
    (GROUNDED_STATE, dataclasses.replace(GROUNDED_STATE,
                                         use_retrieval=False),
     "evidence_dropped"),
    (REASON, FAST, "model_downgrade")])
def test_a_weaker_path_is_refused(monkeypatch, old, new, reason):
    propose(monkeypatch, new)
    out = executor.recompose(req(old, failure="format_other"))
    assert out.stop and out.stop_reason == reason and out.state is None


def test_contradiction_cannot_be_bypassed_by_dropping_the_evidence(
        monkeypatch):
    propose(monkeypatch, dataclasses.replace(GROUNDED_STATE,
                                             use_retrieval=False))
    out = executor.recompose(req(GROUNDED_STATE,
                                 failure="nli_contradiction"))
    assert out.stop and out.stop_reason == "evidence_dropped"


def test_an_invalid_graph_is_refused(monkeypatch):
    propose(monkeypatch, dataclasses.replace(FAST, use_tool=True,
                                             use_retrieval=True))
    out = executor.recompose(req(FAST, failure="format_other"))
    assert out.stop and out.stop_reason == "invalid_graph"


def test_every_composed_graph_is_valid_and_canonical():
    for failure, state in (("format_not_found", FAST),
                           ("format_other", REASON),
                           ("nli_unsupported", GROUNDED_STATE),
                           ("nli_contradiction", SAFE)):
        out = executor.recompose(req(state, failure=failure))
        assert not out.stop
        nodes = router.build_nodes(list(out.nodes))
        router.validate_graph(nodes, high_risk=out.state.high_risk)
        assert list(out.nodes) == config.canonical_steps(out.nodes)


def test_high_risk_stays_high_risk_through_every_plan():
    for failure in ("format_other", "nli_contradiction", "nli_unsupported",
                    "calculator"):
        out = executor.recompose(req(SAFE, failure=failure, checks=CALC))
        assert out.stop or (out.state.high_risk
                            and out.to_graph == "safe")


# ---------------------------------------------------- repeat prevention
def test_an_identical_path_is_refused(monkeypatch):
    propose(monkeypatch, FAST, instruction="")        # same as the start
    out = executor.recompose(req(FAST, failure="format_other"))
    assert out.stop and out.stop_reason == "repeat_path"


def test_cycling_between_two_paths_is_refused(monkeypatch):
    a, b = FAST, REASON
    history = frozenset({executor.path_signature(a),
                         executor.path_signature(b)})
    propose(monkeypatch, a, instruction="")           # back to A
    # B would be "weaker" than nothing here; ask from a state that is not
    # weaker than A so only the history decides.
    out = executor.recompose(req(a, failure="format_other",
                                 history=history))
    assert out.stop and out.stop_reason == "repeat_path"


def test_the_same_nodes_with_a_different_instruction_is_a_change():
    first = executor.path_signature(FAST, "")
    again = executor.path_signature(FAST, "Redo it.")
    assert first != again
    assert executor.path_signature(FAST, "", True) != first      # rewrite
    assert executor.path_signature(
        dataclasses.replace(FAST, top_k=6)) != first             # top_k


def test_the_signature_text_hides_the_instruction():
    sig = executor.path_signature(FAST, "Calculator results: 3*12 = 36")
    text = executor.signature_text(sig)
    assert "36" not in text.replace("top_k=3", "")
    assert "instruction=" in text and "Calculator" not in text


def test_the_escalation_limit_is_enforced_by_the_planner():
    out = executor.recompose(req(failure="format_not_found",
                                 escalations_used=2, max_escalations=2))
    assert out.stop and out.stop_reason == "escalation_limit"
    assert not executor.recompose(req(
        failure="format_not_found", escalations_used=1)).stop


# ---------------------------------------------------- budgets (planner)
@pytest.mark.parametrize("kw,reason", [
    (dict(calls_left=0), "budget_calls"),
    (dict(steps_left=0), "budget_steps"),
    (dict(seconds_left=0.0), "budget_time"),
    (dict(seconds_left=-3.0), "budget_time")])
def test_no_budget_means_no_attempt(kw, reason):
    out = executor.recompose(req(failure="format_not_found", **kw))
    assert out.stop and out.stop_reason == reason
    assert out.state is not None             # the path reached for, not run
    assert out.to_graph is None


def test_the_rewrite_needs_a_second_model_call():
    ok = executor.recompose(req(GROUNDED_STATE, failure="nli_unsupported",
                                calls_left=2))
    assert not ok.stop and ok.model_calls_needed == 2
    short = executor.recompose(req(GROUNDED_STATE, failure="nli_unsupported",
                                   calls_left=1))
    assert short.stop and short.stop_reason == "budget_calls"
    assert short.model_calls_needed == 2


def test_a_tool_path_needs_no_model_call():
    tool = dataclasses.replace(FAST, use_tool=True)
    out = executor.recompose(req(tool, failure="format_other",
                                 calls_left=0))
    assert not out.stop and out.model_calls_needed == 0


def test_the_verifier_has_its_own_budget():
    out = executor.recompose(req(GROUNDED_STATE, wanted="add_verifier",
                                 verifier_calls=config.MAX_VERIFIER_CALLS))
    assert out.stop and out.stop_reason == "budget_verifier"
    free = executor.recompose(req(GROUNDED_STATE, wanted="add_verifier",
                                  calls_left=0, verifier_uses_model=False))
    assert not free.stop and free.model_calls_needed == 0
    paid = executor.recompose(req(GROUNDED_STATE, wanted="add_verifier",
                                  calls_left=0))
    assert paid.stop and paid.stop_reason == "budget_calls"


def test_the_planner_does_not_read_estimates(monkeypatch):
    monkeypatch.setattr(executor, "estimate_latency",
                        lambda *a, **k: 1 / 0)
    monkeypatch.setattr(executor, "plan_counts", lambda *a, **k: 1 / 0)
    monkeypatch.setattr(executor, "timing_table", lambda *a, **k: 1 / 0)
    assert not executor.recompose(req(failure="format_not_found")).stop
    body = open("executor.py", encoding="utf-8").read().split(
        "def recompose(")[1].split("# 11. The main loop")[0]
    for name in ("estimate_latency", "plan_counts", "timing_table",
                 "machine_resources"):
        assert name not in body


def test_a_decision_record_has_no_text():
    out = executor.recompose(req(failure="calculator", checks={
        "calculator": config.CheckResult("calculator", "fail", "x", {
            "tags": [{"expr": "3*12", "computed": 36}]})}))
    record = out.record(1)
    text = json.dumps(record)
    assert "3*12" not in text and "question" not in text
    assert record["decision"] == "attempt" and record["n"] == 1
    assert set(record) >= {"trigger", "from_graph", "to_graph", "nodes",
                           "stop_reason", "rationale", "signature",
                           "model_calls_needed", "left"}


# =================================================================
# In a real run: outcomes are unchanged, and the decisions are recorded
# =================================================================
def test_model_failure_runs_the_other_model_and_records_why(setup,
                                                            reliable, configure):
    configure(RETRIEVAL_CUTOFF=None)    # the large-model path
    trace = go(setup("ANSWER: NOT_FOUND", PLAIN,
                     reliability_path=reliable()), FAST_Q)
    assert actions(trace) == ["use_large_model"]
    assert trace.status == "ACCEPTED"
    (d,) = decisions(trace)
    assert (d["decision"], d["action"], d["trigger"]) == (
        "attempt", "use_large_model", "format_not_found")
    assert (d["from_graph"], d["to_graph"]) == ("fast", "reason")
    assert d["nodes"] == config.canonical_steps(d["nodes"])
    assert d["stop_reason"] is None and d["n"] == 1


def test_records_across_attempts_match_the_decisions(setup, reliable, configure):
    configure(RETRIEVAL_CUTOFF=None)    # the large-model path
    trace = go(setup("ANSWER: NOT_FOUND", PLAIN,
                     reliability_path=reliable()), FAST_Q)
    by_attempt = {}
    for r in trace.node_runs:
        if r.attempt:
            by_attempt.setdefault(r.attempt, set()).add(r.kind)
    assert by_attempt[1] >= {"llm_small"} and "llm_large" not in by_attempt[1]
    assert "llm_large" in by_attempt[2] and "llm_small" not in by_attempt[2]
    assert by_attempt[2] == set(decisions(trace)[0]["nodes"]) - {
        k for k in decisions(trace)[0]["nodes"]
        if k not in by_attempt[2]}                  # ran what was composed
    assert {r.escalation for r in trace.node_runs if r.attempt == 2} == {1}
    assert len(trace.escalations) == len(
        [d for d in decisions(trace) if d["decision"] != "stop"])
    json.dumps(decisions(trace))                    # storable


def test_retrieval_insufficient_rewrites_and_retrieves_more(setup, reliable):
    c = setup(GROUNDED, "visitor badge rule", GROUNDED,
              retriever=Retriever(),
              nli=nli_sequence((0.0, 0.1), (0.0, 0.9), (0.0, 0.9)),
              reliability_path=reliable())
    trace = go(c, GROUNDED_Q)
    (d,) = decisions(trace)
    assert (d["trigger"], d["action"]) == (
        "nli_unsupported", "rewrite_query_and_retrieve_more")
    assert d["model_calls_needed"] == 2 and trace.status == "ACCEPTED"


def test_retrieval_unavailable_never_adds_retrieval(setup, reliable,
                                                    configure):
    configure(RETRIEVAL_CUTOFF=0.5)
    c = setup("ANSWER: NOT_FOUND", PLAIN, retriever=None,
              reliability_path=reliable())
    trace = go(c, FAST_Q)
    assert actions(trace) == ["use_large_model"]      # not add_retrieval
    assert decisions(trace)[0]["to_graph"] == "reason"


def test_retrieval_that_fails_ends_in_an_error_not_a_retry(setup, reliable):
    def broken(text, k):
        raise executor.ComponentError("retrieval_unavailable: down")

    broken.provenance = {"name": "fake-retriever"}
    trace = go(setup(GROUNDED, retriever=broken,
                     reliability_path=reliable()), GROUNDED_Q)
    assert trace.status == "ERROR" and not trace.escalations
    assert decisions(trace) == []                     # nothing to recompose


def test_a_contradiction_is_never_bypassed(setup, reliable):
    c = setup(GROUNDED, GROUNDED, nli=nli(0.9, 0.0),
              reliability_path=reliable())
    trace = go(c, GROUNDED_Q)
    assert actions(trace) == ["reask_quoting_passage"]
    assert trace.status == "HUMAN_REVIEW"
    last = decisions(trace)[-1]
    assert last["decision"] == "stop"
    assert last["stop_reason"] == "no_step_for_nli_contradiction"
    assert all(d["action"] != "add_verifier" for d in decisions(trace))
    assert trace.checks["verifier"].status != "pass"


def test_evidence_unavailable_is_not_replaced(setup, reliable):
    c = setup(GROUNDED, nli=None, reliability_path=reliable())
    trace = go(c, GROUNDED_Q)
    assert trace.status in ("RETURNED_UNVERIFIED", "ERROR")
    assert trace.status != "ACCEPTED"
    assert not any(d["decision"] == "attempt" for d in decisions(trace))
    assert not actions(trace) or "verifier" not in " ".join(actions(trace))


def test_format_failure_gets_one_strict_reask_then_stops(setup, reliable,
                                                         fake_backend):
    trace = go(setup("junk", "junk2", reliability_path=reliable()),
               REASON_Q)
    assert [d["decision"] for d in decisions(trace)] == ["attempt", "stop"]
    assert decisions(trace)[0]["action"] == "reask_strict_format"
    assert decisions(trace)[1]["stop_reason"] == "no_step_for_format_other"
    assert fake_backend.count == 2


def test_calculator_failure_is_a_different_decision(setup, reliable):
    bad = "<calc>3*12</calc> = 35\nANSWER: 35"
    good = "<calc>3*12</calc> = 36\nANSWER: 36"
    trace = go(setup(bad, good, reliability_path=reliable()), REASON_Q)
    (d,) = decisions(trace)
    assert (d["trigger"], d["action"]) == (
        "calculator", "reask_with_calculator_results")
    assert "3*12" not in json.dumps(d) and trace.status == "ACCEPTED"


def test_verifier_failure_is_recorded_and_goes_to_a_person(
        setup, reliable):
    c = setup(GROUNDED, "not json", "still not json",
              reliability_path=reliable())
    trace = go(c, RISK_Q)
    assert trace.status == "HUMAN_REVIEW"
    assert decisions(trace)[-1]["decision"] == "stop"
    assert decisions(trace)[-1]["trigger"] == "verifier"


def test_insufficient_data_adds_checks_in_order(setup, tmp_path):
    c = setup(PLAIN, GROUNDED, verdict(),
              reliability_path=tmp_path / "no.json")
    trace = go(c, FAST_Q)
    assert [d["action"] for d in decisions(trace)] == [
        "add_retrieval_and_nli", "add_verifier"]
    assert [d["decision"] for d in decisions(trace)] == [
        "attempt", "add_check"]
    assert decisions(trace)[0]["to_graph"] == "grounded"
    assert decisions(trace)[1]["nodes"][-1] == "verify"
    assert trace.status == "RETURNED_UNVERIFIED"      # unchanged


def test_second_method_is_a_recorded_decision(setup, reliable):
    c = setup("ANSWER: 36", "ANSWER: 36.0", retriever=None,
              reliability_path=reliable(k=10, n=30, retriever=None))
    trace = go(c, REASON_Q)
    (d,) = decisions(trace)
    assert d["action"] == "different_method_attempt"
    assert d["from_graph"] == d["to_graph"] == "reason"


def test_a_tool_failure_falls_back_and_records_it(setup, reliable):
    c = setup(PLAIN, reliability_path=reliable())
    trace = go(c, "What is 7 / 0?")
    assert trace.escalations[0]["reason"] == "tool_failed"
    first = decisions(trace)[0]
    assert (first["trigger"], first["decision"]) == (
        "tool_failed", "attempt")
    assert first["from_graph"] == config.TOOL_GRAPH_NAME
    assert "calc_check" in first["nodes"]


# ---------------------------------------------------- budgets (in a run)
def test_call_budget_stops_before_the_over_budget_call(
        setup, reliable, configure, fake_backend):
    small_profile(configure, max_calls=1)
    trace = go(setup("ANSWER: NOT_FOUND", PLAIN,
                     reliability_path=reliable()), FAST_Q)
    assert trace.totals["reason"] == "budget_calls"
    assert trace.status == "RETURNED_UNVERIFIED"
    assert fake_backend.count == 1                    # never called again
    last = decisions(trace)[-1]
    assert last["decision"] == "stop" and last["stop_reason"] == (
        "budget_calls")
    assert last["left"]["calls"] == 0
    assert not [r for r in trace.node_runs if r.attempt == 2]


def test_the_rewrite_is_not_started_when_two_calls_are_not_left(
        setup, reliable, configure, fake_backend):
    small_profile(configure, max_calls=2)
    c = setup(GROUNDED, "rewritten", GROUNDED, nli=nli((0.0, 0.1)[0], 0.1),
              reliability_path=reliable())
    trace = go(c, GROUNDED_Q)
    assert trace.status != "ACCEPTED"
    assert fake_backend.count <= 2
    assert trace.totals["model_calls"] <= 2


def test_time_budget_in_the_planner_stops_safely(setup, reliable):
    ticks = iter([0, 0, 0, 0, 100, 100, 100, 100, 100, 100, 100, 100] + [
        100] * 400)
    c = setup("ANSWER: NOT_FOUND", PLAIN, reliability_path=reliable(),
              clock=lambda: next(ticks))
    trace = go(c, FAST_Q)
    assert trace.totals["reason"] == "budget_time"
    assert trace.status in ("RETURNED_UNVERIFIED", "HUMAN_REVIEW")


def test_step_budget_stops_before_a_new_attempt(setup, reliable,
                                                configure):
    configure(MAX_EXECUTION_STEPS=1)
    trace = go(setup("ANSWER: NOT_FOUND", PLAIN,
                     reliability_path=reliable()), FAST_Q)
    assert trace.totals["reason"] == "budget_steps"
    assert trace.status != "ACCEPTED"


def test_the_escalation_limit_is_recorded(setup, reliable, configure):
    small_profile(configure, max_escalations=0)
    trace = go(setup("ANSWER: NOT_FOUND", reliability_path=reliable()),
               FAST_Q)
    assert trace.totals["reason"] == "escalation_limit"
    (d,) = decisions(trace)
    assert d["decision"] == "stop" and d["stop_reason"] == (
        "escalation_limit")


def test_the_most_escalations_ever_run_is_the_limit(setup, reliable):
    trace = go(setup("junk", "junk2", "junk3", "junk4", "junk5",
                     reliability_path=reliable()), REASON_Q)
    assert len(trace.escalations) <= 2
    assert trace.totals["model_calls"] <= 5


# ---------------------------------------------------- safety in a run
def test_a_high_risk_request_stays_on_safe(setup, reliable):
    trace = go(setup(GROUNDED, GROUNDED, verdict(), verdict(),
                     nli=nli(0.9, 0.0), reliability_path=reliable()),
               RISK_Q)
    assert trace.status == "HUMAN_REVIEW"
    for d in decisions(trace):
        assert d["to_graph"] in (None, "safe")
        assert d["from_graph"] == "safe"
        if d["decision"] != "stop":
            assert {"retrieve", "llm_large", "nli_check", "verify"} <= set(
                d["nodes"])
    assert trace.totals["final_graph"] == "safe"


def test_a_run_never_repeats_an_attempt(setup, reliable):
    for script, text in ((("ANSWER: NOT_FOUND", PLAIN), FAST_Q),
                         (("junk", "junk2"), REASON_Q),
                         ((GROUNDED, GROUNDED), GROUNDED_Q)):
        trace = go(setup(*script, reliability_path=reliable()), text)
        signatures = [d["signature"] for d in decisions(trace)
                      if d["decision"] != "stop"]
        assert len(signatures) == len(set(signatures))


def test_nothing_is_recomposed_when_the_first_path_is_enough(setup,
                                                             reliable):
    trace = go(setup(PLAIN, reliability_path=reliable()), FAST_Q)
    assert trace.status == "ACCEPTED" and decisions(trace) == []


def test_recomposition_never_changes_routing_of_the_first_path(
        setup, reliable):
    trace = go(setup("ANSWER: NOT_FOUND", PLAIN,
                     reliability_path=reliable()), FAST_Q)
    assert trace.graph.name == "fast"
    assert trace.totals["composition"]["order"] == list(
        config.GRAPH_STEPS["fast"])


# ---------------------------------------------------- the page
def test_the_traces_page_lists_the_decisions():
    from streamlit.testing.v1 import AppTest
    rows = app.recomposition_rows([
        {"n": 1, "trigger": "format_not_found", "decision": "attempt",
         "action": "use_large_model", "from_graph": "fast",
         "to_graph": "reason", "stop_reason": None, "rationale": "r",
         "model_calls_needed": 1, "left": {"calls": 4}},
        "junk", {"n": 2, "decision": "stop"}])
    assert len(rows) == 2 and rows[0]["to"] == config.display_name("reason")
    assert rows[0]["stop reason"] == "-" and rows[1]["to"] == "-"
    assert app.recomposition_rows(None) == []
    assert AppTest                                    # harness available
