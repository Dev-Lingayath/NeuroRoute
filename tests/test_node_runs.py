"""Phase 1: per-node execution records and the composed graph in the API.

TEST DOUBLES ONLY: the fake model backend, a fake retriever and a fake
evidence scorer. They show the records are correct and consistent with
the graph; they say nothing about answer quality."""
from __future__ import annotations

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

import app
import config
import executor
import router
from test_api import BASE, _loopback  # noqa: F401
from test_app import fake_index, fake_search, this_computer_only  # noqa: F401
from test_executor import (GROUNDED, PLAIN, Retriever, nli,  # noqa: F401
                           nli_sequence, setup, verdict)
from test_executor_run import (FAST_Q, GREASON_Q, GROUNDED_Q, REASON_Q,  # noqa: F401
                               RISK_Q, go, reliable, small_profile)

OK, FAILED = config.NODE_OK, config.NODE_FAILED
SKIPPED, NOT_REACHED = config.NODE_SKIPPED, config.NODE_NOT_REACHED


def by_kind(trace, kind):
    return [r for r in trace.node_runs if r.kind == kind]


def one(trace, kind):
    runs = by_kind(trace, kind)
    assert len(runs) == 1, (kind, [r.kind for r in trace.node_runs])
    return runs[0]


def statuses(trace, attempt=None):
    return {r.kind: r.status for r in trace.node_runs
            if attempt is None or r.attempt == attempt}


# =================================================================
# Successful execution
# =================================================================
def test_fast_graph_records_every_node(setup):
    trace = go(setup(PLAIN, retriever=None), FAST_Q)
    assert [r.kind for r in trace.node_runs] == [
        "llm_small", "format_check", "calc_check"]
    assert statuses(trace) == {"llm_small": OK, "format_check": OK,
                               "calc_check": SKIPPED}
    llm = one(trace, "llm_small")
    assert llm.attempt == 1 and llm.escalation == 0 and llm.planned
    assert llm.output["model"] == "fake-small" and llm.output["reply_chars"]
    assert llm.input["prompt_chars"] > 0 and llm.error is None
    assert one(trace, "calc_check").reason == "no <calc> tags"


def test_grounded_graph_records_search_and_evidence(setup):
    trace = go(setup(GROUNDED, verdict(), nli=nli()), GROUNDED_Q)
    retrieve, llm = one(trace, "retrieve"), one(trace, "llm_small")
    assert retrieve.status == OK and retrieve.input["top_k"] == 3
    assert retrieve.output["ids"] == ["hb-1"]
    assert retrieve.output["top_score"] == 0.9
    assert llm.needs == ["retrieve"]
    assert one(trace, "nli_check").needs == ["llm_small", "retrieve"]
    assert one(trace, "nli_check").output["result"] == "pass"


def test_timings_are_ordered_and_non_negative(setup):
    trace = go(setup(GROUNDED), GROUNDED_Q)
    runs = [r for r in trace.node_runs if r.attempt == 1]
    assert all(r.ms >= 0 and r.started_ms >= 0 for r in runs)
    starts = [r.started_ms for r in runs]
    assert starts == sorted(starts)
    assert starts[0] <= starts[-1]


def test_records_hold_no_question_answer_or_passage_text(setup):
    trace = go(setup(GROUNDED), GROUNDED_Q)
    text = json.dumps([vars(r) for r in trace.node_runs])
    for secret in (GROUNDED_Q, "Visitors wear a badge", "ANSWER: Yes"):
        assert secret not in text


def test_tool_node_is_recorded(setup, fake_backend):
    trace = go(setup(), "What is 2 + 2?")
    assert [r.kind for r in trace.node_runs] == ["calc_tool",
                                                 "format_check"]
    tool = one(trace, "calc_tool")
    assert tool.status == OK and tool.output == {
        "expression": "2 + 2", "value": 4, "ok": True}
    assert fake_backend.count == 0
    assert trace.totals["final_nodes"] == [
        {"id": "calc_tool", "kind": "calc_tool", "needs": []},
        {"id": "format_check", "kind": "format_check",
         "needs": ["calc_tool"]}]


# =================================================================
# Failed execution
# =================================================================
def test_a_missing_search_component_fails_the_node_and_the_rest_is_not_reached(
        setup):
    trace = go(setup(GROUNDED, retriever=None), GROUNDED_Q)
    assert trace.status == "ERROR"
    retrieve = one(trace, "retrieve")
    assert retrieve.status == FAILED and retrieve.error == "retriever_unavailable"
    for kind in ("llm_small", "format_check", "nli_check", "calc_check"):
        run = one(trace, kind)
        assert run.status == NOT_REACHED and run.attempt == 0
        assert run.reason == "retriever_unavailable"


def test_a_failed_check_is_recorded_as_failed(setup):
    trace = go(setup("ANSWER: NOT_FOUND", PLAIN, retriever=None), FAST_Q)
    first = [r for r in by_kind(trace, "format_check") if r.attempt == 1][0]
    assert first.status == FAILED and first.output["code"] == "not_found"


def test_call_budget_failure_is_recorded(setup, configure):
    small_profile(configure, max_calls=0)
    trace = go(setup(PLAIN, retriever=None), FAST_Q)
    llm = one(trace, "llm_small")
    assert llm.status == FAILED and llm.error == "budget_calls"
    assert one(trace, "format_check").status == NOT_REACHED
    assert one(trace, "format_check").reason == "budget_calls"


def test_failed_tool_then_fallback(setup):
    trace = go(setup("ANSWER: Undefined", retriever=None), "What is 1 / 0?")
    tool = one(trace, "calc_tool")
    assert (tool.status, tool.error, tool.attempt) == (
        FAILED, "division by zero", 1)
    assert tool.output["ok"] is False
    llm = one(trace, "llm_small")
    assert llm.attempt == 2 and llm.escalation == 1 and not llm.planned
    assert one(trace, "calc_check").planned is False


# =================================================================
# Skipped nodes
# =================================================================
def test_verifier_is_skipped_after_a_failed_check(setup):
    trace = go(setup("ANSWER: NOT_FOUND", GROUNDED, verdict(),
                     allow_simulated_verification=True), RISK_Q)
    first = [r for r in by_kind(trace, "verify") if r.attempt == 1][0]
    assert first.status == SKIPPED
    assert first.reason == "an earlier check failed"
    assert first.output == {}


def test_nothing_to_check_is_skipped_not_passed(setup):
    trace = go(setup(PLAIN, retriever=None), FAST_Q)
    assert one(trace, "calc_check").status == SKIPPED


# =================================================================
# Escalation
# =================================================================
def test_escalation_reruns_nodes_in_a_new_attempt(setup, reliable):
    bad = "<calc>3*12</calc> = 35\nANSWER: 35"
    good = "<calc>3*12</calc> = 36\nANSWER: 36"
    trace = go(setup(bad, good, reliability_path=reliable()), REASON_Q)
    calc = by_kind(trace, "calc_check")
    assert [(r.attempt, r.escalation, r.status) for r in calc] == [
        (1, 0, FAILED), (2, 1, OK)]
    assert calc[0].output["code"] == "wrong_result"
    llms = by_kind(trace, "llm_large")
    assert [(r.attempt, r.escalation) for r in llms] == [(1, 0), (2, 1)]


def test_escalation_can_add_nodes_that_were_not_planned(setup):
    trace = go(setup(PLAIN, GROUNDED), FAST_Q)
    assert trace.graph.steps == ["llm_small", "format_check", "calc_check"]
    added = one(trace, "retrieve")
    assert added.planned is False and added.escalation == 1
    assert one(trace, "nli_check").planned is False
    kinds = [n["kind"] for n in trace.totals["final_nodes"]]
    assert "retrieve" in kinds and "nli_check" in kinds


def test_query_rewrite_is_recorded(setup):
    scores = nli_sequence((0.0, 0.1), (0.0, 0.9))     # unsupported, then ok
    trace = go(setup(GROUNDED, "a rewritten search", GROUNDED, nli=scores),
               GROUNDED_Q)
    assert trace.escalations[0]["action"] == (
        "rewrite_query_and_retrieve_more")
    rewrite = one(trace, "rewrite")
    assert rewrite.status == OK and rewrite.planned is False
    assert rewrite.escalation == 1 and rewrite.output["model"] == "fake-small"
    assert [r.attempt for r in by_kind(trace, "retrieve")] == [1, 2]


def test_verifier_only_escalation_records_the_verifier(setup):
    trace = go(setup(GROUNDED, verdict()), GROUNDED_Q)
    assert [e["action"] for e in trace.escalations] == ["add_verifier"]
    run = one(trace, "verify")
    assert (run.status, run.planned, run.escalation) == (OK, False, 1)
    assert run.output["kind"] == "llm" and run.output["reviews"] == 1
    assert set(run.needs) == {"llm_small", "format_check", "calc_check",
                              "nli_check"}


# =================================================================
# Graph consistency
# =================================================================
REQUESTS = [
    (FAST_Q, [PLAIN]), ("What is 2 + 2?", []), (GROUNDED_Q, [GROUNDED]),
    (REASON_Q, [PLAIN]), (GREASON_Q, [GROUNDED]),
    (RISK_Q, [GROUNDED, verdict()]), ("What is 1 / 0?", ["ANSWER: x"])]


@pytest.mark.parametrize("text,script", REQUESTS)
@pytest.mark.parametrize("dynamic", [True, False])
def test_records_agree_with_the_graph(setup, text, script, dynamic):
    trace = go(setup(*script, allow_simulated_verification=True), text,
               dynamic=dynamic)
    ids = {n["id"] for n in trace.totals["final_nodes"]}
    ids |= {n.id for n in trace.graph.nodes}
    runs = trace.node_runs
    assert runs and all(r.status in config.NODE_STATUSES for r in runs)
    assert {r.node for r in runs} <= ids
    assert {n.id for n in trace.graph.nodes} <= {r.node for r in runs}
    for r in runs:
        assert set(r.needs) <= ids
        assert (r.planned) == (r.kind in trace.graph.steps)
        if r.status in (OK, FAILED):
            for need in r.needs:        # a dependency ran first
                earlier = [d for d in runs if d.node == need
                           and d.status in (OK, FAILED, SKIPPED)
                           and d.attempt <= r.attempt
                           and d.started_ms <= r.started_ms]
                assert earlier, (r.node, need)


@pytest.mark.parametrize("name", ["fast", "grounded", "reason",
                                  "grounded_reason", "safe"])
def test_presets_carry_valid_node_lists(name):
    d = config.RouterDecision(
        modality="text", reasoning="multi" if name in (
            "reason", "grounded_reason") else "simple", reasoning_p=None,
        retrieval="yes" if name in ("grounded", "grounded_reason") else "no",
        retrieval_p=None, risk="high" if name == "safe" else "low",
        risk_category=None, risk_layer=None, s_pos=0.0, s_neg=0.0,
        numeric_cue=False)
    graph = router.compose(d)
    assert graph.composition == "preset" and graph.name == name
    assert [n.kind for n in graph.nodes] == config.GRAPH_STEPS[name]
    router.validate_graph(graph.nodes, high_risk=name == "safe")


def test_baseline_graph_has_nodes(setup, configure):
    configure(BASELINE_MODE_ENABLED=True)
    trace = executor.run_baseline(config.Query("b", FAST_Q),
                                  setup(PLAIN, retriever=None), "fast")
    assert [n.kind for n in trace.graph.nodes] == config.GRAPH_STEPS["fast"]
    assert [r.kind for r in trace.node_runs] == [
        "llm_small", "format_check", "calc_check"]


def test_routing_failure_has_no_node_records(setup):
    trace = go(setup(), "")                       # unsupported input
    assert trace.status == "UNSUPPORTED_INPUT" and trace.node_runs == []


# =================================================================
# Persistence
# =================================================================
def test_node_runs_are_stored_with_the_trace(setup):
    go(setup(PLAIN, retriever=None), FAST_Q)
    with sqlite3.connect(config.CALLS_DB_PATH) as conn:
        data = json.loads(conn.execute(
            "SELECT trace_json FROM traces").fetchone()[0])
    kinds = [r["kind"] for r in data["node_runs"]]
    assert kinds == ["llm_small", "format_check", "calc_check"]
    assert data["node_runs"][0]["status"] == OK


# =================================================================
# The API
# =================================================================
def client(**kw):
    return TestClient(app.create_api(**kw), base_url=BASE)


def test_query_response_carries_the_composed_graph_and_the_runs():
    body = client().post("/api/query", json={
        "question": "What is 2 + 2?"}).json()
    comp = body["composition"]
    assert comp["mode"] == "dynamic" and body["graph"]["id"] == "tool"
    assert [n["kind"] for n in comp["nodes"]] == ["calc_tool",
                                                  "format_check"]
    assert comp["nodes"][1]["needs"] == ["calc_tool"]
    assert comp["nodes"][0]["label"] == "Calculator tool"
    assert [r["kind"] for r in comp["runs"]] == ["calc_tool",
                                                 "format_check"]
    run = comp["runs"][0]
    assert run["status"] == "succeeded" and run["ms"] >= 0
    assert run["output"]["value"] == 4
    assert [n["kind"] for n in comp["final_nodes"]] == [
        "calc_tool", "format_check"]


@pytest.mark.parametrize("index", range(4))
def test_scenarios_expose_consistent_graphs(index):
    scenario = list(app.SCENARIOS)[index]
    body = client().post("/api/query", json={
        "question": app.SCENARIOS[scenario].question,
        "scenario_id": scenario}).json()
    comp = body["composition"]
    assert [n["kind"] for n in comp["nodes"]] == config.GRAPH_STEPS[
        body["graph"]["id"]]
    ids = {n["id"] for n in comp["final_nodes"]} | {
        n["id"] for n in comp["nodes"]}
    assert {r["node"] for r in comp["runs"]} <= ids
    assert {n["id"] for n in comp["nodes"]} <= {r["node"] for r in
                                                comp["runs"]}


def test_node_catalogue_matches_the_engine_and_the_catalogue():
    api = client()
    nodes = api.get("/api/graphs/nodes").json()["graphs"]
    catalogue = api.get("/api/graphs").json()["graphs"]
    assert [g["id"] for g in nodes] == [g["id"] for g in catalogue] + ["tool"]
    for graph in nodes:
        if graph["preset"]:
            assert graph["order"] == config.GRAPH_STEPS[graph["id"]]
        else:
            assert graph["order"] == list(router.TOOL_STEPS)
        ids = {n["id"] for n in graph["nodes"]}
        assert all(set(n["needs"]) <= ids for n in graph["nodes"])
    assert [g["preset"] for g in nodes] == [True] * 5 + [False]
