"""One canonical node order (config.NODE_ORDER) for the composed graph, the
path finally taken, the node records and the API.

TEST DOUBLES ONLY: the fake model backend, a fake retriever and a fake
evidence scorer. They show the ordering and the early-stop records are
consistent; they say nothing about answer quality."""
from __future__ import annotations

import itertools

import pytest
from fastapi.testclient import TestClient

import app
import config
import router
from test_api import BASE, _loopback  # noqa: F401
from test_app import fake_index, fake_search, this_computer_only  # noqa: F401
from test_executor import (GROUNDED, PLAIN, Retriever, nli,  # noqa: F401
                           nli_sequence, setup, verdict)
from test_executor_run import (FAST_Q, GREASON_Q, GROUNDED_Q, REASON_Q,  # noqa: F401
                               RISK_Q, go, reliable, small_profile)

RANK = {kind: i for i, kind in enumerate(config.NODE_ORDER)}

# graph name -> (question, scripted replies, extra Components arguments)
GRAPHS = {
    "fast": (FAST_Q, [PLAIN], {}),
    "reason": (REASON_Q, [PLAIN], {}),
    "tool": ("What is 2 + 2?", [], {}),
    "grounded": (GROUNDED_Q, [GROUNDED], {}),
    "grounded_reason": (GREASON_Q, [GROUNDED], {}),
    "safe": (RISK_Q, [GROUNDED, verdict()],
             {"allow_simulated_verification": True}),
}


def run_graph(setup, reliable, name, **kw):
    text, script, extra = GRAPHS[name]
    return go(setup(*script, reliability_path=reliable(), **extra), text,
              **kw)


def kinds_of(nodes):
    return [n["kind"] if isinstance(n, dict) else n.kind for n in nodes]


# =================================================================
# The order is defined once and every graph definition follows it
# =================================================================
def test_node_order_covers_every_kind_once():
    assert sorted(config.NODE_ORDER) == sorted(config.NODE_KINDS)
    assert len(set(config.NODE_ORDER)) == len(config.NODE_ORDER)
    assert config.NODE_ORDER[-4:] == ("format_check", "calc_check",
                                      "nli_check", "verify")


@pytest.mark.parametrize("name", list(config.GRAPH_STEPS))
def test_every_preset_is_stored_in_canonical_order(name):
    steps = config.GRAPH_STEPS[name]
    assert steps == config.canonical_steps(steps)
    assert steps == [k for k in config.NODE_ORDER if k in steps]


def test_canonical_steps_is_stable_and_total():
    assert config.canonical_steps(["verify", "nli_check", "calc_check",
                                   "format_check", "llm_large",
                                   "retrieve"]) == [
        "retrieve", "llm_large", "format_check", "calc_check", "nli_check",
        "verify"]
    assert config.canonical_steps(["x", "format_check", "y"]) == [
        "format_check", "x", "y"]            # unknown kinds last, in order


@pytest.mark.parametrize("name", list(config.GRAPH_STEPS))
def test_no_node_precedes_anything_it_needs(name):
    nodes = router.build_nodes(config.GRAPH_STEPS[name])
    for node in nodes:
        assert all(RANK[need] < RANK[node.kind] for need in node.needs)


@pytest.mark.parametrize("name", list(config.GRAPH_STEPS))
def test_the_input_order_cannot_change_the_result(name):
    steps = config.GRAPH_STEPS[name]
    nodes = router.build_nodes(steps)
    for shuffled in (list(reversed(steps)), steps[1:] + steps[:1]):
        assert router.build_nodes(shuffled) == nodes
    for shuffled in (list(reversed(nodes)), nodes[2:] + nodes[:2]):
        assert [n.kind for n in router.execution_order(shuffled)] == steps


# =================================================================
# Declared, final, recorded and API order agree for every graph
# =================================================================
def assert_one_order(trace):
    declared = list(trace.graph.steps)
    api = app.composition_out(trace)
    ran = [r.kind for r in trace.node_runs if r.attempt == 1]
    assert declared == config.canonical_steps(declared)
    assert declared == kinds_of(trace.graph.nodes)
    assert declared == trace.totals["composition"]["order"]
    assert declared == kinds_of(trace.totals["final_nodes"])
    assert declared == ran                          # actual run order
    assert declared == kinds_of(api.nodes) == kinds_of(api.final_nodes)
    assert declared == [r.kind for r in api.runs if r.attempt == 1]


@pytest.mark.parametrize("name", list(GRAPHS))
def test_all_orders_agree_for_every_graph(setup, reliable, name):
    trace = run_graph(setup, reliable, name)
    assert trace.graph.name == name and not trace.escalations
    assert_one_order(trace)


@pytest.mark.parametrize("name", [n for n in GRAPHS if n != "tool"])
def test_all_orders_agree_on_the_preset_path(setup, reliable, name):
    trace = run_graph(setup, reliable, name, dynamic=False)
    assert trace.graph.composition == "preset" and not trace.escalations
    assert_one_order(trace)


def test_grounded_graphs_run_the_calculator_check_before_the_evidence_check(
        setup, reliable):
    for name in ("grounded", "grounded_reason", "safe"):
        trace = run_graph(setup, reliable, name)
        order = [r.kind for r in trace.node_runs]
        assert order.index("calc_check") < order.index("nli_check"), name


def test_dependencies_ran_before_their_dependents(setup, reliable):
    for name in GRAPHS:
        trace = run_graph(setup, reliable, name)
        seen = []
        for r in trace.node_runs:
            assert set(r.needs) <= set(seen), (name, r.kind)
            seen.append(r.kind)


@pytest.mark.parametrize("script,question", [
    ([PLAIN, GROUNDED], FAST_Q),
    ([GROUNDED, "better words", GROUNDED], GROUNDED_Q)])
def test_every_attempt_after_an_escalation_stays_in_order(setup, script,
                                                           question):
    scores = nli_sequence((0.0, 0.1), (0.0, 0.9), (0.0, 0.9))
    trace = go(setup(*script, nli=scores), question)
    assert trace.escalations
    final = kinds_of(trace.totals["final_nodes"])
    assert final == config.canonical_steps(final)
    for attempt in {r.attempt for r in trace.node_runs if r.attempt}:
        run = [r.kind for r in trace.node_runs
               if r.attempt == attempt and r.kind in RANK]
        assert [RANK[k] for k in run] == sorted(RANK[k] for k in run)
    ordered = [r.kind for r in trace.node_runs if r.status == "not_reached"]
    assert ordered == config.canonical_steps(ordered)


# =================================================================
# A request that ends early
# =================================================================
def test_ending_between_the_independent_checks(setup, configure):
    """Three trace steps are used (route, search, model); the evidence
    check is refused by the step budget AFTER the format and calculator
    checks ran."""
    configure(MAX_EXECUTION_STEPS=3)
    trace = go(setup(GROUNDED), GROUNDED_Q)
    assert trace.totals["reason"] == "budget_steps"
    got = [(r.kind, r.status) for r in trace.node_runs]
    assert got == [("retrieve", "succeeded"), ("llm_small", "succeeded"),
                   ("format_check", "succeeded"),
                   ("calc_check", "skipped"), ("nli_check", "failed")]
    assert trace.node_runs[-1].error == "budget_steps"
    assert [r.kind for r in trace.node_runs] == list(trace.graph.steps)


def test_safe_graph_ending_before_the_verifier(setup, configure):
    configure(MAX_EXECUTION_STEPS=3)
    trace = go(setup(GROUNDED, verdict(),
                     allow_simulated_verification=True), RISK_Q)
    assert (trace.status, trace.totals["reason"]) == (
        "HUMAN_REVIEW", "budget_steps")
    got = [(r.kind, r.status) for r in trace.node_runs]
    assert got == [("retrieve", "succeeded"), ("llm_large", "succeeded"),
                   ("format_check", "succeeded"),
                   ("calc_check", "skipped"), ("nli_check", "failed"),
                   ("verify", "not_reached")]
    verify = trace.node_runs[-1]
    assert (verify.attempt, verify.reason, verify.planned) == (
        0, "budget_steps", True)
    assert [r.kind for r in trace.node_runs] == list(trace.graph.steps)


def test_call_budget_leaves_the_rest_not_reached_in_order(setup, configure):
    small_profile(configure, max_calls=0)
    trace = go(setup(GROUNDED, verdict(),
                     allow_simulated_verification=True), RISK_Q)
    got = [(r.kind, r.status, r.reason or r.error) for r in trace.node_runs]
    assert got == [
        ("retrieve", "succeeded", None),
        ("llm_large", "failed", "budget_calls"),
        ("format_check", "not_reached", "budget_calls"),
        ("calc_check", "not_reached", "budget_calls"),
        ("nli_check", "not_reached", "budget_calls"),
        ("verify", "not_reached", "budget_calls")]
    assert all(r.attempt == 0 for r in trace.node_runs
               if r.status == "not_reached")
    assert [r.kind for r in trace.node_runs] == list(trace.graph.steps)


def test_time_budget_stops_before_the_first_node(setup):
    clock = itertools.count(0, 100).__next__
    trace = go(setup(GROUNDED, clock=clock), GROUNDED_Q)
    got = [(r.kind, r.status) for r in trace.node_runs]
    assert got == [("retrieve", "failed"), ("llm_small", "not_reached"),
                   ("format_check", "not_reached"),
                   ("calc_check", "not_reached"),
                   ("nli_check", "not_reached")]
    assert trace.node_runs[0].error == "budget_time"
    assert {r.reason for r in trace.node_runs[1:]} == {"budget_time"}


def test_a_failed_tool_then_the_model_path_stays_in_order(setup):
    trace = go(setup("ANSWER: x", retriever=None), "What is 1 / 0?")
    final = kinds_of(trace.totals["final_nodes"])
    assert final == ["llm_small", "format_check", "calc_check"]
    second = [r.kind for r in trace.node_runs if r.attempt == 2]
    assert second == final
    assert [r.kind for r in trace.node_runs if r.attempt == 1] == [
        "calc_tool"]


# =================================================================
# Old and odd traces stay safe to handle
# =================================================================
def old_trace(steps):
    graph = config.Graph("grounded", list(steps), 3, 2, 5, 20)   # no nodes
    trace = config.Trace("old", config.Query("q", "What?"))
    trace.graph, trace.status = graph, "RETURNED_UNVERIFIED"
    return trace


def test_an_old_trace_without_node_runs_or_nodes():
    old_order = ["retrieve", "llm_small", "format_check", "nli_check",
                 "calc_check"]           # the order used before this fix
    out = app.composition_out(old_trace(old_order))
    assert kinds_of(out.nodes) == config.canonical_steps(old_order)
    assert kinds_of(out.final_nodes) == kinds_of(out.nodes)
    assert out.runs == []


def test_a_trace_with_unknown_step_kinds_does_not_raise():
    out = app.composition_out(old_trace(["legacy_step", "llm_small"]))
    assert out.nodes == [] and out.runs == []


def test_a_trace_dict_without_node_runs_loads():
    import dataclasses
    data = dataclasses.asdict(config.Trace("old", config.Query("q", "x")))
    data.pop("node_runs")
    assert config.Trace(**data).node_runs == []


# =================================================================
# The API
# =================================================================
def test_api_orders_are_canonical():
    api = TestClient(app.create_api(), base_url=BASE)
    for graph in api.get("/api/graphs/nodes").json()["graphs"]:
        assert graph["order"] == config.canonical_steps(graph["order"])
        assert [n["id"] for n in graph["nodes"]] == graph["order"]
    for scenario in app.SCENARIOS:
        body = api.post("/api/query", json={
            "question": app.SCENARIOS[scenario].question,
            "scenario_id": scenario}).json()["composition"]
        declared = [n["kind"] for n in body["nodes"]]
        assert declared == config.canonical_steps(declared)
        assert [n["kind"] for n in body["final_nodes"]] == [
            n["kind"] for n in body["nodes"]] or body["runs"]
        first = [r["kind"] for r in body["runs"] if r["attempt"] == 1]
        assert first == [k for k in declared if k in first]
