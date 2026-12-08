"""Phase 3: the composed graph is the execution plan.

TEST DOUBLES ONLY: the fake model backend, a fake retriever, a fake
evidence scorer and scripted verifier replies. They show that the
executor walks the graph it was given, checks dependencies, refuses what
it cannot run and records what really happened. They say nothing about
answer quality."""
from __future__ import annotations

import pytest

import config
import executor
import llm_client
import router
from test_executor import (GROUNDED, PLAIN, Retriever, execution,  # noqa: F401
                           nli, nli_sequence, setup, verdict)
from test_executor_run import (FAST_Q, GREASON_Q, GROUNDED_Q,  # noqa: F401
                               REASON_Q, RISK_Q, go, reliable,
                               small_profile)

OK, FAILED = config.NODE_OK, config.NODE_FAILED
SKIPPED, NOT_REACHED = config.NODE_SKIPPED, config.NODE_NOT_REACHED
N = config.GraphNode


def records(trace, attempt):
    """The nodes walked in one attempt, before any later escalation added
    a node to it (the add-verifier step reuses attempt 1)."""
    first_pass = [r for r in trace.node_runs if r.attempt == attempt]
    low = min((r.escalation for r in first_pass), default=0)
    return [r for r in first_pass if r.escalation == low]


def kinds(runs):
    return [r.kind for r in runs]


def custom(monkeypatch, nodes, name="fast", **limits):
    """Make the router hand the executor THIS graph."""
    base = dict(top_k=3, max_escalations=0, max_calls=5, max_seconds=20)
    base.update(limits)
    graph = config.Graph(
        name, [n.kind for n in nodes], base["top_k"],
        base["max_escalations"], base["max_calls"], base["max_seconds"],
        composition="dynamic", nodes=list(nodes))
    monkeypatch.setattr(router, "compose_dynamic",
                        lambda *args, **kwargs: graph)
    return graph


def test_registry_has_one_handler_per_node_kind():
    assert set(executor.NODE_HANDLERS) == set(config.NODE_KINDS)
    assert all(callable(h) for h in executor.NODE_HANDLERS.values())
    # No handler for anything that is not built.
    assert not {"vision", "vision_extract", "audio", "rewrite"} & set(
        executor.NODE_HANDLERS)


# =================================================================
# The first attempt runs exactly the composed graph, every graph
# =================================================================
GRAPHS = [
    ("fast", FAST_Q, [PLAIN]),
    ("grounded", GROUNDED_Q, [GROUNDED]),
    ("reason", REASON_Q, [PLAIN]),
    ("grounded_reason", GREASON_Q, [GROUNDED]),
    ("safe", RISK_Q, [GROUNDED, verdict()]),
    ("tool", "What is 2 + 2?", []),
]


@pytest.mark.parametrize("name,text,script", GRAPHS)
def test_first_attempt_runs_exactly_the_composed_nodes(setup, name, text,
                                                       script):
    trace = go(setup(*script), text)
    graph = trace.graph
    assert trace.graph.name == (name if name != "tool" else graph.name)
    wanted = [n.id for n in router.execution_order(graph.nodes)]
    first = records(trace, 1)
    assert kinds(first) == wanted               # the declared order
    assert kinds(first) == trace.totals["composition"]["order"]
    assert all(r.status != NOT_REACHED for r in first)
    assert all(r.planned for r in first)
    # Dependencies: every node ran after the nodes it needs.
    seen: set = set()
    for run in first:
        assert set(run.needs) <= seen, (run.kind, run.needs)
        seen.add(run.kind)


@pytest.mark.parametrize("name,text,script", GRAPHS)
def test_every_declared_node_has_a_real_record(setup, name, text, script):
    trace = go(setup(*script), text)
    final = trace.totals["final_nodes"]
    recorded = {r.kind for r in trace.node_runs}
    assert {n["kind"] for n in final} <= recorded
    for node in final:                          # needs point inside
        assert set(node["needs"]) <= {n["id"] for n in final}


def test_the_calculator_graph_runs_a_tool_node_and_no_model(setup,
                                                            fake_backend):
    trace = go(setup(), "What is 2 + 2?")
    assert kinds(records(trace, 1)) == ["calc_tool", "format_check"]
    assert fake_backend.count == 0
    tool = [r for r in trace.node_runs if r.kind == "calc_tool"][0]
    assert tool.status == OK and tool.output["value"] == 4
    assert trace.checks["calculator"].reason == "not in this graph"
    assert trace.answer == "4"


# =================================================================
# The graph is the authority, not a fixed flow
# =================================================================
def test_a_smaller_composed_graph_runs_only_its_own_nodes(
        setup, monkeypatch, fake_backend):
    nodes = router.build_nodes(["llm_small", "format_check"])
    graph = custom(monkeypatch, nodes)
    trace = go(setup(PLAIN), FAST_Q)
    assert kinds(records(trace, 1)) == ["llm_small", "format_check"]
    assert trace.checks["calculator"].status == "n/a"
    assert trace.checks["calculator"].reason == "not in this graph"
    assert "calc_check" not in kinds(trace.node_runs)
    assert [n["kind"] for n in trace.totals["final_nodes"]] == [
        "llm_small", "format_check"]
    assert trace.graph.nodes == graph.nodes


def test_node_list_order_does_not_change_the_execution_order(
        setup, monkeypatch):
    nodes = list(reversed(router.build_nodes(
        ["llm_small", "format_check", "calc_check"])))
    custom(monkeypatch, nodes)
    trace = go(setup(PLAIN), FAST_Q)
    assert kinds(records(trace, 1)) == [
        "llm_small", "format_check", "calc_check"]


def test_a_node_the_graph_lacks_is_not_run(setup, monkeypatch):
    custom(monkeypatch, router.build_nodes(
        ["retrieve", "llm_small", "format_check"]))
    trace = go(setup(GROUNDED), GROUNDED_Q)
    assert kinds(records(trace, 1)) == [
        "retrieve", "llm_small", "format_check"]
    assert trace.checks["nli"].reason == "not in this graph"
    assert trace.checks["calculator"].reason == "not in this graph"


# =================================================================
# Dependencies: a failed prerequisite skips the node, never runs it
# =================================================================
def failing(kind):
    def handler(run, walk, node, rec):
        return executor.NodeResult(FAILED, {"result": "fail"},
                                   error="forced")
    return handler


def test_verify_is_skipped_when_a_check_it_needs_failed(
        setup, monkeypatch, fake_backend):
    monkeypatch.setitem(executor.NODE_HANDLERS, "nli_check",
                        failing("nli_check"))
    run, state, trace = execution(setup(GROUNDED, verdict()), "safe")
    run.attempt(state)
    by = {r.kind: r for r in trace.node_runs}
    assert by["nli_check"].status == FAILED
    assert by["verify"].status == SKIPPED
    assert by["verify"].reason == "an earlier check failed"
    assert fake_backend.count == 1                  # the verifier never ran
    # The checks that do not depend on the failed one still ran.
    assert by["format_check"].status == OK
    assert by["calc_check"].status in (OK, SKIPPED)


def test_a_skipped_node_passes_the_block_on(setup, monkeypatch):
    """calc_check needs format_check here, and format_check fails."""
    nodes = [N("llm_small", "llm_small", ()),
             N("format_check", "format_check", ("llm_small",)),
             N("calc_check", "calc_check", ("format_check",))]
    monkeypatch.setitem(executor.NODE_HANDLERS, "format_check",
                        failing("format_check"))
    graph = config.Graph("fast", [n.kind for n in nodes], 3, 0, 5, 20,
                         composition="dynamic", nodes=nodes)
    query = config.Query("q", FAST_Q)
    trace = config.Trace("r", query)
    run = executor.Execution(setup(PLAIN), graph, query, trace,
                             executor.AnswerExpectation())
    run.attempt(executor.State.from_graph(graph, FAST_Q))
    by = {r.kind: r for r in trace.node_runs}
    assert by["format_check"].status == FAILED
    assert by["calc_check"].status == SKIPPED
    assert by["calc_check"].reason == "an earlier check failed"


def test_a_skipped_check_with_nothing_to_check_does_not_block_verify(
        setup):
    """n/a is not a failure: verify still runs."""
    trace = go(setup(GROUNDED, verdict()), RISK_Q)
    by = {r.kind: r for r in records(trace, 1)}
    assert by["calc_check"].status == SKIPPED       # no <calc> tags
    assert by["verify"].status == OK


def test_a_real_failed_check_skips_the_verifier_end_to_end(
        setup, fake_backend):
    trace = go(setup("ANSWER: NOT_FOUND", "ANSWER: NOT_FOUND"), RISK_Q)
    first = {r.kind: r for r in records(trace, 1)}
    assert first["format_check"].status == FAILED
    assert first["verify"].status == SKIPPED
    assert trace.status == "HUMAN_REVIEW"


# =================================================================
# Failure, early termination and budgets
# =================================================================
def test_a_failed_model_node_stops_the_walk(setup):
    trace = go(setup(llm_client.LLMError("fake failure")), FAST_Q)
    assert trace.status == "ERROR"
    by = {r.kind: r for r in trace.node_runs}
    assert by["llm_small"].status == FAILED
    assert by["llm_small"].error == "LLMError"
    for kind in ("format_check", "calc_check"):
        assert by[kind].status == NOT_REACHED and by[kind].attempt == 0
        assert by[kind].reason == "llm_error"


def test_a_failed_search_stops_before_the_model(setup, fake_backend):
    trace = go(setup(GROUNDED, retriever=None), GROUNDED_Q)
    by = {r.kind: r for r in trace.node_runs}
    assert by["retrieve"].status == FAILED
    assert by["llm_small"].status == NOT_REACHED
    assert fake_backend.count == 0


def test_the_step_limit_ends_the_walk_and_marks_the_rest(setup, configure):
    configure(MAX_EXECUTION_STEPS=1)        # the route step uses it up
    trace = go(setup(GROUNDED), GROUNDED_Q)
    by = {r.kind: r for r in trace.node_runs}
    assert by["retrieve"].status == FAILED
    assert by["retrieve"].error == "budget_steps"
    assert all(by[k].status == NOT_REACHED for k in
               ("llm_small", "format_check", "nli_check", "calc_check"))
    assert trace.totals["reason"] == "budget_steps"


def test_the_call_limit_ends_the_walk(setup, configure, fake_backend):
    small_profile(configure, max_calls=0)
    trace = go(setup(PLAIN), FAST_Q)
    by = {r.kind: r for r in trace.node_runs}
    assert by["llm_small"].error == "budget_calls"
    assert by["format_check"].status == NOT_REACHED
    assert fake_backend.count == 0 and trace.totals["reason"] == (
        "budget_calls")


def test_the_time_limit_ends_the_walk(setup, configure):
    small_profile(configure, max_seconds=0)
    trace = go(setup(GROUNDED), GROUNDED_Q)
    by = {r.kind: r for r in trace.node_runs}
    assert by["retrieve"].error == "budget_time"
    assert by["llm_small"].status == NOT_REACHED


def test_a_request_can_end_between_independent_checks(setup, configure):
    """The step limit allows the search, the model and the format check,
    then stops at the evidence check; the calculator check, which does
    not use the budget, has already run."""
    configure(MAX_EXECUTION_STEPS=3)    # route, search, model: then none
    trace = go(setup(GROUNDED), GROUNDED_Q)
    by = {r.kind: r for r in trace.node_runs}
    assert by["llm_small"].status == OK
    assert by["format_check"].status == OK
    assert by["calc_check"].status == SKIPPED
    assert by["nli_check"].status == FAILED
    assert by["nli_check"].error == "budget_steps"
    assert trace.totals["reason"] == "budget_steps"
    order = [r.kind for r in trace.node_runs]
    assert order == config.canonical_steps(order)


# =================================================================
# Refusals before anything runs
# =================================================================
def test_an_unknown_node_kind_is_refused_before_any_node_runs(
        setup, monkeypatch, fake_backend):
    nodes = router.build_nodes(["llm_small", "format_check"]) + [
        N("mystery", "mystery", ())]
    custom(monkeypatch, nodes)
    trace = go(setup(PLAIN), FAST_Q)
    assert trace.status == "ERROR"
    assert trace.totals["reason"] == "unknown_node_kind"
    by = {r.kind: r for r in trace.node_runs}
    assert by["mystery"].status == FAILED
    assert by["mystery"].error == "unknown_node_kind"
    assert by["llm_small"].status == NOT_REACHED
    assert by["format_check"].status == NOT_REACHED
    assert fake_backend.count == 0              # nothing was run


@pytest.mark.parametrize("broken", [
    [N("llm_small", "llm_small", ()),
     N("format_check", "format_check", ("ghost",))],
    [N("llm_small", "llm_small", ()),
     N("format_check", "format_check", ("calc_check",)),
     N("calc_check", "calc_check", ("format_check",))],
    [N("llm_small", "llm_small", ()), N("llm_large", "llm_large", ()),
     N("format_check", "format_check", ("llm_small",))],
    [N("format_check", "format_check", ())],
    [N("llm_small", "llm_small", ()), N("llm_small", "llm_small", ())],
])
def test_an_invalid_graph_is_refused_and_nothing_runs(
        setup, monkeypatch, fake_backend, broken):
    custom(monkeypatch, broken)
    trace = go(setup(PLAIN), FAST_Q)
    assert trace.status == "ERROR"
    assert trace.totals["reason"] == "invalid_graph"
    assert fake_backend.count == 0
    assert all(r.status == NOT_REACHED for r in trace.node_runs)


def test_a_node_never_runs_twice_in_one_attempt(setup):
    run, state, trace = execution(setup(PLAIN), "fast")
    run.attempt(state)
    first = kinds(trace.node_runs)
    assert len(first) == len(set(first))
    assert run.attempt(state) is None            # the same call again
    again = [r for r in trace.node_runs if r.attempt == 2]
    assert [(r.kind, r.status, r.reason) for r in again] == [
        ("llm_small", SKIPPED, "identical call already made")]


# =================================================================
# Escalation and retry walk a rebuilt graph
# =================================================================
def test_an_escalation_walks_the_graph_the_router_composes_for_it(
        setup, reliable, configure):
    configure(RETRIEVAL_CUTOFF=None)    # the large-model path
    trace = go(setup("ANSWER: NOT_FOUND", PLAIN,
                     reliability_path=reliable()), FAST_Q)
    assert trace.escalations[0]["action"] == "use_large_model"
    first, second = records(trace, 1), records(trace, 2)
    assert kinds(first) == trace.totals["composition"]["order"]
    assert kinds(first) == ["llm_small", "format_check", "calc_check"]
    assert kinds(second) == [n.kind for n in router.build_nodes(
        ["llm_large", "format_check", "calc_check"])]
    large = [r for r in second if r.kind == "llm_large"][0]
    assert large.planned is False and large.escalation == 1
    assert [n["kind"] for n in trace.totals["final_nodes"]] == kinds(second)


def test_a_retry_with_the_same_state_walks_the_same_graph(setup):
    bad = "<calc>3*12</calc> = 35\nANSWER: 35"
    good = "<calc>3*12</calc> = 36\nANSWER: 36"
    trace = go(setup(bad, good), REASON_Q)
    assert kinds(records(trace, 1)) == kinds(records(trace, 2))
    assert [r.planned for r in records(trace, 2)] == [True] * 3
    assert [r.status for r in records(trace, 1)
            if r.kind == "calc_check"] == [FAILED]


def test_add_verifier_runs_only_the_verifier_on_the_same_answer(
        setup, fake_backend):
    trace = go(setup(GROUNDED, verdict()), GROUNDED_Q)
    assert [e["action"] for e in trace.escalations] == ["add_verifier"]
    after = [r for r in trace.node_runs if r.escalation == 1]
    assert kinds(after) == ["verify"]
    assert after[0].attempt == 1 and after[0].planned is False
    assert fake_backend.count == 2              # the answer, one review


def test_a_tool_failure_falls_back_to_a_model_and_records_both(
        setup, monkeypatch):
    custom(monkeypatch, router.build_nodes(["calc_tool", "format_check"]),
           name="tool", max_escalations=2)
    trace = go(setup(PLAIN), "hello there")
    by1 = {r.kind: r for r in records(trace, 1)}
    assert by1["calc_tool"].status == FAILED
    assert by1["calc_tool"].output["ok"] is False
    assert "format_check" not in by1             # the walk stopped there
    assert trace.escalations[0]["reason"] == "tool_failed"
    assert trace.escalations[0]["action"] == "use_small_model"
    assert kinds(records(trace, 2)) == [
        "llm_small", "format_check", "calc_check"]
    assert all(r.planned is False for r in records(trace, 2)
               if r.kind == "llm_small")


# =================================================================
# The trace, the API and the page describe what was executed
# =================================================================
@pytest.mark.parametrize("name,text,script", GRAPHS)
def test_the_api_composition_matches_the_executed_nodes(setup, name, text,
                                                        script):
    import app

    trace = go(setup(*script), text)
    comp = app.composition_out(trace)
    assert [n.kind for n in comp.nodes] == list(trace.graph.steps)
    assert [n.kind for n in comp.final_nodes] == [
        n["kind"] for n in trace.totals["final_nodes"]]
    ran = {r.kind for r in comp.runs if r.status != NOT_REACHED}
    assert ran <= {n.kind for n in comp.final_nodes} | {
        n.kind for n in comp.nodes} | {"rewrite"}


def test_baseline_and_calibration_walk_the_same_graphs(setup, configure):
    configure(BASELINE_MODE_ENABLED=True)
    trace = executor.run_baseline(
        config.Query("q", GROUNDED_Q), setup(GROUNDED), "grounded")
    assert kinds(records(trace, 1)) == [
        "retrieve", "llm_small", "format_check", "calc_check", "nli_check"]
    assert trace.totals["mode"] == "baseline"
