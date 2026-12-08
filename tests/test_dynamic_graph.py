"""Dynamic graph composition and the calculator tool node.

TEST DOUBLES ONLY: the fake model backend from conftest.py, a fake
retriever and a fake evidence scorer. No real model, search index or
network runs here, so these tests show that the composition, validation
and control logic works. They say nothing about answer quality.
"""
from __future__ import annotations

import itertools
import os

import pytest

import app
import config
import executor
import router
from test_app import fake_index, fake_search  # noqa: F401
from test_executor import (GROUNDED, PLAIN, Retriever, nli,  # noqa: F401
                           setup, verdict)
from test_executor_run import (FAST_Q, GREASON_Q, GROUNDED_Q, REASON_Q,
                               RISK_Q, go, small_profile)

N = config.GraphNode


def decision(**changes):
    values = dict(modality="text", reasoning="simple", reasoning_p=None,
                  retrieval="no", retrieval_p=None, risk="low",
                  risk_category=None, risk_layer=None, s_pos=0.0,
                  s_neg=0.0, numeric_cue=False)
    values.update(changes)
    return config.RouterDecision(**values)


def kinds(trace):
    return [n.kind for n in trace.graph.nodes]


def step_names(trace):
    return [s.node for s in trace.steps]


# =================================================================
# extract_arithmetic: a syntax filter, never a word-problem parser
# =================================================================
@pytest.mark.parametrize("text,expr", [
    ("What is 2 + 2?", "2 + 2"),
    ("what's 15 * 3 + 4", "15 * 3 + 4"),
    ("Calculate (3+4)*5 =", "(3+4)*5"),
    ("12 x 4", "12*4"),
    ("What is 9 × 8?", "9 * 8"),
    ("compute 10 ÷ 4", "10 / 4"),
    ("What is 2 ^ 5?", "2 ** 5"),
    ("7 / 2", "7 / 2")])
def test_arithmetic_is_extracted(text, expr):
    assert router.extract_arithmetic(text) == expr


@pytest.mark.parametrize("text", [
    "I buy 3 boxes of 12 eggs and use 5. How many are left?",
    "What is the capital of France?",
    "What is 2 + 2 and who wrote Hamlet?",
    "2 + 2; import os",
    "__import__('os').system('dir')",
    "What is 5?", "42", "", "What is " + "9 + " * 100 + "9?"])
def test_non_arithmetic_is_not_extracted(text):
    assert router.extract_arithmetic(text) is None


# =================================================================
# 1. Simple arithmetic: tool node, nothing else
# =================================================================
def test_arithmetic_uses_the_tool_and_nothing_else(setup, fake_backend):
    retriever = Retriever()
    trace = go(setup(retriever=retriever), "What is 2 + 2?")
    assert trace.graph.name == "tool"
    assert kinds(trace) == ["calc_tool", "format_check"]
    assert step_names(trace) == ["route", "calc_tool"]
    assert trace.answer == "4"
    assert fake_backend.count == 0 and trace.totals["model_calls"] == 0
    assert retriever.calls == []                       # no retrieval
    assert trace.checks["nli"].status == "n/a"         # no evidence check
    assert trace.checks["verifier"].status == "n/a"    # no verification
    assert trace.checks["calculator"].reason == "not in this graph"
    assert trace.status == "RETURNED_UNVERIFIED"       # no reliability data
    assert trace.totals["reason"] == "insufficient_data"
    assert trace.totals["final_graph"] == "tool"


def test_tool_result_is_structured_and_timed(setup):
    trace = go(setup(), "Calculate (3+4)*5 =")
    step = next(s for s in trace.steps if s.node == "calc_tool")
    assert step.detail == {"expression": "(3+4)*5", "ok": True,
                           "value": 35, "error": None}
    assert step.ms >= 0 and step.model is None and step.tokens_in == 0
    assert trace.answer == "35"


@pytest.mark.parametrize("text,answer", [
    ("What is 7 / 2?", "3.5"), ("12 x 4", "48"), ("What is 2 ^ 5?", "32")])
def test_tool_answers(setup, text, answer):
    assert go(setup(), text).answer == answer


# =================================================================
# 2. Project-specific question: retrieval, context reaches the model
# =================================================================
def test_knowledge_question_retrieves_and_passes_context(setup,
                                                         fake_backend):
    retriever = Retriever()
    trace = go(setup(GROUNDED, retriever=retriever), GROUNDED_Q)
    order = trace.graph.steps
    assert trace.graph.name == "grounded"
    assert order.index("retrieve") < order.index("llm_small")
    assert len(retriever.calls) == 1
    assert "Visitors wear a badge." in fake_backend.calls[0]["prompt"]
    assert step_names(trace)[:3] == ["route", "retrieve", "llm"]
    assert "calc_tool" not in order and "verify" not in order


def test_question_without_documents_does_not_retrieve(setup):
    retriever = Retriever()
    # nli=None: the later "add retrieval" escalation is unavailable, so
    # this checks only what the composed graph itself does.
    trace = go(setup(PLAIN, retriever=retriever, nli=None), FAST_Q)
    assert "retrieve" not in kinds(trace) and retriever.calls == []
    assert not trace.escalations


# =================================================================
# 3. Complex request: multi-step path that respects dependencies
# =================================================================
def test_complex_request_composes_an_ordered_multi_node_path(setup):
    trace = go(setup(GROUNDED), GREASON_Q)
    assert trace.graph.name == "grounded_reason"
    order = trace.graph.steps
    assert order == ["retrieve", "llm_large", "format_check", "calc_check",
                     "nli_check"]
    needs = {n.id: set(n.needs) for n in trace.graph.nodes}
    assert needs["llm_large"] == {"retrieve"}
    assert needs["nli_check"] == {"llm_large", "retrieve"}
    for node in trace.graph.nodes:                     # every need is earlier
        assert all(order.index(d) < order.index(node.id)
                   for d in node.needs)
    assert step_names(trace)[:3] == ["route", "retrieve", "llm"]


def test_multi_step_without_documents_uses_the_large_model_only(setup):
    trace = go(setup(PLAIN), REASON_Q)
    assert trace.graph.name == "reason"
    assert kinds(trace) == ["llm_large", "format_check", "calc_check"]


# =================================================================
# 4. High risk: the risk gate and the safety path are preserved
# =================================================================
def test_high_risk_request_gets_the_safe_nodes(setup):
    trace = go(setup(GROUNDED, verdict(), allow_simulated_verification=True),
               RISK_Q)
    assert trace.decision.risk == "high"
    assert trace.graph.name == "safe"
    assert set(router.SAFE_REQUIRED) <= set(kinds(trace))
    assert trace.status != "ACCEPTED"          # no reliability data


@pytest.mark.parametrize("text", ["2 + 2", "What is 2 + 2?"])
def test_high_risk_never_takes_the_tool_shortcut(text):
    graph = router.compose_dynamic(
        decision(risk="high", risk_category="security_access",
                 risk_layer="rule"), text)
    assert graph.name == "safe"
    assert "calc_tool" not in graph.steps
    assert list(graph.steps) == config.GRAPH_STEPS["safe"]


def test_high_risk_graph_missing_a_safety_node_is_rejected():
    nodes = router.build_nodes(["retrieve", "llm_large", "format_check",
                                "calc_check", "nli_check"])      # no verify
    router.validate_graph(nodes)                         # fine if low risk
    with pytest.raises(router.GraphError, match="verify"):
        router.validate_graph(nodes, high_risk=True)


# =================================================================
# 5. Invalid graphs are rejected
# =================================================================
def bad(*nodes, **kw):
    with pytest.raises(router.GraphError) as info:
        router.validate_graph(list(nodes), **kw)
    return str(info.value)


def test_missing_dependency():
    assert "needs 'retrieve'" in bad(
        N("llm_small", "llm_small", ("retrieve",)),
        N("format_check", "format_check", ("llm_small",)))


def test_cycle():
    assert "cycle" in bad(
        N("llm_small", "llm_small", ("format_check",)),
        N("format_check", "format_check", ("llm_small",)))


def test_self_dependency():
    assert "itself" in bad(
        N("llm_small", "llm_small"),
        N("format_check", "format_check", ("format_check",)))


def test_duplicate_kind_unknown_kind_and_empty():
    assert "once" in bad(N("a", "llm_small"), N("b", "llm_small"))
    assert "unknown node kind" in bad(N("shell", "run_shell"))
    assert "empty" in bad()
    with pytest.raises(router.GraphError):
        router.build_nodes(["llm_small", "run_python"])


def test_exactly_one_answer_producer():
    assert "exactly one" in bad(
        N("llm_small", "llm_small"), N("llm_large", "llm_large"),
        N("format_check", "format_check", ("llm_small",)))
    assert "exactly one" in bad(N("format_check", "format_check"))


def test_format_check_is_required():
    assert "format_check" in bad(N("llm_small", "llm_small"))


def test_retrieval_must_reach_a_model():
    assert "retrieve cannot feed" in bad(
        N("retrieve", "retrieve"), N("calc_tool", "calc_tool"),
        N("format_check", "format_check", ("calc_tool",)))
    assert "would not reach" in bad(
        N("retrieve", "retrieve"), N("llm_small", "llm_small"),
        N("format_check", "format_check", ("llm_small",)))


def test_checks_must_follow_the_answer_and_evidence_needs_retrieval():
    assert "does not depend" in bad(
        N("llm_small", "llm_small"), N("format_check", "format_check"))
    assert "nli_check needs retrieve" in bad(
        N("llm_small", "llm_small"),
        N("format_check", "format_check", ("llm_small",)),
        N("nli_check", "nli_check", ("llm_small",)))


def test_verify_must_wait_for_the_other_checks_and_not_review_a_tool():
    assert "wait for every other check" in bad(
        N("llm_large", "llm_large"),
        N("format_check", "format_check", ("llm_large",)),
        N("verify", "verify", ("llm_large",)))
    assert "calculator result" in bad(
        N("calc_tool", "calc_tool"),
        N("format_check", "format_check", ("calc_tool",)),
        N("verify", "verify", ("calc_tool", "format_check")))


def test_step_and_call_limits_are_enforced():
    nodes = router.build_nodes(["llm_large", "format_check"])
    assert "limit" in bad(*nodes, max_steps=1)
    safe = router.build_nodes(config.GRAPH_STEPS["safe"])
    assert "planned model calls" in bad(*safe, max_calls=1)
    router.validate_graph(safe, high_risk=True, max_calls=2)


def test_cyclic_graph_cannot_be_ordered():
    with pytest.raises(router.GraphError, match="cycle"):
        router.execution_order([N("a", "llm_small", ("b",)),
                                N("b", "format_check", ("a",))])


# =================================================================
# 6. Budget exhaustion stops safely
# =================================================================
def test_time_budget_stops_the_tool_path(setup):
    clock = itertools.count(0, 100).__next__        # 0, 100, 200 ...
    trace = go(setup(clock=clock), "What is 2 + 2?")
    assert (trace.status, trace.totals["reason"]) == (
        "RETURNED_UNVERIFIED", "budget_time")
    assert trace.answer is None


def test_step_budget_stops_the_tool_path(setup, configure):
    configure(MAX_EXECUTION_STEPS=1)       # the route step uses the one
    trace = go(setup(), "What is 2 + 2?")
    assert (trace.status, trace.totals["reason"]) == (
        "RETURNED_UNVERIFIED", "budget_steps")


def test_call_budget_stops_a_model_path_but_not_the_tool(setup, configure,
                                                          fake_backend):
    small_profile(configure, max_calls=0)
    model = go(setup(PLAIN), FAST_Q)
    assert (model.status, model.totals["reason"]) == (
        "RETURNED_UNVERIFIED", "budget_calls")
    assert fake_backend.count == 0
    tool = go(setup(), "What is 2 + 2?")
    assert tool.totals["reason"] == "insufficient_data"
    assert tool.answer == "4"


# =================================================================
# Tool failure: handled safely, then a small model tries
# =================================================================
@pytest.mark.parametrize("text,error", [
    ("What is 1 / 0?", "division by zero"),
    ("What is 2 ^ 99?", "exponent above 10"),
    ("What is 007 + 1?", "cannot parse expression")])
def test_tool_failure_falls_back_to_the_small_model(setup, fake_backend,
                                                    text, error):
    trace = go(setup("ANSWER: Undefined", retriever=None), text)
    assert trace.graph.name == "tool"                  # what was composed
    tool = next(s for s in trace.steps if s.node == "calc_tool")
    assert tool.detail["ok"] is False and tool.detail["error"] == error
    assert [e["reason"] for e in trace.escalations] == ["tool_failed"]
    assert trace.escalations[0]["action"] == "use_small_model"
    assert fake_backend.count == 1 and trace.totals["final_graph"] == "fast"
    assert trace.totals["reason"] == "insufficient_data"
    assert trace.status == "RETURNED_UNVERIFIED"


# =================================================================
# 7. Backward compatibility
# =================================================================
@pytest.mark.parametrize("name", ["fast", "grounded", "reason",
                                  "grounded_reason", "safe"])
def test_every_preset_is_a_valid_composed_graph(name):
    nodes = router.build_nodes(config.GRAPH_STEPS[name])
    router.validate_graph(nodes, high_risk=name == "safe")
    assert [n.kind for n in router.execution_order(nodes)] == (
        config.GRAPH_STEPS[name])


@pytest.mark.parametrize("risk,reasoning,retrieval,name", [
    ("low", "simple", "no", "fast"), ("low", "simple", "yes", "grounded"),
    ("low", "multi", "no", "reason"),
    ("low", "multi", "yes", "grounded_reason"), ("high", "simple", "no",
                                                 "safe")])
def test_composed_graph_matches_the_preset(risk, reasoning, retrieval,
                                           name):
    d = decision(risk=risk, reasoning=reasoning, retrieval=retrieval)
    dynamic = router.compose_dynamic(d, "no arithmetic here")
    preset = router.compose(d)
    assert (dynamic.name, dynamic.steps) == (preset.name, preset.steps)
    assert dynamic.name == name
    assert (dynamic.top_k, dynamic.max_calls, dynamic.max_seconds,
            dynamic.max_escalations) == (preset.top_k, preset.max_calls,
                                         preset.max_seconds,
                                         preset.max_escalations)
    assert preset.composition == "preset"
    assert preset.nodes == dynamic.nodes      # same nodes and needs


def test_the_preset_path_still_works(setup):
    trace = go(setup(PLAIN), FAST_Q, dynamic=False)
    assert trace.graph.name == "fast" and trace.graph.composition == "preset"
    assert trace.totals["composition"]["mode"] == "preset"
    arithmetic = go(setup(PLAIN), "What is 2 + 2?", dynamic=False)
    assert arithmetic.graph.name == "reason"       # the old behaviour


def test_a_custom_routing_table_still_selects_presets(setup):
    table = dict(config.ROUTING_TABLE)
    trace = go(setup(PLAIN), "What is 2 + 2?", table=table)
    assert trace.graph.composition == "preset"


def test_presets_are_unchanged():
    assert set(config.GRAPH_STEPS) - {"vision"} == {
        "fast", "grounded", "reason", "grounded_reason", "safe"}
    assert "tool" not in config.GRAPH_STEPS
    assert config.display_name("tool") == "NeuroRoute Tool"
    assert config.display_name("fast") == "NeuroRoute Swift"


# =================================================================
# The composition really depends on the request
# =================================================================
def test_different_requests_get_different_graphs(setup):
    questions = ["What is 2 + 2?", FAST_Q, GROUNDED_Q, REASON_Q, GREASON_Q,
                 RISK_Q]
    shapes = set()
    for text in questions:
        trace = go(setup(PLAIN, GROUNDED, verdict(), retriever=Retriever(),
                         allow_simulated_verification=True), text)
        shapes.add(tuple(kinds(trace)))
        assert trace.totals["composition"]["mode"] == "dynamic"
        assert trace.totals["composition"]["order"] == kinds(trace)
    assert len(shapes) == 6                    # six different node lists
    every = {k for s in shapes for k in s}
    assert not any(set(s) == every for s in shapes)   # none has them all


# =================================================================
# The page and API describe a calculator answer honestly
# =================================================================
def test_page_labels_a_calculator_answer_as_such():
    trace, passages = app.run_demo("What is 2 + 2?")
    response = app.build_response(trace, passages, live=False)
    assert response.graph.id == "tool"
    assert response.graph.name == "NeuroRoute Tool"
    assert response.answer.text == "4"
    assert response.answer.source == "calculator"
    assert "Calculator result" in response.answer.label
    assert "Scripted" not in response.answer.label
    assert passages == []                      # no search was made


def test_scripted_scenarios_are_still_labelled_scripted():
    scenario = next(iter(app.SCENARIOS.values()))
    trace, passages = app.run_demo(scenario.question, scenario.name
                                   if hasattr(scenario, "name")
                                   else next(iter(app.SCENARIOS)))
    response = app.build_response(trace, passages, live=False)
    assert response.answer.source == "scripted"
    assert response.answer.label == "Scripted answer (not verified)"


# =================================================================
# Example traces (printed only on request:  SHOW_TRACES=1 pytest -s)
# =================================================================
def test_example_traces(setup):
    for text, script in [
            ("What is 2 + 2?", []), (FAST_Q, [PLAIN]),
            (GROUNDED_Q, [GROUNDED]), (GREASON_Q, [GROUNDED]),
            (RISK_Q, [GROUNDED, verdict()]),
            ("What is 1 / 0?", ["ANSWER: Undefined"])]:
        trace = go(setup(*script, retriever=Retriever() if text != (
            "What is 1 / 0?") else None, allow_simulated_verification=True),
            text)
        assert trace.status in ("RETURNED_UNVERIFIED", "HUMAN_REVIEW")
        if os.environ.get("SHOW_TRACES"):
            print(f"\n--- {text}\nnodes: {kinds(trace)}")
            print(f"model calls: {trace.totals['model_calls']}")
            print(executor.describe_trace(trace))
