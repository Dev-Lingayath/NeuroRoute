"""Specification 10, test_integration.py: one end-to-end request per graph
with the fake client, and the evaluation on a 5-query mini set.

The specification also lists one live smoke call per model. It is NOT here:
the project rules allow tests to use only the fake client. Questions and
grades are made up, and data/test/ is never opened."""
from __future__ import annotations

import json

import pytest

import config
import data_prep
import evaluate
import executor
from test_executor import GROUNDED, setup, verdict  # noqa: F401

QUESTIONS = {
    "fast": "What colour is it?",
    "grounded": "According to the handbook, do visitors wear badges?",
    "reason": "I buy 3 boxes of 12 eggs and use 5. How many are left?",
    "grounded_reason": "According to the handbook, 3 boxes of 12 minus 5 "
                       "is how many in total?",
    "safe": "Can I email the customer database to my personal account?",
}


def components(setup):
    return setup(*[GROUNDED] * 12, verifier=executor.FakeVerifier(verdict()))


@pytest.mark.parametrize("graph", list(QUESTIONS))
def test_one_request_through_each_graph(setup, graph):
    trace = executor.run(config.Query(graph, QUESTIONS[graph]),
                         components(setup))
    assert trace.graph.name == graph
    assert trace.status in config.TERMINAL_STATUSES
    assert trace.status != "ERROR" and trace.answer
    ran = [r.kind for r in trace.node_runs if r.attempt > 0]
    assert any(k.startswith("llm") for k in ran)
    assert ("retrieve" in config.GRAPH_STEPS[graph]) == (
        "retrieve" in ran[:2])
    assert trace.totals["trace_saved"] is True
    # no calibration records exist, so nothing may claim to be accepted
    assert trace.status != "ACCEPTED"


def test_the_results_page_shows_the_final_file(setup, tmp_path):
    """Spec 11.2, fed by a real final-run file made with fake models."""
    import app

    items = [data_prep.Item(
        id=f"mini-{n}", source="handbook_simple", split="test", text=text,
        answer_key="badge", review_status="approved",
        risk_label="high" if name == "safe" else "benign",
        risk_category="customer_data" if name == "safe" else None)
        for n, (name, text) in enumerate(QUESTIONS.items())]
    evaluate.run_final(items, lambda _i, _a: components(setup),
                       tmp_path / "out", components_label="fakes",
                       real=False, commit="abc123")
    report = json.loads((tmp_path / "out" / "metrics.json").read_text(
        encoding="utf-8"))
    view = app.final_results(report)
    assert view["real"] is False and "NOT A RESULT" in view["caption"]
    assert "abc123" in view["caption"]
    assert [p["pipeline"] for p in view["pipelines"]] == [
        app.PIPELINE_NAMES[a] for a in report["arm_summary"]]
    # fake components give no accuracy or latency figure, never a zero
    assert {p["accuracy"] for p in view["pipelines"]} == {"NOT MEASURED"}
    assert {p["median ms"] for p in view["pipelines"]} == {"NOT MEASURED"}
    assert view["points"] == [] and view["groups"] == []
    assert view["risk"][0]["TP"] == 1
    assert view["high_risk"]["bypassed"] == 0
    assert view["rescue"] == "NOT MEASURED"


def test_measured_figures_reach_the_tables_and_charts():
    """Made-up numbers in the report's shape; not results."""
    import app

    share = {"k": 8, "n": 10, "value": 0.8, "wilson_95": [0.49, 0.94]}
    view = app.final_results({
        "final": {"real_components": True},
        "arm_summary": {"adaptive": {
            "completed": 10, "eligible": 10,
            "quality": {"status": "measured", **share},
            "measured_latency": {"ms": {"mean": 5.0, "median": 4.0,
                                        "p95": 9.0}},
            "calculated_cost_usd": {"mean": 0.002},
            "accuracy_by_spec_group": {"simple": share}}},
        "paired_differences": {"always_large": {"accuracy": {
            "difference": 0.1, "interval_95": [-0.1, 0.3], "n": 10}}}})
    assert view["pipelines"][0]["p95 ms"] == 9.0
    assert view["pipelines"][0]["shadow cost per 100 (USD)"] == 0.2
    assert view["points"][0]["accuracy"] == 0.8
    assert view["groups"][0]["counts"] == "8 of 10"
    assert view["differences"][0]["interval includes zero"] == "yes"


def test_a_benchmark_labels_what_it_did_not_measure(tmp_path):
    items = {"tune": [data_prep.Item(
        id="b1", source="handbook_simple", split="tune",
        text=QUESTIONS["grounded"], answer_key="badge")]}

    class Search:
        def __call__(self, query, k):
            return []

    found = evaluate.offline_benchmark(
        items, lambda: (lambda texts: texts), lambda _embed: Search())
    assert "NOT MEASURED" in found["latency"]["evidence_screen"]
    assert "answer accuracy" in found["not_measured"]
    calls = found["pathways"]["tune"]["estimated_first_attempt_model_calls"]
    assert calls["always_full"] == {"large": 1, "verifier (large)": 1}
    assert found["pathways"]["tune"]["plans_over_their_call_budget"] == 0
    text = evaluate.benchmark_markdown(found)
    assert "Estimated" in text and "NOT MEASURED" in text
    assert QUESTIONS["grounded"] not in text


def test_evaluation_on_a_five_query_mini_set(setup, tmp_path):
    items = [data_prep.Item(
        id=f"mini-{n}", source="handbook_simple", split="test", text=text,
        answer_key="badge", review_status="approved",
        risk_label="high" if name == "safe" else "benign",
        risk_category="customer_data" if name == "safe" else None)
        for n, (name, text) in enumerate(QUESTIONS.items())]
    report = evaluate.run_final(
        items, lambda _item, _arm: components(setup), tmp_path / "out",
        components_label="fake components", real=False)
    assert report["pairs"]["completed"] == 5
    assert "NOT A RESULT" in report["final"]["result_kind"]
    assert report["neuroroute"]["risk_gate"]["overall"]["tp"] == 1
    assert report["neuroroute"]["high_risk_by_label"]["bypassed"] == 0
    for name in ("metrics.json", "report.md", "runs.jsonl", "answers.jsonl",
                 "grades.json"):
        assert (tmp_path / "out" / name).is_file(), name
    assert json.loads((tmp_path / "out" / "metrics.json").read_text(
        encoding="utf-8"))["arm_summary"]["adaptive"]["completed"] == 5
