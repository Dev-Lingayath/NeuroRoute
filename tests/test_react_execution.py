"""R1: the React front end must draw what the backend RECORDED.

frontend/src/lib/execution.ts is run under Node on responses built by the
real executor (app.build_response). The model, search and evidence scorer
are TEST DOUBLES from conftest.py and test_executor.py, so these tests show
that the front end reads the backend's records faithfully. They say nothing
about answer quality, and no real model, network or API runs here.

Cases marked SYNTHETIC are hand-made payloads for shapes a healthy backend
never sends (unknown kinds, missing fields, a cycle). They are labelled so
nobody reads them as backend output.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import app
import config
import data_prep
from test_executor import GROUNDED, PLAIN, setup  # noqa: F401
from test_executor_run import (FAST_Q, GROUNDED_Q, RISK_Q, go,  # noqa: F401
                               small_profile)

ROOT = Path(__file__).resolve().parent.parent
FRONT = ROOT / "frontend/src"
EXECUTION_TS = FRONT / "lib/execution.ts"

GRAPH_SCRIPT = """
const ex = await import(process.argv[2])
let text = ''
for await (const part of process.stdin) text += part
const out = JSON.parse(text).map((r) => {
  const g = ex.buildExecutionGraph(r)
  return {
    graph: g && {
      mode: g.mode, layers: g.layers, rows: g.rows, attempts: g.attempts, runCount: g.runCount,
      nodes: g.nodes.map((n) => ({
        id: n.id, kind: n.kind, label: n.label, category: n.category, state: n.state,
        source: n.source, needs: n.needs, missingNeeds: n.missingNeeds, planned: n.planned,
        inFinalPath: n.inFinalPath, runs: n.runs.length, earlierFailed: n.earlierFailed,
        layer: n.layer, ms: n.runs.at(-1)?.ms ?? null })),
      edges: g.edges },
    counts: ex.stateCounts(g),
    usage: ex.usageRows(r),
    origin: r && r.answer ? ex.answerOrigin(r) : null,
    complexity: ex.complexityView(r),
    passages: ex.passageViews(r),
    timeline: ex.timeline(r),
    span: ex.spanMs(r),
  }
})
console.log(JSON.stringify(out))
"""

CALL_SCRIPT = """
const ex = await import(process.argv[2])
let text = ''
for await (const part of process.stdin) text += part
console.log(JSON.stringify(JSON.parse(text).map(({ fn, args }) => ex[fn](...args))))
"""


@pytest.fixture(scope="module")
def node_path():
    path = shutil.which("node")
    if path is None:
        pytest.skip("Node.js is not installed")
    return path


@pytest.fixture
def view(node_path, tmp_path):
    script = tmp_path / "graph.mjs"
    script.write_text(GRAPH_SCRIPT, encoding="utf-8")

    def run_view(*responses):
        done = subprocess.run(
            [node_path, str(script), EXECUTION_TS.as_uri()],
            input=json.dumps(list(responses)), capture_output=True,
            text=True, encoding="utf-8", timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run_view


@pytest.fixture
def call(node_path, tmp_path):
    script = tmp_path / "call.mjs"
    script.write_text(CALL_SCRIPT, encoding="utf-8")

    def run_call(*calls):
        done = subprocess.run(
            [node_path, str(script), EXECUTION_TS.as_uri()],
            input=json.dumps([{"fn": f, "args": a} for f, a in calls]),
            capture_output=True, text=True, encoding="utf-8", timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run_call


def response(trace, passages=()):
    return app.build_response(trace, list(passages), False).model_dump()


def nodes(shown):
    return {n["id"]: n for n in shown["graph"]["nodes"]}


# =================================================================
# the graph is the backend's own composition and run records
# =================================================================
def test_tool_graph_is_drawn_from_the_composition(setup, view):
    r = response(go(setup(), "What is 17 * 23 + 4?"))
    shown = view(r)[0]
    assert shown["graph"]["mode"] == "dynamic"
    assert [n["id"] for n in shown["graph"]["nodes"]] == ["calc_tool", "format_check"]
    assert [n["id"] for n in shown["graph"]["nodes"]] == [
        n["id"] for n in r["composition"]["nodes"]]
    assert {n["id"]: n["state"] for n in shown["graph"]["nodes"]} == {
        "calc_tool": "succeeded", "format_check": "succeeded"}
    assert shown["graph"]["edges"] == [{"from": "calc_tool", "to": "format_check"}]
    assert nodes(shown)["calc_tool"]["category"] == "tool"
    assert nodes(shown)["calc_tool"]["source"] == "real"


@pytest.mark.parametrize("text,script", [
    (FAST_Q, [PLAIN]), (GROUNDED_Q, [GROUNDED]), (RISK_Q, [PLAIN])])
def test_ids_order_and_states_match_the_backend_records(
        setup, view, text, script):
    r = response(go(setup(*script), text))
    shown = view(r)[0]
    comp = r["composition"]
    composed = [n["id"] for n in comp["nodes"]]
    shown_ids = [n["id"] for n in shown["graph"]["nodes"]]
    # The composed plan comes first, in the backend's order. A node an
    # escalation added follows it. Nothing else appears.
    assert shown_ids[:len(composed)] == composed
    added = [n["id"] for n in comp["final_nodes"] if n["id"] not in composed]
    assert shown_ids[len(composed):] == added
    assert set(shown_ids) == set(composed) | {n["id"] for n in comp["final_nodes"]}
    latest = {}
    for run in r["composition"]["runs"]:
        latest[run["node"]] = run
    for node in shown["graph"]["nodes"]:
        record = latest.get(node["id"])
        assert node["state"] == (record["status"] if record else "no_record")
        assert node["source"] == (record["source"] if record else None)
        assert node["kind"] == node["id"] or node["kind"]
    # An edge is exactly a recorded dependency.
    final = {n["id"]: n for n in comp["final_nodes"]}
    expected = {(need, n["id"]) for n in shown["graph"]["nodes"]
                for need in (final.get(n["id"]) or
                             next(x for x in comp["nodes"] if x["id"] == n["id"]))["needs"]
                if need in shown_ids}
    assert {(e["from"], e["to"]) for e in shown["graph"]["edges"]} == expected


def test_dependencies_come_before_dependents(setup, view):
    shown = view(response(go(setup(GROUNDED), GROUNDED_Q)))[0]
    layer = {n["id"]: n["layer"] for n in shown["graph"]["nodes"]}
    for edge in shown["graph"]["edges"]:
        assert layer[edge["from"]] < layer[edge["to"]]
    assert layer["retrieve"] < layer["llm_small"] < layer["format_check"]


def test_passed_failed_and_skipped_nodes(setup, view):
    """Failed: no evidence scorer was connected. Skipped: no calc tags."""
    r = response(go(setup(GROUNDED, nli=None), GROUNDED_Q))
    states = {n["id"]: n["state"] for n in view(r)[0]["graph"]["nodes"]}
    assert states["format_check"] == "succeeded"
    assert states["calc_check"] == "skipped"
    assert states["nli_check"] == "failed"
    assert {"succeeded", "skipped", "failed"} <= set(states.values())


def test_not_reached_nodes_after_a_budget_stop(setup, view, configure,
                                               fake_backend):
    small_profile(configure, max_calls=0)
    r = response(go(setup(PLAIN), FAST_Q))
    shown = view(r)[0]
    states = {n["id"]: n["state"] for n in shown["graph"]["nodes"]}
    assert states["llm_small"] == "failed"
    assert states["format_check"] == "not_reached"
    assert shown["counts"]["not_reached"] >= 1
    assert shown["counts"]["failed"] == 1
    assert fake_backend.count == 0


def test_an_escalation_is_shown_as_extra_attempts(setup, view):
    r = response(go(setup("ANSWER: NOT_FOUND", GROUNDED), FAST_Q))
    shown = view(r)[0]
    attempts = {run["attempt"] for run in r["composition"]["runs"]}
    assert shown["graph"]["attempts"] == max(attempts)
    assert shown["graph"]["runCount"] == len(r["composition"]["runs"])
    # Every record is kept: nothing is merged away.
    assert sum(n["runs"] for n in shown["graph"]["nodes"]) == shown["graph"]["runCount"]


# =================================================================
# source labels and the calculator
# =================================================================
def test_source_labels_come_from_the_record_and_never_default_to_real(call):
    got = call(("sourceOf", ["real"]), ("sourceOf", ["scripted"]),
               ("sourceOf", ["fake"]), ("sourceOf", ["unknown"]),
               ("sourceOf", ["quantum"]), ("sourceOf", [None]),
               ("sourceOf", [7]))
    assert got == ["real", "scripted", "fake", "unknown",
                   "unknown", "unknown", "unknown"]


def test_calculator_answer_is_never_attributed_to_a_model(setup, view):
    r = response(go(setup(), "What is 17 * 23 + 4?"))
    assert r["answer"]["source"] == "calculator"
    assert r["answer"]["requested_model"] is None
    shown = view(r)[0]
    assert shown["origin"]["tone"] == "tool"
    assert "calculator" in shown["origin"]["text"].lower()
    assert "Requested model" not in shown["origin"]["text"]
    assert "not recorded" not in shown["origin"]["text"]
    rows = shown["usage"]
    assert [row["node"] for row in rows] == ["calc_tool"]
    assert rows[0]["category"] == "tool"
    assert rows[0]["tokensIn"] is None and rows[0]["tokensOut"] is None
    assert "no language model" in rows[0]["tokensNote"]


def test_a_scripted_reply_shows_no_token_count_or_model_latency(view):
    """SYNTHETIC: a scripted node that recorded 0 tokens."""
    r = _synthetic([
        _run("llm_small", "succeeded", source="scripted",
             output={"model": "simulated-small", "tokens_in": 0, "tokens_out": 0, "cached": False})])
    row = view(r)[0]["usage"][0]
    assert row["source"] == "scripted"
    assert row["tokensIn"] is None and row["tokensOut"] is None
    assert "scripted" in row["tokensNote"].lower()
    assert "NOT model latency" in row["latencyNote"]


def test_a_real_component_keeps_its_recorded_tokens(view):
    """SYNTHETIC: a node the backend labelled real, with tokens."""
    r = _synthetic([
        _run("llm_small", "succeeded", source="real",
             output={"model": "m", "tokens_in": 754, "tokens_out": 28, "cached": False})])
    row = view(r)[0]["usage"][0]
    assert (row["tokensIn"], row["tokensOut"]) == (754, 28)


def test_token_keys_are_hidden_for_non_real_summaries(call):
    summary = {"model": "x", "tokens_in": 0, "tokens_out": 0, "reply_chars": 4}
    real, scripted = call(("summaryPairs", [summary, "real"]),
                          ("summaryPairs", [summary, "scripted"]))
    assert {p["key"] for p in real} == {"model", "tokens in", "tokens out", "reply chars"}
    assert {p["key"] for p in scripted} == {"model", "reply chars"}


# =================================================================
# missing fields, unknown kinds, old and malformed responses
# =================================================================
def _run(node, status, kind=None, **fields):
    return {"node": node, "kind": kind or node, "label": node, "status": status,
            "attempt": 1, "escalation": 0, "started_ms": 0, "ms": 1.5,
            "needs": [], "planned": True, "input": {}, "output": {},
            "error": None, "reason": None, "source": "real", **fields}


def _synthetic(runs, nodes=None, **extra):
    nodes = nodes if nodes is not None else [
        {"id": r["node"], "kind": r["kind"], "label": r["label"],
         "needs": r["needs"], "planned": True} for r in runs]
    return {"status": "RETURNED_UNVERIFIED", "graph": None, "route": None,
            "answer": None, "passages": [], "checks": [], "escalations": [],
            "steps": [], "composition": {
                "mode": "dynamic", "nodes": nodes, "final_nodes": nodes,
                "runs": runs}, **extra}


def test_response_without_composition_draws_nothing(view):
    """SYNTHETIC: an older backend, or an input that was not routed."""
    shown = view({"status": "UNSUPPORTED_INPUT", "composition": None},
                 {"status": "X"}, None)
    assert [s["graph"] for s in shown] == [None, None, None]
    assert shown[0]["usage"] == [] and shown[0]["complexity"] is None
    assert shown[2]["timeline"] == {"bars": [], "totalMs": 0}


def test_missing_optional_fields_do_not_break_the_view(view):
    """SYNTHETIC: runs and nodes with only the bare minimum."""
    r = {"status": "ERROR", "composition": {
        "mode": "dynamic", "nodes": [{"id": "a", "kind": "llm_small"}],
        "final_nodes": [], "runs": [{"node": "a", "kind": "llm_small", "status": "succeeded"}]}}
    shown = view(r)[0]
    node = shown["graph"]["nodes"][0]
    assert node["state"] == "succeeded" and node["source"] == "unknown"
    assert node["label"] == "llm_small" and node["ms"] is None
    assert shown["timeline"]["bars"][0]["ms"] == 0


def test_fmt_ms_never_invents_a_duration(call):
    got = call(("fmtMs", [None]), ("fmtMs", ["x"]), ("fmtMs", [0]),
               ("fmtMs", [0.01]), ("fmtMs", [1.234]), ("fmtMs", [123.456]))
    assert got == ["not recorded", "not recorded", "0 ms", "< 0.1 ms",
                   "1.23 ms", "123.5 ms"]


def test_unknown_node_kind_and_status_are_shown_not_hidden(view):
    """SYNTHETIC: a kind and a status this build has never heard of."""
    r = _synthetic([_run("quantum_1", "teleported", kind="quantum_step",
                         source="holographic")])
    node = view(r)[0]["graph"]["nodes"][0]
    assert node["category"] == "other"
    assert node["state"] == "unrecognised"
    assert node["source"] == "unknown"       # never promoted to real
    assert node["label"] == "quantum_1"


def test_a_node_with_no_run_is_marked_no_record_not_passed(view):
    """SYNTHETIC: composed but never recorded."""
    r = _synthetic([_run("a", "succeeded")],
                   nodes=[{"id": "a", "kind": "a", "label": "a", "needs": []},
                          {"id": "b", "kind": "b", "label": "b", "needs": ["a"]}])
    states = {n["id"]: (n["state"], n["source"])
              for n in view(r)[0]["graph"]["nodes"]}
    assert states == {"a": ("succeeded", "real"), "b": ("no_record", None)}


def test_a_dependency_cycle_cannot_hang_the_layout(view):
    """SYNTHETIC: a malformed response with a cycle and a dangling need."""
    r = _synthetic([_run("a", "succeeded"), _run("b", "succeeded")],
                   nodes=[{"id": "a", "kind": "a", "label": "a", "needs": ["b"]},
                          {"id": "b", "kind": "b", "label": "b", "needs": ["a", "ghost"]}])
    graph = view(r)[0]["graph"]
    assert len(graph["nodes"]) == 2
    assert nodes(view(r)[0])["b"]["missingNeeds"] == ["ghost"]


def test_escalation_nodes_are_flagged(view):
    """SYNTHETIC: a node an escalation added."""
    r = _synthetic([_run("a", "succeeded"), _run("v", "succeeded", planned=False)],
                   nodes=[{"id": "a", "kind": "a", "label": "a", "needs": []},
                          {"id": "v", "kind": "v", "label": "v", "needs": ["a"], "planned": False}])
    assert nodes(view(r)[0])["v"]["planned"] is False


# =================================================================
# complexity and retrieval
# =================================================================
def test_complexity_is_the_backends_estimate_not_a_new_one(setup, view):
    r = response(go(setup(PLAIN), FAST_Q))
    raw = r["route"]["complexity"]
    shown = view(r)[0]["complexity"]
    assert shown["level"] == raw["level"]
    assert shown["reasoning"]["label"] == raw["reasoning"]["label"]
    assert shown["retrieval"]["label"] == raw["retrieval"]["label"]
    assert shown["tool"] is raw["calculation_tool"]
    assert shown["status"] == raw["status"] == "heuristic_uncalibrated"
    assert "Not trained" in shown["statusText"]
    assert {f["name"].replace(" ", "_") for f in shown["features"]} == set(raw["features"])


def test_confidence_and_accuracy_stay_not_measured(setup, view):
    shown = view(response(go(setup(PLAIN), FAST_Q)))[0]["complexity"]
    assert "NOT MEASURED" in shown["confidence"]
    assert "NOT MEASURED" in shown["accuracy"]


def test_complexity_absent_or_malformed_is_not_invented(view):
    """SYNTHETIC: an older backend and a malformed estimate."""
    old = {"status": "X", "route": {"reasoning": {"label": "simple"}}}
    odd = {"status": "X", "route": {"complexity": {"level": "mystery", "features": "no"}}}
    a, b = view(old, odd)
    assert a["complexity"] is None
    assert "Unrecognised level" in b["complexity"]["levelText"]
    assert b["complexity"]["features"] == []
    assert b["complexity"]["confidence"] == "not recorded"


def test_each_complexity_level_text_is_distinct(call):
    from_ts = call(*[("complexityView", [{"route": {"complexity": {"level": lv}}}])
                     for lv in ("direct", "reasoning", "grounded",
                                "grounded_reasoning", "calculation")])
    texts = [c["levelText"] for c in from_ts]
    assert len(set(texts)) == 5


def test_retrieval_scores_are_similarity_and_distance_as_recorded(
        setup, view):
    # Test-double passages with the backend's own relation: score = 1 - distance.
    hits = [data_prep.Hit(f"handbook:t:{i}", f"text {i}", 1 - d, d, "t.md", "t")
            for i, d in enumerate((0.30, 0.38, 0.55))]
    r = response(go(setup(GROUNDED), GROUNDED_Q), hits)
    shown = view(r)[0]["passages"]
    assert [p["id"] for p in shown] == [h.id for h in hits]
    for got, hit in zip(shown, hits):
        assert got["similarity"] == pytest.approx(hit.score)
        assert got["distance"] == pytest.approx(hit.distance)
        assert got["similarity"] == pytest.approx(1 - got["distance"])


def test_missing_scores_are_not_zero(view):
    """SYNTHETIC: a passage with no score."""
    r = {"status": "X", "passages": [{"id": "p", "title": "t", "text": "x"}]}
    p = view(r)[0]["passages"][0]
    assert p["similarity"] is None and p["distance"] is None


def test_timeline_is_the_recorded_offsets(setup, view):
    r = response(go(setup(PLAIN), FAST_Q))
    bars = view(r)[0]["timeline"]["bars"]
    assert [b["startMs"] for b in bars] == [x["started_ms"] for x in r["composition"]["runs"]]
    assert [b["ms"] for b in bars] == [x["ms"] for x in r["composition"]["runs"]]
    assert [b["state"] for b in bars] == [x["status"] for x in r["composition"]["runs"]]


# =================================================================
# no guessing logic is left in the interface
# =================================================================
def test_the_interface_no_longer_calls_the_path_guessing_functions():
    for name in ("App.tsx", "components/Journey.tsx",
                 "components/ExecutionView.tsx", "components/Intelligence.tsx",
                 "components/AnswerCard.tsx", "lib/execution.ts"):
        text = (FRONT / name).read_text(encoding="utf-8")
        assert "highlight(" not in text, name
        assert "pathOf(" not in text, name


def test_the_reference_catalogue_is_labelled_and_unmarked():
    text = (FRONT / "components/Journey.tsx").read_text(encoding="utf-8")
    assert "a description, not a trace of any request" in text
    assert "NO_MARKS" in text


def test_the_api_types_name_the_new_fields():
    text = (FRONT / "lib/api.ts").read_text(encoding="utf-8")
    for name in ("composition?:", "ComplexityResult", "NodeRunRecord",
                 "score?: number", "'calculator'"):
        assert name in text, name


# =================================================================
# nothing else was switched on
# =================================================================
def test_nothing_risky_was_switched_on():
    assert config.LIVE_CALLS_ENABLED is False
    assert app.load_similarity().scorer is None
    assert len(config.RISK_CATEGORIES) == 6
