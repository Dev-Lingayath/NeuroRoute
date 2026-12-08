"""The React Decision Summary (frontend/src/lib/decision.ts).

The TypeScript is run for real under Node on real offline API responses:
scripted replies and local fake handbook search. The point of these tests is
that the summary never claims something the response did not record.
"""
from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from test_api import _loopback  # noqa: F401
from test_app import fake_index, fake_search, this_computer_only  # noqa: F401
from test_react_lifecycle import (  # noqa: F401
    FOUR, FRONT, ONE, SUM_Q, THREE, TWO, api, ask, isolated,
)

import app

NO_MODEL = "Unavailable — no evidence model connected."

SCRIPT = """
const lc = await import(process.argv[2])
const d = await import(process.argv[3])
let text = ''
for await (const part of process.stdin) text += part
const { result, question } = JSON.parse(text)
console.log(JSON.stringify(d.decisionSummary(result, question, lc.safetyRows(result))))
"""


@pytest.fixture
def summary(tmp_path):
    exe = shutil.which("node")
    if exe is None:
        pytest.skip("Node.js is not installed")
    script = tmp_path / "decision.mjs"
    script.write_text(SCRIPT, encoding="utf-8")

    def run(result, question="q"):
        done = subprocess.run(
            [exe, str(script), (FRONT / "lib/lifecycle.ts").as_uri(),
             (FRONT / "lib/decision.ts").as_uri()],
            input=json.dumps({"result": result, "question": question}),
            capture_output=True, text=True, encoding="utf-8", timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run


def scenario(api, name):
    question = app.SCENARIOS[name].question
    return ask(api, question, name), question


def test_the_simple_request(api, summary):
    got = summary(*scenario(api, ONE))
    assert got["pathway"]["name"] == "NeuroRoute Swift"
    assert got["pathway"]["override"] is None
    assert got["retrieval"]["used"] is False
    assert got["escalation"]["count"] == 0
    assert got["verification"]["verified"] is False
    assert got["input"]["text"] == app.SCENARIOS[ONE].question
    assert any("written in advance" in x for x in got["limitations"])


def test_a_scripted_model_is_never_listed_as_really_executed(api, summary):
    for name in app.SCENARIOS:
        result, question = scenario(api, name)
        got = summary(result, question)
        scripted = {r["label"] for r in result["composition"]["runs"]
                    if r["source"] == "scripted"}
        assert scripted and scripted <= set(got["simulated"])
        assert not scripted & set(got["genuine"])


def test_only_recorded_runs_are_listed_as_executed(api, summary):
    result, question = scenario(api, FOUR)
    got = summary(result, question)
    ran = {r["node"] for r in result["composition"]["runs"]
           if r["status"] in ("succeeded", "failed")
           and r["kind"] != "nli_check"}      # no evidence model: see below
    assert {x["id"] for x in got["executed"]} == ran
    assert got["notExecuted"], "the high-risk graph has steps that did not run"


def test_a_missing_evidence_model_is_not_listed_as_executed(api, summary):
    result, question = scenario(api, FOUR)
    assert any(r["kind"] == "nli_check" for r in result["composition"]["runs"])
    got = summary(result, question)
    assert not any("Evidence" in x["label"] for x in got["executed"])
    assert any("no evidence model connected" in x for x in got["notExecuted"])
    assert f"Evidence check: {NO_MODEL}" in got["limitations"]
    assert not any("not passed" in x for x in got["limitations"])
    rows = {x["label"]: x["value"] for x in got["verification"]["rows"]}
    assert rows["Evidence check (NLI)"] == NO_MODEL
    assert got["verification"]["verified"] is False


def test_the_retry_is_counted(api, summary):
    got = summary(*scenario(api, TWO))
    assert got["escalation"]["count"] == 1 and got["escalation"]["items"]
    assert any(x["times"] == 2 for x in got["executed"])
    assert any("calculator check tests the arithmetic" in x
               for x in got["limitations"])


def test_a_failed_first_check_is_not_hidden_by_the_retry(api, summary):
    result, question = scenario(api, TWO)
    recorded = [r["status"] for r in result["composition"]["runs"]
                if r["kind"] == "calc_check"]
    assert recorded == ["failed", "succeeded"]
    got = summary(result, question)
    calc = next(x for x in got["executed"] if x["id"] == "calc_check")
    assert calc["history"] == ["First attempt: failed", "Retry: passed"]
    assert calc["outcome"] == "passed after retry"
    fmt = next(x for x in got["executed"] if x["id"] == "format_check")
    assert fmt["history"] == [] and fmt["outcome"] == "passed"
    rows = {x["label"]: x["value"] for x in got["verification"]["rows"]}
    assert rows["calculator check"] == "passed after retry (first attempt failed)"
    assert any(x.endswith("Final outcome: passed after escalation.")
               for x in got["escalation"]["items"])


def test_high_risk_search_is_explained_with_scores(api, summary):
    got = summary(*scenario(api, FOUR))
    assert any(x.startswith("Needs documents: no (ordinary label")
               for x in got["pathway"]["reasons"])
    assert "not shown to support" in got["retrieval"]["note"]
    assert all("similarity " in x for x in got["retrieval"]["sources"])
    assert summary(*scenario(api, THREE))["retrieval"]["note"] is None


@pytest.mark.parametrize("name", [ONE, TWO, THREE])
def test_a_route_without_a_verifier_says_so(api, summary, name):
    got = summary(*scenario(api, name))
    rows = {x["label"]: x["value"] for x in got["verification"]["rows"]}
    assert rows["Verification"] == "Not part of this route."


def test_a_planned_verifier_is_still_reported_as_skipped(api, summary):
    got = summary(*scenario(api, FOUR))
    rows = {x["label"]: x["value"] for x in got["verification"]["rows"]}
    assert rows["Verification"] == "Skipped"


def test_the_graph_view_words_a_missing_evidence_model_the_same_way(api, tmp_path):
    exe = shutil.which("node")
    if exe is None:
        pytest.skip("Node.js is not installed")
    result, _ = scenario(api, FOUR)
    script = tmp_path / "graph.mjs"
    script.write_text(
        "const ex = await import(process.argv[2])\n"
        "let t = ''\nfor await (const p of process.stdin) t += p\n"
        "const r = JSON.parse(t)\n"
        "console.log(JSON.stringify({ text: ex.NO_EVIDENCE_MODEL,\n"
        "  nodes: ex.buildExecutionGraph(r).nodes.map((n) => [n.kind, n.state, n.unavailable]),\n"
        "  warnings: ex.displayWarnings(r) }))\n", encoding="utf-8")
    done = subprocess.run(
        [exe, str(script), (FRONT / "lib/execution.ts").as_uri()],
        input=json.dumps(result), capture_output=True, text=True,
        encoding="utf-8", timeout=60)
    assert done.returncode == 0, done.stderr
    got = json.loads(done.stdout)
    assert got["text"] == NO_MODEL
    flags = {kind: (state, off) for kind, state, off in got["nodes"]}
    assert flags["nli_check"] == ("failed", True)      # record kept as it is
    assert [k for k, (_, off) in flags.items() if off] == ["nli_check"]
    assert f"Evidence check: {NO_MODEL}" in got["warnings"]
    assert not any("nli" in w for w in got["warnings"])
    assert any("nli" in w for w in result["warnings"])  # backend unchanged


def test_the_handbook_request_shows_search_but_no_verification(api, summary):
    got = summary(*scenario(api, THREE))
    assert got["retrieval"]["used"] is True and got["retrieval"]["sources"]
    assert got["verification"]["headline"] == "Independent verification not performed"
    assert any("similarity" in x for x in got["limitations"])


def test_high_risk_says_the_safety_gate_overrode_the_route(api, summary):
    got = summary(*scenario(api, FOUR))
    assert got["pathway"]["name"] == "NeuroRoute Sentinel"
    assert got["pathway"]["override"].startswith("Safety gate override")
    assert got["verification"]["verified"] is False


def test_a_calculator_answer_claims_no_scripted_model(api, summary):
    got = summary(ask(api, SUM_Q), SUM_Q)
    assert got["simulated"] == []
    assert not any("written in advance" in x for x in got["limitations"])
    assert got["verification"]["verified"] is False


def test_a_response_with_nothing_recorded_invents_nothing(summary):
    """SYNTHETIC: an input refused before any routing or graph."""
    empty = {"status": "UNSUPPORTED_INPUT", "status_meaning": "refused",
             "stopped_early": False, "problem": None, "route": None,
             "graph": None, "composition": None, "answer": None,
             "checks": [], "escalations": [], "passages": [],
             "reliability_text": None}
    got = summary(empty)
    assert got["pathway"] == {"name": "Not routed", "finalName": None,
                              "override": None, "reasons": []}
    assert got["executed"] == [] and got["simulated"] == []
    assert got["retrieval"]["used"] is False
    assert got["escalation"]["count"] == 0
    assert got["limitations"] == ["The answer was not independently verified."]


def test_the_workspace_shows_the_summary_and_fetches_nothing_itself():
    text = (FRONT / "App.tsx").read_text(encoding="utf-8")
    assert "<DecisionSummary" in text
    for name in ("components/DecisionSummary.tsx", "components/CommandHero.tsx",
                 "lib/decision.ts"):
        assert "fetch(" not in (FRONT / name).read_text(encoding="utf-8"), name
