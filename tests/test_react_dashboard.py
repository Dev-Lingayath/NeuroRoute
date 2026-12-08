"""R2: the read-only API views and the front-end helpers behind the React
Traces, Components, Evaluation and Configuration views.

TEST DOUBLES ONLY: scripted offline replies, a fake search index, temporary
databases and temporary result files. No real model, network, key file or
Gemini request is used, and every file the views read is redirected to a
temporary one, so nothing here depends on (or measures) the real results.
Cases marked SYNTHETIC are hand-made payloads for shapes a healthy backend
never sends.
"""
from __future__ import annotations

import dataclasses
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app
import config
import evaluate
from test_api import BASE, _loopback  # noqa: F401
from test_app import fake_index, fake_search, this_computer_only  # noqa: F401
from test_dashboard import SCHEMA, stored_db

ROOT = Path(__file__).resolve().parent.parent
FRONT = ROOT / "frontend/src"
SIMPLE, SUMS, HANDBOOK, RISKY = (s.question for s in app.SCENARIOS.values())
ONE, TWO, THREE, FOUR = app.SCENARIOS
SUM_Q = "What is 17 * 23 + 4?"
CANARY = "AIzaSyCANARYcanary0123456789abcdefXYZ"


@pytest.fixture(autouse=True)
def never_read_the_key_file(monkeypatch):
    import dotenv

    def refuse(*_args, **_kwargs):
        raise AssertionError("a dashboard test tried to read the key file")

    monkeypatch.setattr(dotenv, "load_dotenv", refuse)


@pytest.fixture(autouse=True)
def isolated_files(monkeypatch, tmp_path):
    """No view reads the real trace database or the real result files."""
    monkeypatch.setattr(config, "CALLS_DB_PATH", tmp_path / "none.db")
    monkeypatch.setattr(config, "PAIRED_REPORT_PATH", tmp_path / "paired.json")
    monkeypatch.setattr(app, "DEV_METRICS", tmp_path / "dev.json")
    monkeypatch.setattr(app, "FINAL_METRICS", tmp_path / "final.json")
    monkeypatch.setattr(app, "NLI_DIAGNOSTIC", tmp_path / "nli.json")
    monkeypatch.setattr(app, "RISK_DIAGNOSTIC", tmp_path / "risk.md")
    monkeypatch.setattr(config, "RELIABILITY_PATH", tmp_path / "rel.json")


@pytest.fixture
def api():
    return TestClient(app.create_api(), base_url=BASE)


def ask(api, question, scenario=None):
    body = {"question": question}
    if scenario:
        body["scenario_id"] = scenario
    reply = api.post("/api/query", json=body)
    assert reply.status_code == 200, reply.text
    return reply.json()


ENDPOINTS = ("/api/overview", "/api/traces", "/api/components", "/api/evaluation",
             "/api/configuration")


# =================================================================
# the endpoints are read-only
# =================================================================
@pytest.mark.parametrize("path", ENDPOINTS)
def test_views_are_get_only_json_and_never_cached(api, path):
    reply = api.get(path)
    assert reply.status_code == 200
    assert reply.headers["cache-control"] == "no-store"
    assert reply.headers["content-type"].startswith("application/json")
    for method in ("post", "put", "patch", "delete"):
        refused = getattr(api, method)(path)
        assert refused.status_code in (405, 415, 413, 403), (method, refused.status_code)


def test_nothing_can_be_configured_from_the_browser(api):
    before = api.get("/api/configuration").json()
    for method in ("put", "patch", "post", "delete"):
        reply = api.request(method.upper(), "/api/configuration", json={"x": 1})
        assert reply.status_code != 200
    assert api.get("/api/configuration").json() == before
    assert before["read_only"] is True


# =================================================================
# traces: empty, session, stored, old, malformed
# =================================================================
def test_empty_traces_say_so(api):
    body = api.get("/api/traces").json()
    assert body["records"] == []
    assert body["persistence"]["session_records"] == 0
    assert body["persistence"]["stored_records"] == 0
    assert "No trace database" in body["persistence"]["stored_note"]
    assert body["stats"]["requests"] == 0
    missing = api.get("/api/traces/session-1")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"


def test_a_request_becomes_a_session_trace_without_its_text(api):
    first = ask(api, SUM_Q)
    body = api.get("/api/traces").json()
    assert [r["source"] for r in body["records"]] == ["this session"]
    item = body["records"][0]
    assert item["mode"] == "scripted demo"
    assert item["request_id"] == first["request_id"]
    assert item["input_chars"] == len(SUM_Q)
    assert item["final_graph"] == "NeuroRoute Tool" and item["has_node_runs"]
    assert body["persistence"]["session_records"] == 1
    assert "lost when it restarts" in body["persistence"]["session_note"]
    raw = api.get(f"/api/traces/{item['id']}").text
    detail = json.loads(raw)
    # Structure and timing only: no question, answer or passage text.
    assert SUM_Q not in raw and "17 * 23" not in raw
    assert not {"answer", "statement", "passages", "question"} & set(detail)
    assert detail["input_chars"] == len(SUM_Q)
    tool = next(r for r in detail["composition"]["runs"] if r["kind"] == "calc_tool")
    assert tool["status"] == "succeeded" and tool["output"]["ok"] is True
    assert tool["output"]["expression_chars"] == len("17 * 23 + 4")
    assert "value" not in tool["output"] and "expression" not in tool["output"]
    assert detail["composition"]["mode"] == "dynamic"
    assert [n["id"] for n in detail["composition"]["nodes"]] == ["calc_tool", "format_check"]


def test_trace_graph_equals_the_conversation_graph(api):
    reply = ask(api, SUM_Q)
    item = api.get("/api/traces").json()["records"][0]
    detail = api.get(f"/api/traces/{item['id']}").json()
    keep = ("node", "kind", "status", "source", "attempt")
    assert [{k: r[k] for k in keep} for r in detail["composition"]["runs"]] == [
        {k: r[k] for k in keep} for r in reply["composition"]["runs"]]
    assert detail["status"] == reply["status"] and detail["reason"] == reply["reason"]


def test_high_risk_trace_keeps_its_outcome(api):
    ask(api, RISKY, FOUR)
    item = api.get("/api/traces").json()["records"][0]
    detail = api.get(f"/api/traces/{item['id']}").json()
    assert detail["status"] == "HUMAN_REVIEW"
    assert detail["high_risk_outcome"]
    assert detail["route"]["risk"]["label"].lower().startswith("high")
    assert RISKY not in json.dumps(detail)


def test_newest_first_and_a_cap(api):
    for _ in range(3):
        ask(api, SUM_Q)
    ids = [r["id"] for r in api.get("/api/traces").json()["records"]]
    assert ids == ["session-3", "session-2", "session-1"]


def test_stored_new_old_and_broken_rows(api, tmp_path):
    new, _ = app.run_demo(SIMPLE, ONE)
    old = dataclasses.asdict(new)
    old.pop("node_runs")                       # a trace saved before node records
    db = tmp_path / "calls.db"
    with sqlite3.connect(db) as conn:
        conn.execute(SCHEMA)
        for i, data in enumerate((dataclasses.asdict(new), old)):
            conn.execute("INSERT INTO traces (request_id, timestamp, trace_json) VALUES (?, ?, ?)",
                         (f"r{i}", 1_800_000_000.0 + i, json.dumps(data, default=str)))
        conn.execute("INSERT INTO traces (request_id, timestamp, trace_json) VALUES ('bad', 1, 'not json')")
    config.CALLS_DB_PATH = db
    try:
        body = api.get("/api/traces").json()
        assert body["persistence"]["stored_records"] == 2
        assert "could not be read" in body["persistence"]["stored_note"]
        by = {r["id"]: r for r in body["records"]}
        assert all(r["source"] == "stored" for r in by.values())
        flags = sorted(r["has_node_runs"] for r in by.values())
        assert flags == [False, True]
        old_item = next(r for r in by.values() if not r["has_node_runs"])
        detail = api.get(f"/api/traces/{old_item['id']}")
        assert detail.status_code == 200          # an old trace does not break the view
        assert detail.json()["has_node_runs"] is False
        assert detail.json()["mode"] is None       # the mode was never stored
    finally:
        config.CALLS_DB_PATH = tmp_path / "none.db"


def test_a_request_is_not_listed_twice(api, tmp_path):
    reply = ask(api, SUM_Q)
    trace, _ = app.run_demo(SUM_Q)
    data = dataclasses.asdict(trace)
    data["request_id"] = reply["request_id"]
    db = tmp_path / "calls.db"
    with sqlite3.connect(db) as conn:
        conn.execute(SCHEMA)
        conn.execute("INSERT INTO traces (request_id, timestamp, trace_json) VALUES (?, 1, ?)",
                     (reply["request_id"], json.dumps(data, default=str)))
    config.CALLS_DB_PATH = db
    try:
        records = api.get("/api/traces").json()["records"]
        assert [r["request_id"] for r in records].count(reply["request_id"]) == 1
    finally:
        config.CALLS_DB_PATH = tmp_path / "none.db"


# =================================================================
# components: source labels and honest load status
# =================================================================
def rows(api):
    return {r["component"]: r for r in api.get("/api/components").json()["rows"]}


def named(table, start):
    return next(v for k, v in table.items() if k.startswith(start))


def test_component_sources_are_labelled_honestly(api):
    table = rows(api)
    assert named(table, "Calculator tool")["source"] == "real"
    assert named(table, "Verifier")["source"] == "fake"
    assert named(table, "Language model (offline demo)")["source"] == "scripted"
    live = named(table, "Language model (live Gemini")
    assert live["source"] == "unavailable" and live["active"] is False
    assert named(table, "Local generative model")["source"] == "not_built"
    assert named(table, "Evidence check")["source"] == "off"
    assert named(table, "Similarity risk layer")["source"] == "off"
    assert named(table, "Vision and audio")["source"] == "not_built"
    assert named(table, "Reliability evidence")["source"] == "not_built"


def test_only_a_present_component_is_active(api):
    for row in rows(api).values():
        assert row["source"] in {"real", "scripted", "fake", "off", "unavailable",
                                 "untested", "not_built", "unknown"}
        assert isinstance(row["active"], bool)
        if row["source"] in ("off", "unavailable", "not_built"):
            assert row["active"] is False, row["component"]


def test_search_is_not_called_loaded_until_it_ran(api):
    search = lambda: named(rows(api), "Handbook search")["load status"]  # noqa: E731
    assert search() == "not loaded in this session"
    ask(api, HANDBOOK, THREE)
    assert search().startswith("loaded")


def test_scripted_and_fake_components_are_never_called_real(api):
    table = rows(api)
    for start in ("Language model (offline demo)", "Verifier"):
        row = named(table, start)
        assert row["source"] != "real"
        assert "not a model" in row["load status"]


# =================================================================
# evaluation: absent, present, partial
# =================================================================
def test_missing_reports_are_reported_missing(api):
    body = api.get("/api/evaluation").json()
    assert all(f["present"] is False for f in body["files"])
    assert body["paired"]["view"] is None and body["paired"]["problem"]
    assert body["development"] is None and body["development_problem"]
    assert body["nli_diagnostic"] is None and body["risk_diagnostic"] is None
    assert body["final_present"] is False
    status = {g["measurement"]: g["status"] for g in body["gaps"]}
    assert status and set(status.values()) == {"NOT MEASURED"}
    names = {e["what"]: e["status"] for e in body["estimator"]}
    assert names["Classification accuracy"] == "NOT MEASURED"
    assert names["Calibrated confidence"] == "NOT MEASURED"


def test_a_paired_report_keeps_structure_latency_and_quality_apart(api, tmp_path):
    evaluate.paired_demo(out=tmp_path / "paired.json")
    body = api.get("/api/evaluation").json()
    view = body["paired"]["view"]
    assert view["pairs"]["eligible"] == view["pairs"]["completed"] == 4
    assert view["scripted_or_fake"] is True
    arms = [r["arm"] for r in view["structural"]]
    assert arms == [r["arm"] for r in view["latency"]] == [r["arm"] for r in view["quality"]]
    assert {"adaptive", "always_small", "always_large", "fixed_full"} == set(arms)
    assert all(r["answer quality"] == "NOT MEASURED" for r in view["quality"])
    assert all(r["measured latency (mean ms)"] == "NOT MEASURED" for r in view["latency"])
    assert view["improvement"] == "NOT MEASURED" or "NOT" in view["improvement"].upper()
    present = {f["file"]: f["present"] for f in body["files"]}
    assert present["paired.json"] is True or any(v for v in present.values())


def test_development_metrics_pass_counts_but_not_item_ids(api, tmp_path):
    metrics = {
        "label": "SYNTHETIC development measurements",
        "caveats": ["a caveat"],
        "risk_gate": {"n": 45, "fn": 15, "fp": 2, "false_negative_ids": ["r1", "r2"],
                      "recall": {"value": 0.5, "k": 15, "n": 30, "wilson_95": [0.33, 0.67]},
                      "confusion_matrix": {"actual_high": {"predicted_high": 15, "predicted_low": 15}}},
        "keyword_routing_agreement": {"note": "n", "reasoning": {"all": {"disagreement_ids": ["r9"]}}},
        "run": {"calls_to_language_models": 0, "python": "3.11", "packages": {"x": "1"}}}
    (tmp_path / "dev.json").write_text(json.dumps(metrics), encoding="utf-8")
    body = api.get("/api/evaluation").json()
    dev = body["development"]
    assert dev["risk_gate"]["fn"] == 15 and dev["risk_gate"]["recall"]["k"] == 15
    assert "keyword_routing_agreement" in dev and dev["keyword_routing_agreement"]
    text = json.dumps(body)
    assert "false_negative_ids" not in text and "disagreement_ids" not in text
    assert "packages" not in dev["run"]


def test_nli_diagnostic_is_trimmed(api, tmp_path):
    (tmp_path / "nli.json").write_text(json.dumps({
        "kind": "diagnostic", "model": "m", "device": "cpu",
        "agreement": {"agree": 24, "of": 30}, "snapshot": "models/secret/path",
        "code": {"git_head": "abc"}, "weights_sha256": "f" * 64}), encoding="utf-8")
    nli = api.get("/api/evaluation").json()["nli_diagnostic"]
    assert nli["agreement"] == {"agree": 24, "of": 30}
    assert not {"snapshot", "code", "weights_sha256"} & set(nli)


def test_a_malformed_report_does_not_break_the_page(api, tmp_path):
    for name in ("paired.json", "dev.json", "nli.json"):
        (tmp_path / name).write_text("{not json", encoding="utf-8")
    reply = api.get("/api/evaluation")
    assert reply.status_code == 200
    body = reply.json()
    assert body["paired"]["view"] is None and body["development"] is None


# =================================================================
# configuration: safe values, states, redaction
# =================================================================
def test_configuration_shows_the_safe_states(api):
    sections = {s["title"]: {r["setting"]: r for r in s["rows"]}
                for s in api.get("/api/configuration").json()["sections"]}
    spend = sections["Spending and live access"]
    assert spend["Billing"]["value"] == "never enabled"
    assert spend["Live calls switch"]["value"] == "off"
    assert spend["This server"]["value"] == "offline demonstration"
    assert sections["Acceptance and evidence"]["Evidence check"]["value"] == "OFF"
    risk = sections["Risk gate"]
    assert risk["Similarity risk layer"]["value"] == "DISABLED"
    assert risk["Validation"]["value"] == "NOT validated"
    budgets = next(v for k, v in sections.items() if k.startswith("Execution budgets"))
    assert {"max_calls", "max_seconds", "max_escalations", "top_k"} <= set(budgets)
    assert set(sections) >= {"Models"}


def test_secrets_are_redacted_by_name_and_by_shape():
    out = app.redact({"api_key": "x", "GEMINI_API_KEY": "y", "Token": "t",
                      "keyword_routing_agreement": 1, "tokens_in": 3,
                      "note": f"key is {CANARY}", "bearer": "Bearer abcdefghijklmnop123456",
                      "model": "models--sentence-transformers--all-MiniLM-L6-v2",
                      "nested": {"password": "p", "ok": [CANARY, "fine"]}})
    assert out["api_key"] == out["GEMINI_API_KEY"] == out["Token"] == "[redacted]"
    assert out["keyword_routing_agreement"] == 1 and out["tokens_in"] == 3
    assert CANARY not in json.dumps(out)
    assert "abcdefghijklmnop123456" not in json.dumps(out)
    assert out["model"].startswith("models--")       # a model id is not a secret
    assert out["nested"] == {"password": "[redacted]", "ok": ["[redacted]", "fine"]}


def test_a_credential_in_a_setting_never_reaches_the_response(api, monkeypatch):
    monkeypatch.setattr(config, "MODELS", {"small": CANARY, "api_key": "zzz"})
    text = api.get("/api/configuration").text
    assert CANARY not in text and "zzz" not in text
    assert "[redacted]" in text


def test_no_view_returns_an_environment_secret(api, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", CANARY)
    ask(api, SUM_Q)
    for path in ENDPOINTS:
        assert CANARY not in api.get(path).text, path
    item = api.get("/api/traces").json()["records"][0]
    assert CANARY not in api.get(f"/api/traces/{item['id']}").text


# =================================================================
# the React helpers, run for real under Node
# =================================================================
SCRIPT = """
const dash = await import(process.argv[2])
const exe = await import(process.argv[3])
let text = ''
for await (const part of process.stdin) text += part
const { calls, detail, reply } = JSON.parse(text)
const out = calls.map(({ fn, args }) => dash[fn](...args))
let graph = null
if (detail) {
  const r = dash.traceAsResult(detail)
  const mine = (x) => exe.buildExecutionGraph(x).nodes.map((n) => [n.id, n.state, n.source])
  graph = { result: r, trace: mine(r), reply: reply ? mine(reply) : null }
}
console.log(JSON.stringify({ out, graph }))
"""


@pytest.fixture
def helpers(tmp_path):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is not installed")
    script = tmp_path / "dash.mjs"
    script.write_text(SCRIPT, encoding="utf-8")

    def run(calls=(), detail=None, reply=None):
        done = subprocess.run(
            [node, str(script), (FRONT / "lib/dashboard.ts").as_uri(),
             (FRONT / "lib/execution.ts").as_uri()],
            input=json.dumps({"calls": [{"fn": f, "args": a} for f, a in calls],
                              "detail": detail, "reply": reply}),
            capture_output=True, text=True, encoding="utf-8", timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run


def test_helpers_never_turn_missing_data_into_numbers(helpers):
    got = helpers([
        ("fmtRate", [None]), ("fmtRate", [{"value": 0.5}]),
        ("fmtRate", [{"value": 0.5, "k": 15, "n": 30, "wilson_95": [0.33, 0.67]}]),
        ("fmtInt", [None]), ("fmtInt", [0]), ("fmtWall", ["x"]), ("fmtWall", [250]),
        ("fmtWall", [2500]), ("fmtWhen", [None]), ("fmtWhen", ["nonsense"]),
        ("measured", ["NOT MEASURED"]), ("measured", ["12 ms"]), ("measured", [None]),
        ("configText", [None]), ("configText", [True]), ("configText", [[]]),
        ("configText", [["a", "b"]]), ("screenSafe", [CANARY]), ("screenSafe", ["fine"]),
    ])["out"]
    assert got == [
        "not recorded", "not recorded", "50% (15 of 30), 95% interval 33% to 67%",
        "not recorded", "0", "not recorded", "250.0 ms", "2.50 s",
        "time not recorded", "nonsense", False, True, False,
        "not recorded", "on", "none", "a, b", "[redacted]", "fine"]


def test_component_labels_default_to_unknown_and_inactive(helpers):
    got = helpers([("componentSource", ["real"]), ("componentSource", ["quantum"]),
                   ("componentSource", [None]), ("isActive", [{}]),
                   ("isActive", [{"active": "yes"}]), ("isActive", [{"active": True}])])["out"]
    assert got == ["real", "unknown", "unknown", False, False, True]


def test_origin_wording_never_calls_scripted_or_stored_real(helpers):
    got = helpers([("traceOrigin", [{"source": "this session", "mode": "scripted demo"}]),
                   ("traceOrigin", [{"source": "this session", "mode": "live"}]),
                   ("traceOrigin", [{"source": "stored", "mode": None}])])["out"]
    assert [g["real"] for g in got] == [False, True, False]
    assert "scripted" in got[0]["text"] and "not recorded" in got[2]["text"]


def test_table_columns_are_the_union_of_the_keys(helpers):
    got = helpers([("tableColumns", [[{"a": 1}, {"b": 2, "a": 3}, {}]])])["out"]
    assert got == [["a", "b"]]


def test_trace_detail_draws_the_same_graph_as_the_conversation(api, helpers):
    reply = ask(api, RISKY, FOUR)
    item = api.get("/api/traces").json()["records"][0]
    detail = api.get(f"/api/traces/{item['id']}").json()
    shown = helpers(detail=detail, reply=reply)["graph"]
    assert shown["trace"] == shown["reply"] and len(shown["trace"]) >= 5
    assert shown["result"]["answer"] is None and shown["result"]["passages"] == []
    assert shown["result"]["trace_saved"] is True


def test_an_old_trace_without_composition_still_converts(helpers):
    """SYNTHETIC: a minimal stored-trace detail with nothing recorded."""
    detail = {"id": "stored-1", "source": "stored", "mode": None, "at": None, "request_id": "r",
              "input_chars": None, "status": "ERROR", "reason": None, "graph": None,
              "final_graph": None, "level": None, "ms": None, "escalations": 0,
              "model_calls": None, "node_runs": 0, "has_node_runs": False}
    got = helpers(calls=[("traceAsResult", [detail])])["out"][0]
    assert got["composition"] is None and got["checks"] == [] and got["escalations"] == []
    assert got["mode"] == "offline" and got["stopped_early"] is False


# =================================================================
# navigation and the single source of truth (static checks)
# =================================================================
def read(name):
    return (FRONT / name).read_text(encoding="utf-8")


def test_navigation_has_all_six_views():
    text = read("App.tsx")
    for label in ("Chat", "System overview", "Graph Explorer", "Execution Traces",
                  "Evaluation", "Components", "Configuration"):
        assert f"label: '{label}'" in text, label
    for view in ("<Traces />", "<ComponentsView />", "<EvaluationView />",
                 "<ConfigurationView />", "<Journey", "<OverviewView />"):
        assert view in text, view


def test_views_fetch_only_through_the_api_module_and_hold_no_catalogue():
    for name in ("components/Traces.tsx", "components/Dashboards.tsx", "components/Overview.tsx",
                 "components/Shared.tsx", "lib/dashboard.ts"):
        text = read(name)
        assert "fetch(" not in text, name              # only lib/api.ts talks to the server
    api = read("lib/api.ts")
    for path in ("/api/overview", "/api/traces", "/api/components", "/api/evaluation", "/api/configuration"):
        assert path in api
    dash = read("components/Dashboards.tsx")
    for invented in ("Handbook search (MiniLM", "Calculator tool", "SIMILARITY_ENABLED",
                     "max_calls"):
        assert invented not in dash, invented         # the backend names components and settings


def test_configuration_view_has_no_editing_controls():
    text = read("components/Dashboards.tsx")
    section = text[text.index("export function ConfigurationView"):]
    for control in ("<input", "<textarea", "<select", "<Textarea", "<Input", "onChange", "<form", "method="):
        assert control not in section, control


def test_api_types_name_the_new_reports():
    text = read("lib/api.ts")
    for name in ("TraceList", "TraceDetail", "ComponentReport", "EvaluationReport",
                 "ConfigurationReport", "getTraces", "getTrace", "getComponents",
                 "getEvaluation", "getConfiguration"):
        assert name in text, name


def test_nothing_risky_was_switched_on():
    assert config.LIVE_CALLS_ENABLED is False
    assert app.load_similarity().scorer is None
    assert len(config.RISK_CATEGORIES) == 6


# =================================================================
# R2 completion: Overview and the security audit (synthetic values only)
# =================================================================
def test_overview_endpoint_empty_state_is_zero_not_missing(api):
    body = api.get("/api/overview").json()
    assert body["requests"]["total"] == 0
    empty = body["requests"]["by_origin"]["this session"]
    assert (empty["requests"], empty["first"], empty["last"], empty["outcomes"], empty["escalated"]) == (0, None, None, {}, 0)
    assert body["combined"]["outcomes"] == {} and body["combined"]["routing"] == {}
    assert body["requests"]["by_origin"]["stored"]["outcomes"] == {}
    assert body["latency"]["by_origin"] == {} and body["node_timing"]["rows"] == []
    assert body["readiness"]["total"] == len(api.get("/api/components").json()["rows"])
    assert {m["status"] for m in body["measured"]} == {"measured", "NOT MEASURED"}


def test_overview_counts_match_the_trace_list_and_split_by_origin(api, tmp_path):
    ask(api, SUM_Q)
    ask(api, RISKY, FOUR)
    trace, _ = app.run_demo(SIMPLE, ONE)
    db = tmp_path / "calls.db"
    stored_db(db, [trace])
    config.CALLS_DB_PATH = db
    try:
        over = api.get("/api/overview").json()
        listed = api.get("/api/traces").json()
        assert over["requests"]["total"] == len(listed["records"]) == 3
        origin = over["requests"]["by_origin"]
        assert origin["this session"]["requests"] == 2 and origin["stored"]["requests"] == 1
        assert over["combined"]["outcomes"] == listed["stats"]["by_status"]
        assert over["combined"]["routing"] == listed["stats"]["by_graph"]
        assert over["combined"]["outcomes"].get("ACCEPTED", 0) == 0
        assert "COMBINED" in over["combined"]["label"]
        # each source is counted on its own and the two add up to the combined figure
        mine, stored = origin["this session"], origin["stored"]
        assert sum(mine["outcomes"].values()) == 2 and sum(stored["outcomes"].values()) == 1
        for key in set(mine["outcomes"]) | set(stored["outcomes"]):
            assert mine["outcomes"].get(key, 0) + stored["outcomes"].get(key, 0) == over["combined"]["outcomes"][key]
        assert mine["escalated"] + stored["escalated"] == over["combined"]["escalated"]
        assert mine["first"] and stored["first"]          # real time windows, per source
        assert set(over["latency"]["by_origin"]) <= {"this session", "stored"}
        assert "not model latency" in over["latency"]["note"] and "do not record" in over["latency"]["note"]
        # scripted node timings are shown but never marked usable for an estimate
        assert all(r["used for estimates"] != "yes" for r in over["node_timing"]["rows"]
                   if "real" not in r["component"])
    finally:
        config.CALLS_DB_PATH = tmp_path / "none.db"


def test_overview_readiness_matches_the_components_page(api):
    over = api.get("/api/overview").json()["readiness"]
    comps = api.get("/api/components").json()["rows"]
    assert over["real"] == sum(r["source"] == "real" for r in comps)
    assert [(r["component"], r["source"], r["active"]) for r in over["rows"]] == \
           [(r["component"], r["source"], r["active"]) for r in comps]


def test_redaction_catches_alternate_names_but_keeps_ordinary_settings():
    secret_names = ["accessToken", "clientSecret", "SECRETKEY", "Authorization", "Set-Cookie",
                    "api-key", "X_AUTH", "db_password", "privateKey", "refresh_token", "pwd"]
    for name in secret_names:
        assert app.redact({name: "synthetic"})[name] == "[redacted]", name
    plain = ["keyword_routing_agreement", "tokens_in", "tokens_out", "top_k", "models", "max_calls",
             "author_note", "monkey", "authority_label", "similarity_cutoff"]
    for name in plain:
        assert app.redact({name: "v"})[name] == "v", name


def test_redaction_masks_credential_shaped_values_of_other_providers():
    samples = ["ghp_" + "a1B2c3D4" * 4, "AKIA" + "ABCDEFGHIJKLMNOP", "xoxb-1234567890-abcdef",
               "eyJhbGciOiJIUzI1.eyJzdWIiOiIxMjM0.SflKxwRJSMeKKF2QT4"]
    for s in samples:
        assert s not in json.dumps(app.redact({"note": f"value {s} here", "list": [s]})), s
    assert app.redact({"a": [{"b": {"c": ["models--sentence-transformers--all-MiniLM-L6-v2"]}}]}) == \
        {"a": [{"b": {"c": ["models--sentence-transformers--all-MiniLM-L6-v2"]}}]}


def test_a_credential_typed_into_a_question_never_reaches_any_view(api):
    ask(api, f"My key is {CANARY}. What is 2 + 2?")
    ask(api, f"Can I share the admin password {CANARY} with a visitor?", FOUR)
    for path in (*ENDPOINTS, "/api/overview"):
        assert CANARY not in api.get(path).text, path
    for item in api.get("/api/traces").json()["records"]:
        assert CANARY not in api.get(f"/api/traces/{item['id']}").text


def test_secrets_stored_in_every_trace_field_are_masked(api, tmp_path):
    trace, _ = app.run_demo(SIMPLE, ONE)
    data = dataclasses.asdict(trace)
    data["totals"]["reason"] = f"failed with key {CANARY}"
    data["escalations"] = [{"n": 1, "reason": f"x {CANARY}", "action": f"y {CANARY}"}]
    for run in data.get("node_runs", []):
        run["error"] = f"boom {CANARY}"
        run["reason"] = CANARY
        run["input"] = {"summary": CANARY, "api_key": "zz-synthetic"}
        run["output"] = {"text": f"Bearer {'a' * 24}"}
    db = tmp_path / "calls.db"
    with sqlite3.connect(db) as conn:
        conn.execute(SCHEMA)
        conn.execute("INSERT INTO traces (request_id, timestamp, trace_json) VALUES ('r', 1, ?)",
                     (json.dumps(data, default=str),))
    config.CALLS_DB_PATH = db
    try:
        for path in ("/api/traces", "/api/overview"):
            assert CANARY not in api.get(path).text
        item = api.get("/api/traces").json()["records"][0]
        text = api.get(f"/api/traces/{item['id']}").text
        assert CANARY not in text and "zz-synthetic" not in text and "a" * 24 not in text
    finally:
        config.CALLS_DB_PATH = tmp_path / "none.db"


def test_errors_carry_no_environment_or_credential(api, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", CANARY)
    for reply in (api.get("/api/traces/" + CANARY), api.get("/api/traces/%00"),
                  api.get("/api/traces/../../.env"), api.get("/api/nope"),
                  api.post("/api/traces"), api.post("/api/query", json={"question": ""})):
        assert reply.status_code >= 400
        assert CANARY not in reply.text and ".env" not in reply.text.replace("/api/traces/../../.env", "")
        assert "Traceback" not in reply.text


def test_a_broken_view_does_not_leak_its_exception(api, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError(f"secret {CANARY}")
    monkeypatch.setattr(app, "configuration_view", boom)
    reply = api.get("/api/configuration")
    assert reply.status_code >= 500 and CANARY not in reply.text


def test_calculator_expression_stays_withheld_in_every_trace_surface(api):
    ask(api, "What is 123 * 456 + 7?")
    item = api.get("/api/traces").json()["records"][0]
    blobs = [api.get(p).text for p in ("/api/traces", "/api/overview", f"/api/traces/{item['id']}")]
    for blob in blobs:
        assert "123 * 456" not in blob and "56095" not in blob


def test_configuration_comes_from_live_settings_not_a_copy(api, monkeypatch):
    monkeypatch.setattr(config, "MAX_EXECUTION_STEPS", 11)
    sections = {s["title"]: {r["setting"]: r["value"] for r in s["rows"]}
                for s in api.get("/api/configuration").json()["sections"]}
    budgets = next(v for k, v in sections.items() if k.startswith("Execution budgets"))
    assert 11 in budgets.values()


def test_overview_page_separates_sources_before_the_combined_total():
    text = read("components/Overview.tsx")
    assert text.index("<OriginPanel title=\"This API session\"") < text.index("Combined (both sources together)")
    assert "data.combined.label" in text and "(combined)" in text
    assert "data.outcomes" not in text and "data.routing" not in text   # no unlabelled mixed totals
