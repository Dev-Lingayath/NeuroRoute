"""Phase 2: the seven-page dashboard.

TEST DOUBLES ONLY: the scripted model of the offline demo, a fake search
index and temporary result and trace files. They show the pages read what
the backend recorded and say nothing about answer quality or latency.
Every page is run under Streamlit's AppTest."""
from __future__ import annotations

import dataclasses
import json
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app
import config
import executor
import router
from test_api import BASE, _loopback  # noqa: F401
from test_app import fake_index, fake_search, this_computer_only  # noqa: F401

ROOT = Path(app.__file__).resolve().parent
NAMES = list(app.SCENARIOS)
ONE, TWO, THREE, FOUR = NAMES
SCHEMA = ("CREATE TABLE traces (id INTEGER PRIMARY KEY AUTOINCREMENT, "
          "request_id TEXT, timestamp REAL, trace_json TEXT)")


@pytest.fixture(autouse=True)
def never_read_the_key_file(monkeypatch):
    """enable_live() loads the key file. No test here may reach it."""
    import dotenv

    def refuse(*_args, **_kwargs):
        raise AssertionError("a dashboard test tried to read the key file")

    monkeypatch.setattr(dotenv, "load_dotenv", refuse)


@pytest.fixture(autouse=True)
def isolated_files(monkeypatch, tmp_path):
    """No page reads the real trace database or the real result files."""
    monkeypatch.setattr(config, "CALLS_DB_PATH", tmp_path / "none.db")
    monkeypatch.setattr(app, "DEV_METRICS", tmp_path / "dev.json")
    monkeypatch.setattr(app, "FINAL_METRICS", tmp_path / "final.json")
    monkeypatch.setattr(app, "NLI_DIAGNOSTIC", tmp_path / "nli.json")
    monkeypatch.setattr(app, "RISK_DIAGNOSTIC", tmp_path / "risk.md")
    monkeypatch.setattr(config, "RELIABILITY_PATH", tmp_path / "rel.json")


def run(name, question=None):
    return app.run_demo(question or app.SCENARIOS[name].question, name)[0]


def record(trace, source="this session", label="test", at=1_800_000_000.0):
    return {"key": f"{source}-{id(trace)}", "source": source, "label": label,
            "at": at, "trace": trace, "mode": "scripted demo"}


def stored_db(path, traces):
    with sqlite3.connect(path) as conn:
        conn.execute(SCHEMA)
        for i, trace in enumerate(traces):
            conn.execute(
                "INSERT INTO traces (request_id, timestamp, trace_json) "
                "VALUES (?, ?, ?)",
                (f"r{i}", 1_800_000_000.0 + i, json.dumps(
                    dataclasses.asdict(trace), default=str)))


def page(function, history=None, **state):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string(f"import app\napp.{function}()",
                             default_timeout=60)
    if history is not None:
        at.session_state[app.HISTORY_KEY] = history
    for key, value in state.items():
        at.session_state[key] = value
    return at


@pytest.fixture
def diagrams(monkeypatch):
    """Capture what the pages hand to st.mermaid_chart (AppTest does not
    expose it as an element)."""
    import streamlit

    seen = []
    monkeypatch.setattr(streamlit, "mermaid_chart",
                        lambda body, **kw: seen.append((body, kw)))
    return seen


def text_of(at):
    parts = []
    for kind in ("markdown", "caption", "info", "warning", "error",
                 "subheader", "title"):
        parts += [str(e.value) for e in at.get(kind)]
    return "\n".join(parts)


# =================================================================
# Structure: seven pages, inside the seven allowed modules
# =================================================================
def test_seven_pages_in_the_requested_order():
    assert [p[1] for p in app.PAGES] == [
        "Overview", "Playground", "Live Graph Explorer", "Execution Traces",
        "Models & Components", "Evaluation", "Configuration & Budgets"]
    paths = [p[3] for p in app.PAGES]
    assert len(set(paths)) == 7 and all(p.isidentifier() for p in paths)


def test_page_icons_are_real_material_symbols():
    from streamlit.material_icon_names import ALL_MATERIAL_ICONS

    for _func, _title, icon, *_ in app.PAGES:
        assert icon.startswith(":material/") and icon.endswith(":")
        assert icon[len(":material/"):-1] in ALL_MATERIAL_ICONS


def test_every_page_is_a_function_and_one_is_the_default():
    for func, *_ in app.PAGES:
        assert callable(getattr(app, func))
    assert app.DEFAULT_PAGE in [p[0] for p in app.PAGES]
    assert app.DEFAULT_PAGE == "playground"


def test_still_exactly_seven_python_modules():
    assert sorted(p.name for p in ROOT.glob("*.py")) == sorted(
        f"{n}.py" for n in ("app", "config", "data_prep", "evaluate",
                            "executor", "llm_client", "router"))
    for folder in ("pages", "app_pages"):
        assert not list((ROOT / folder).glob("*.py")) \
            if (ROOT / folder).is_dir() else True


def test_theme_is_dark_and_fetches_nothing():
    text = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert 'base = "dark"' in text
    assert "gatherUsageStats = false" in text
    assert "http" not in text.lower() and "fontFaces" not in text


def test_the_pages_use_no_html_or_css_injection():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    for banned in ("unsafe_allow_html", "<style", "st.html("):
        assert banned not in source


# =================================================================
# Drawing a graph from what the backend recorded
# =================================================================
def test_merged_nodes_follow_the_canonical_order_and_keep_unknown_kinds():
    trace = run(THREE)
    comp = app.composition_out(trace)
    nodes = app.merged_nodes(comp)
    assert [n["id"] for n in nodes] == config.canonical_steps(
        [n["id"] for n in nodes])
    assert [n["kind"] for n in nodes] == list(trace.graph.steps)
    comp.runs.append(app.NodeRunOut(
        node="mystery", kind="mystery", label="mystery", status="succeeded",
        attempt=1, escalation=0, started_ms=0, ms=1, needs=[], planned=True,
        input={}, output={}, error=None, reason=None))
    merged = app.merged_nodes(comp)
    assert merged[-1]["id"] == "mystery"          # unknown kinds go last


def test_diagram_has_one_box_per_node_and_one_arrow_per_dependency():
    trace = run(FOUR)
    nodes = app.merged_nodes(app.composition_out(trace))
    text = app.graph_diagram(nodes, app.node_states(trace.node_runs))
    assert text.startswith("flowchart LR")
    boxes = [line for line in text.splitlines() if '["' in line]
    arrows = [line for line in text.splitlines() if " --> " in line]
    assert len(boxes) == len(nodes)
    assert len(arrows) == sum(len(n["needs"]) for n in nodes)
    for node in nodes:
        assert config.node_label(node["kind"]) in text


def test_diagram_colours_follow_the_recorded_status():
    trace = run(TWO)                  # the calculator check fails once
    nodes = app.merged_nodes(app.composition_out(trace))
    states = app.node_states(trace.node_runs)
    text = app.graph_diagram(nodes, states)
    for node in nodes:
        line = next(l for l in text.splitlines()
                    if l.strip().startswith(f"n{nodes.index(node)}["))
        assert line.endswith(f":::{states[node['id']]['status']}")
    assert "failed 1 earlier" in text         # attempt 1 failed, 2 passed
    assert "x2" in text


def test_a_plan_without_records_is_drawn_neutral():
    nodes = app.merged_nodes(app.composition_out(run(ONE)))
    text = app.graph_diagram(nodes)
    assert text.count(":::planned") == len(nodes)
    assert ":::succeeded" not in text


def test_diagram_text_cannot_be_injected_and_holds_no_user_text():
    trace = run(THREE)
    nodes = app.merged_nodes(app.composition_out(trace))
    nodes[0]["label"] = 'x"]; click n0 call evil() "'
    nodes[0]["kind"] = "a<br/>b\"c"
    text = app.graph_diagram(nodes, app.node_states(trace.node_runs))
    first = next(l for l in text.splitlines() if l.strip().startswith("n0["))
    assert first.count('"') == 2 and ";" not in first
    assert "evil(" not in first
    for secret in (trace.query.text, trace.answer or "\0"):
        assert secret not in text


def test_node_states_count_attempts_failures_and_time():
    trace = run(TWO)
    states = app.node_states(trace.node_runs)
    calc = states["calc_check"]
    assert calc["attempts"] == 2 and calc["failures"] == 1
    assert calc["status"] == "succeeded"
    assert calc["ms"] == pytest.approx(sum(
        r.ms for r in trace.node_runs if r.node == "calc_check"))


def test_node_table_for_a_catalogue_graph_says_nothing_ran():
    graph = next(g for g in app.node_catalogue().graphs if g.id == "safe")
    nodes = [{"id": n.id, "kind": n.kind, "label": n.label,
              "needs": list(n.needs), "planned": True} for n in graph.nodes]
    rows = app.node_table(nodes)
    assert [r["kind"] for r in rows] == config.GRAPH_STEPS["safe"]
    assert {r["outcome"] for r in rows} == {"not run"}
    assert rows[0]["order"] == 1 and rows[-1]["needs"].count(",") == 3


def test_node_table_for_a_request_shows_each_nodes_outcome():
    trace = run(FOUR)
    nodes = app.merged_nodes(app.composition_out(trace))
    rows = app.node_table(nodes, app.node_states(trace.node_runs))
    by_kind = {r["kind"]: r for r in rows}
    assert by_kind["verify"]["outcome"] == app.NODE_STYLE[
        app.node_states(trace.node_runs)["verify"]["status"]][2]
    assert by_kind["retrieve"]["outcome"] == "Succeeded"
    assert all(r["role"] in ("generator", "context", "check") for r in rows)


def test_run_rows_one_per_record_in_written_order():
    trace = run(TWO)
    rows = app.run_rows(trace.node_runs)
    assert len(rows) == len(trace.node_runs)
    assert [r["kind"] for r in rows] == [r.kind for r in trace.node_runs]
    assert rows[2]["status"] == "Failed" and rows[2]["kind"] == "calc_check"
    assert "wrong_result" in rows[2]["output"]
    assert rows[0]["duration"].endswith("ms")


def test_timeline_data_leaves_out_nodes_that_never_ran(configure):
    configure(MAX_EXECUTION_STEPS=3)
    trace = run(FOUR)
    data = app.timeline_data(trace.node_runs)
    ran = [r for r in trace.node_runs if r.attempt > 0]
    assert len(data) == len(ran) < len(trace.node_runs)
    assert all(row["end"] >= row["start"] for row in data)


# =================================================================
# Stored and old traces
# =================================================================
def test_a_stored_trace_round_trips_to_the_same_drawing():
    trace = run(TWO)
    again = app.trace_from_dict(json.loads(json.dumps(
        dataclasses.asdict(trace), default=str)))
    assert app.composition_out(again) == app.composition_out(trace)
    assert again.status == trace.status and again.escalations == \
        trace.escalations


def test_an_old_trace_without_node_runs_loads_and_draws_its_plan():
    data = json.loads(json.dumps(dataclasses.asdict(run(THREE)),
                                 default=str))
    data.pop("node_runs")
    data["graph"].pop("nodes")
    data["totals"].pop("final_nodes")
    data["future_field"] = 1                    # unknown keys are ignored
    trace = app.trace_from_dict(data)
    assert trace.node_runs == [] and trace.graph.nodes == []
    comp = app.composition_out(trace)
    assert [n.kind for n in comp.nodes] == list(trace.graph.steps)
    assert comp.runs == []
    assert app.trace_summary(record(trace))["has_node_runs"] is False


def test_damaged_pieces_become_empty_not_errors():
    trace = app.trace_from_dict({
        "request_id": "x", "query": "not a dict", "graph": {"name": "fast"},
        "steps": [{"no": "node"}, 5], "checks": {"a": 1},
        "node_runs": [{"kind": "retrieve"}, "x"], "decision": [],
        "escalations": ["x", {"n": 1}]})
    assert trace.graph is None and trace.steps == [] and trace.checks == {}
    assert trace.node_runs == [] and trace.decision is None
    assert trace.escalations == [{"n": 1}]


def test_load_stored_traces_reads_rows_newest_first_and_skips_bad_ones(
        tmp_path):
    first, second = run(ONE), run(THREE)
    stored_db(tmp_path / "t.db", [first, second])
    with sqlite3.connect(tmp_path / "t.db") as conn:
        conn.execute("INSERT INTO traces (request_id, timestamp, "
                     "trace_json) VALUES ('bad', 1, 'not json')")
    records, note = app.load_stored_traces(path=tmp_path / "t.db")
    assert [r["trace"].graph.name for r in records] == ["grounded", "fast"]
    assert "1 stored trace" in note
    assert all(r["source"] == "stored" for r in records)
    newest_only, note = app.load_stored_traces(limit=1,
                                               path=tmp_path / "t.db")
    assert newest_only == [] and "1 stored trace" in note  # the bad row
    two, _ = app.load_stored_traces(limit=2, path=tmp_path / "t.db")
    assert [r["trace"].graph.name for r in two] == ["grounded"]


def test_load_stored_traces_never_raises_or_writes(tmp_path):
    assert app.load_stored_traces(path=tmp_path / "missing.db")[0] == []
    plain = tmp_path / "plain.db"
    sqlite3.connect(plain).close()              # a database with no table
    records, note = app.load_stored_traces(path=plain)
    assert records == [] and "could not be read" in note
    garbage = tmp_path / "garbage.db"
    garbage.write_bytes(b"this is not a database")
    assert app.load_stored_traces(path=garbage)[0] == []
    good = tmp_path / "good.db"
    stored_db(good, [run(ONE)])
    before = good.read_bytes()
    app.load_stored_traces(path=good)
    assert good.read_bytes() == before


def test_remember_keeps_the_newest_first_and_is_capped():
    state = {}
    first = app.remember(state, run(ONE), "a", False)
    second = app.remember(state, run(TWO), "b", True)
    assert [r["key"] for r in state[app.HISTORY_KEY]] == [
        second["key"], first["key"]]
    assert second["mode"] == "live" and first["mode"] == "scripted demo"
    for _ in range(app.HISTORY_LIMIT + 5):
        app.remember(state, run(ONE), "c", False)
    assert len(state[app.HISTORY_KEY]) == app.HISTORY_LIMIT


def test_summary_and_statistics_come_from_the_traces():
    records = [record(run(n)) for n in NAMES]
    summary = app.trace_summary(records[1])
    assert summary["escalations"] == 1 and summary["status"] == \
        "RETURNED_UNVERIFIED"
    assert summary["node_runs"] == len(records[1]["trace"].node_runs)
    stats = app.overview_stats(records)
    assert stats["requests"] == 4 and stats["escalated"] >= 1
    assert sum(stats["by_graph"].values()) == 4
    assert stats["by_status"]["HUMAN_REVIEW"] == sum(
        r["trace"].status == "HUMAN_REVIEW" for r in records)
    assert stats["timing"]["this session"]["n"] == 4
    assert (stats["timing"]["this session"]["min"]
            <= stats["timing"]["this session"]["median"]
            <= stats["timing"]["this session"]["max"])
    assert app.overview_stats([])["timing"] == {}


def test_an_untimed_trace_is_not_given_a_latency():
    trace = run(ONE)
    trace.totals.pop("ms")
    stats = app.overview_stats([record(trace)])
    assert stats["timing"] == {}
    assert app.format_ms(None) == app.NOT_RECORDED


def test_export_holds_structure_and_timing_but_no_text():
    trace = run(THREE)
    text = app.trace_export(record(trace))
    data = json.loads(text)
    assert data["format"] == "neuroroute-trace-view/1"
    assert [r["kind"] for r in data["node_runs"]] == [
        r.kind for r in trace.node_runs]
    for secret in (trace.query.text, trace.answer or "\0",
                   "Visitors", "ANSWER:"):
        assert secret not in text
    for passage in app.run_demo(app.SCENARIOS[THREE].question, THREE)[1]:
        assert passage.text not in text


# =================================================================
# Components, evaluation and configuration
# =================================================================
def by_name(rows):
    return {r["component"].split(" (")[0]: r for r in rows}


def test_component_report_separates_real_scripted_mock_and_missing():
    rows = by_name(app.component_report(False))
    assert rows["Calculator tool"]["type"] == "Real"
    assert rows["Calculator tool"]["load status"].startswith("self-check "
                                                             "passed")
    kinds = {r["component"]: r["type"]
             for r in app.component_report(False)}
    assert kinds["Language model (offline demo)"] == "Scripted"
    assert kinds["Language model (live Gemini free tier)"] == "Unavailable"
    assert kinds["Local generative model"] == "Not built"
    assert kinds["Verifier"] == "Mock"
    assert kinds["Vision and audio"] == "Not built"
    assert kinds["Reliability evidence (calibration)"] == "Not built"
    assert kinds["Evidence check (NLI, DeBERTa-small)"] == "Off"
    assert {r["type"] for r in app.component_report(False)} <= set(
        app.KIND_STYLE)


def test_files_on_disk_do_not_count_as_loaded():
    rows = {r["component"]: r for r in app.component_report(False)}
    search = rows["Handbook search (MiniLM + ChromaDB)"]
    assert search["load status"] == "not loaded in this session"
    nli = rows["Evidence check (NLI, DeBERTa-small)"]
    assert "loaded" not in nli["load status"].replace("not loaded", "")
    off = app.component_report(False, nli=None)
    assert "loaded in this process" not in json.dumps(off)


def test_load_status_follows_what_this_process_did():
    ok = by_name(app.component_report(
        False, retriever_state=("loaded", None)))
    assert ok["Handbook search"]["load status"].startswith("loaded")
    bad = by_name(app.component_report(
        False, retriever_state=("unavailable", "index missing")))
    assert "FAILED: index missing" in bad["Handbook search"]["load status"]

    nli = executor.LocalNLI(loader=lambda folder: None)
    waiting = by_name(app.component_report(False, nli=nli))
    assert waiting["Evidence check"]["load status"] == \
        "switched on, not loaded yet"
    nli.load_error = "the model is not on this computer"
    broken = by_name(app.component_report(False, nli=nli))
    assert broken["Evidence check"]["type"] == "Unavailable"
    nli.load_error, nli._model = None, object()
    loaded = by_name(app.component_report(False, nli=nli))
    assert loaded["Evidence check"]["load status"] == \
        "loaded in this process"
    assert loaded["Evidence check"]["type"] == "Untested"


def test_missing_files_and_a_reliability_file_change_the_report(
        monkeypatch, tmp_path):
    monkeypatch.setattr(config, "KB_DIR", tmp_path / "no_kb")
    rows = by_name(app.component_report(False))
    assert rows["Handbook search"]["type"] == "Unavailable"
    assert rows["Handbook search"]["available"] == "files missing"
    (tmp_path / "rel.json").write_text("{}", encoding="utf-8")
    rows = by_name(app.component_report(False))
    assert rows["Reliability evidence"]["type"] == "Real"


def test_live_mode_changes_the_language_model_and_verifier_rows():
    rows = {r["component"]: r for r in app.component_report(True)}
    assert rows["Language model (offline demo)"]["type"] == "Off"
    assert rows["Language model (live Gemini free tier)"]["type"] == \
        "Untested"
    assert rows["Verifier"]["type"] == "Unavailable"   # no approved model


def test_a_broken_calculator_is_reported_not_hidden(monkeypatch):
    monkeypatch.setattr(executor, "safe_eval", lambda expr: 5)
    assert "gave 5" in app.calculator_self_check()
    row = by_name(app.component_report(False))["Calculator tool"]
    assert row["type"] == "Unavailable"
    assert row["load status"].startswith("self-check FAILED")


def test_what_is_not_measured_follows_the_files(tmp_path):
    gaps = {g["measurement"]: g for g in app.evaluation_gaps()}
    assert {g["status"] for g in gaps.values()} == {app.NOT_MEASURED}
    baseline = next(g for k, g in gaps.items()
                    if k.startswith("Fixed pipeline"))
    assert "absent" in baseline["why"]
    (tmp_path / "final.json").write_text("{}", encoding="utf-8")
    (tmp_path / "rel.json").write_text("{}", encoding="utf-8")
    after = {g["measurement"]: g["status"] for g in app.evaluation_gaps()}
    assert after["Confidence calibration / reliability"] == "present"
    assert after["Final evaluation"] == "present"
    assert after["Answer accuracy"] == app.NOT_MEASURED   # nothing changes it


def test_result_files_are_read_with_clear_problems(tmp_path):
    (tmp_path / "a.json").write_text('{"x": 1}', encoding="utf-8")
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    (tmp_path / "t.md").write_text("# hi", encoding="utf-8")
    assert app.read_result_file(tmp_path / "a.json") == ({"x": 1}, None)
    assert app.read_result_file(tmp_path / "t.md") == ("# hi", None)
    assert "does not exist" in app.read_result_file(tmp_path / "no")[1]
    assert "could not be read" in app.read_result_file(tmp_path / "bad.json")[1]


def test_configuration_report_reads_config_and_exposes_no_secret(
        monkeypatch):
    sections = app.configuration_report(False, False)
    flat = {s: v for rows in sections.values() for s, v, _ in rows}
    profile = config.PROFILES[config.DEFAULT_PROFILE]
    assert flat["max_calls"] == profile["max_calls"]
    assert flat["MAX_EXECUTION_STEPS"] == config.MAX_EXECUTION_STEPS
    assert flat["Live calls switch"] == "off"
    assert flat["Evidence check"] == "OFF"
    assert flat["Billing"] == "never enabled"
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSECRETVALUE")
    text = json.dumps(app.configuration_report(True, True), default=str)
    assert "AIzaSECRETVALUE" not in text and "GEMINI_API_KEY" not in text
    assert "API_KEY" not in (ROOT / "app.py").read_text(encoding="utf-8") \
        .split("def page_configuration")[1].split("# ----")[0]


def test_budget_use_is_a_share_of_each_limit_and_never_a_made_up_zero():
    trace = run(TWO)
    rows = {r["limit"]: r for r in app.budget_use(trace)}
    graph = trace.graph
    assert rows["Model calls"]["allowed"] == graph.max_calls
    assert rows["Escalations"]["used"] == 1
    assert rows["Recorded steps"]["allowed"] == config.MAX_EXECUTION_STEPS
    assert all(0 <= r["share"] <= 1 for r in rows.values())
    trace.totals.pop("ms")
    trace.totals.pop("model_calls")
    rows = {r["limit"]: r for r in app.budget_use(trace)}
    assert rows["Time (seconds)"]["share"] is None
    assert rows["Model calls"]["share"] is None


def test_run_sources_say_what_really_did_the_work():
    sources = dict(app.run_sources(run(THREE), live=False))
    assert sources["Search handbook"].startswith("real")
    assert sources["Small model"] == "scripted reply"
    assert dict(app.run_sources(run(THREE), live=True))["Small model"] == \
        "live Gemini reply"
    tool = dict(app.run_sources(run(ONE, "What is 2 + 2?"), live=False))
    assert tool["Calculator tool"] == "real: calculator, no model"
    assert "Small model" not in tool
    four = run(FOUR)
    verify = [r for r in four.node_runs if r.kind == "verify"]
    named = dict(app.run_sources(four, live=False))
    if verify and verify[-1].status in ("succeeded", "failed"):
        assert named["Verifier"] == "mock verifier"
    else:                       # a verifier that did not run is not credited
        assert "Verifier" not in named
    assert dict(app.run_sources(run(THREE), live=False))["Evidence check"] \
        == "not connected"


# =================================================================
# Each page under Streamlit's test harness
# =================================================================
PAGE_FUNCTIONS = [p[0] for p in app.PAGES if p[0] != "playground"]


@pytest.mark.parametrize("function", PAGE_FUNCTIONS)
def test_every_page_renders_with_nothing_recorded(function, this_computer_only):
    at = page(function).run()
    assert not at.exception
    assert len(at.title) == 1


@pytest.mark.parametrize("function", ["page_overview", "page_traces"])
def test_empty_pages_say_what_to_do(function, this_computer_only):
    at = page(function).run()
    assert "Run a request in **Playground** first" in text_of(at)


def test_the_explorer_opens_on_the_catalogue_when_nothing_has_run(
        this_computer_only, diagrams):
    at = page("page_graph_explorer").run()
    assert not at.exception
    assert "Nothing has run" in text_of(at)
    assert diagrams and ":::planned" in diagrams[-1][0]
    at.session_state["gx_view"] = "A request"
    at.run()
    assert "No request with a graph is available." in text_of(at)


@pytest.mark.parametrize("function", PAGE_FUNCTIONS)
def test_every_page_renders_with_every_scenario_recorded(
        function, this_computer_only, diagrams):
    history = [record(run(n), label=n) for n in NAMES]
    at = page(function, history=history).run()
    assert not at.exception


def test_overview_reports_only_what_was_measured(this_computer_only):
    history = [record(run(n), label=n) for n in NAMES]
    at = page("page_overview", history=history).run()
    assert not at.exception
    labels = {m.label: m.value for m in at.metric}
    assert labels["This session"] == "4"
    assert labels["Escalated"] == "1" and labels["Accepted"] == "0"
    assert labels["Sent to a person"] == "1"
    frames = [df.value for df in at.dataframe]
    flat = json.dumps([f.to_dict() if hasattr(f, "to_dict") else str(f)
                       for f in frames], default=str)
    assert app.NOT_MEASURED in flat


def test_overview_empty_state_has_no_invented_numbers(this_computer_only):
    at = page("page_overview").run()
    labels = {m.label: m.value for m in at.metric}
    assert labels["This session"] == "0"
    assert "Escalated" not in labels
    assert "No request has run" in text_of(at)


def test_overview_counts_stored_traces_separately(tmp_path,
                                                  this_computer_only):
    stored_db(config.CALLS_DB_PATH, [run(ONE), run(THREE)])
    at = page("page_overview").run()
    labels = {m.label: m.value for m in at.metric}
    assert labels["Stored in the trace database"] == "2"
    assert labels["This session"] == "0"


def test_explorer_draws_the_recorded_graph_and_table(this_computer_only,
                                                     diagrams):
    trace = run(FOUR)
    at = page("page_graph_explorer", history=[record(trace)]).run()
    assert not at.exception
    body, kw = diagrams[-1]
    nodes = app.merged_nodes(app.composition_out(trace))
    assert body == app.graph_diagram(nodes, app.node_states(trace.node_runs))
    assert kw["alt"].startswith("Graph composed for this request")
    table = at.dataframe[0].value
    assert list(table["kind"]) == list(trace.graph.steps)
    assert {m.label: m.value for m in at.metric}["Selected graph"] == \
        config.display_name("safe")


def test_explorer_graph_equals_the_api_composition(this_computer_only,
                                                   diagrams):
    """The page and the API describe the same graph for the same trace."""
    for name in NAMES:
        trace = run(name)
        diagrams.clear()
        page("page_graph_explorer", history=[record(trace)]).run()
        body = diagrams[-1][0]
        comp = app.build_response(trace, [], live=False).composition
        for node in comp.final_nodes:
            assert config.node_label(node.kind) in body
        assert body.count('["') == len(app.merged_nodes(comp))
        assert [n.kind for n in comp.nodes] == list(trace.graph.steps)


def test_explorer_catalogue_matches_the_backend_node_catalogue(
        this_computer_only, diagrams):
    at = page("page_graph_explorer", history=[]).run()
    assert not at.exception
    assert [o for o in at.selectbox[0].options] == [
        f"{g.name} ({g.id})" for g in app.node_catalogue().graphs]
    assert len(at.selectbox[0].options) == 6          # five presets + tool
    for index, graph in enumerate(app.node_catalogue().graphs):
        diagrams.clear()
        at.selectbox[0].select_index(index).run()
        nodes = [{"id": n.id, "kind": n.kind, "label": n.label,
                  "needs": list(n.needs), "planned": True}
                 for n in graph.nodes]
        assert diagrams[-1][0] == app.graph_diagram(nodes)
        assert [n["kind"] for n in nodes] == graph.order


def test_catalogue_graphs_equal_the_api_endpoint(this_computer_only):
    api = TestClient(app.create_api(), base_url=BASE)
    served = api.get("/api/graphs/nodes").json()["graphs"]
    local = app.node_catalogue().graphs
    assert [g["id"] for g in served] == [g.id for g in local]
    assert [g["order"] for g in served] == [g.order for g in local]


def test_explorer_shows_an_old_trace_as_a_plan_only(this_computer_only,
                                                    diagrams):
    trace = run(THREE)
    trace.node_runs = []
    trace.graph.nodes = []
    at = page("page_graph_explorer", history=[record(trace)]).run()
    assert not at.exception
    assert "no per-node records" in text_of(at)
    assert ":::planned" in diagrams[-1][0]
    assert ":::succeeded" not in diagrams[-1][0]


def test_explorer_warns_about_an_unknown_node_kind(this_computer_only,
                                                   diagrams):
    trace = run(ONE)
    trace.node_runs.append(config.NodeRun(
        node="future_node", kind="future_node", status="succeeded",
        attempt=1, ms=1.0, needs=["llm_small"]))
    at = page("page_graph_explorer", history=[record(trace)]).run()
    assert not at.exception
    assert "future_node" in " ".join(w.value for w in at.warning)
    assert "future_node" in diagrams[-1][0]
    at.selectbox[1].select("future_node").run()          # inspect it
    assert not at.exception


def test_explorer_inspects_a_node(this_computer_only, diagrams):
    trace = run(TWO)
    at = page("page_graph_explorer", history=[record(trace)]).run()
    at.selectbox[1].select("calc_check").run()
    assert not at.exception
    runs = at.dataframe[-1].value
    assert list(runs["status"]) == ["Failed", "Succeeded"]
    assert list(runs["attempt"]) == [1, 2]


def test_traces_page_shows_timeline_records_budget_and_export(
        this_computer_only):
    trace = run(TWO)
    at = page("page_traces", history=[record(trace)]).run()
    assert not at.exception
    assert len(at.get("download_button")) == 1
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Escalations"] == "1"
    assert metrics["Node records"] == str(len(trace.node_runs))
    assert "Termination reason" in text_of(at)
    assert len(at.progress) == 4                     # four budget limits
    table = at.dataframe[0].value
    assert len(table) == len(trace.node_runs)


def test_traces_page_reads_stored_new_and_old_traces(this_computer_only):
    new, old = run(THREE), run(THREE)
    old.node_runs, old.graph.nodes = [], []
    stored_db(config.CALLS_DB_PATH, [old, new])
    at = page("page_traces").run()
    assert not at.exception
    options = at.selectbox[0].options
    assert len(options) == 2
    at.selectbox[0].select_index(1).run()             # the old one
    assert not at.exception
    assert "stored before per-node records existed" in text_of(at)
    assert at.dataframe                               # recorded steps shown
    at.selectbox[0].select_index(0).run()
    assert "Node records" in text_of(at)


def test_traces_page_shows_how_a_request_ended_early(this_computer_only,
                                                     configure):
    configure(MAX_EXECUTION_STEPS=3)
    trace = run(FOUR)
    at = page("page_traces", history=[record(trace)]).run()
    assert not at.exception
    assert "budget_steps" in text_of(at)
    assert "Not reached" in json.dumps(
        [str(df.value.to_dict()) for df in at.dataframe])


def test_traces_page_can_clear_the_session_history(this_computer_only):
    at = page("page_traces", history=[record(run(ONE))]).run()
    at.button[0].click().run()
    assert at.session_state[app.HISTORY_KEY] == []
    assert not at.exception
    assert "Run a request in **Playground**" in text_of(at)


def test_components_page_checks_search_only_on_request(this_computer_only):
    at = page("page_components").run()
    assert not at.exception
    assert app.RETRIEVER_KEY not in at.session_state      # nothing loaded
    assert "not loaded in this session" in json.dumps(
        [str(df.value.to_dict()) for df in at.dataframe])
    at.button[0].click().run()
    assert not at.exception
    assert at.session_state[app.RETRIEVER_KEY][0] == "loaded"


def test_components_page_reports_a_failed_search_check(
        this_computer_only, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "KB_DIR", tmp_path / "none")
    at = page("page_components").run()
    at.button[0].click().run()
    assert at.session_state[app.RETRIEVER_KEY][0] == "unavailable"
    assert "FAILED" in json.dumps(
        [str(df.value.to_dict()) for df in at.dataframe])


def test_evaluation_page_marks_gaps_and_survives_missing_results(
        this_computer_only):
    at = page("page_evaluation").run()
    assert not at.exception
    assert "does not exist" in " ".join(w.value for w in at.warning)
    flat = json.dumps([str(df.value.to_dict()) for df in at.dataframe])
    assert app.NOT_MEASURED in flat
    assert "improvement" in text_of(at)


def test_evaluation_page_shows_only_figures_that_are_in_the_files(
        this_computer_only, tmp_path):
    metrics = {"label": "DEV ONLY", "caveats": ["small"],
               "risk_gate": {"n": 45, "fn": 15, "fp": 2,
                             "recall": {"value": 0.5, "k": 15, "n": 30,
                                        "wilson_95": [0.33, 0.67]},
                             "precision": {"value": 0.88, "k": 15, "n": 17,
                                           "wilson_95": [0.66, 0.97]},
                             "confusion_matrix": {"actual_high": {
                                 "predicted_high": 15, "predicted_low": 15}}},
               "run": {"similarity_risk_layer": "off"}}
    (tmp_path / "dev.json").write_text(json.dumps(metrics), encoding="utf-8")
    at = page("page_evaluation").run()
    assert not at.exception
    values = {m.label: m.value for m in at.metric}
    assert values["Recall (high-risk caught)"] == "50%"
    assert values["Missed (false negatives)"] == "15"
    assert "DEV ONLY" in " ".join(w.value for w in at.warning)


def test_evaluation_page_reads_the_real_result_files(this_computer_only,
                                                     monkeypatch):
    for name, original in (("DEV_METRICS", config.RESULTS_DIR / "dev" /
                            "metrics.json"),
                           ("NLI_DIAGNOSTIC", config.RESULTS_DIR /
                            "diagnostics" / "nli_30_pair_evaluation.json"),
                           ("RISK_DIAGNOSTIC", config.RESULTS_DIR /
                            "diagnostics" /
                            "risk_gate_fn_investigation.md")):
        monkeypatch.setattr(app, name, original)
    expected = json.loads(app.DEV_METRICS.read_text(encoding="utf-8"))
    at = page("page_evaluation").run()
    assert not at.exception
    values = {m.label: m.value for m in at.metric}
    recall = expected["risk_gate"]["recall"]["value"]
    assert values["Recall (high-risk caught)"] == f"{recall:.0%}"
    assert values["Items"] == str(expected["risk_gate"]["n"])
    nli = json.loads(app.NLI_DIAGNOSTIC.read_text(encoding="utf-8"))
    assert values["Agrees with the expected label"] == (
        f"{nli['agreement']['agree']} of {nli['agreement']['of']}")


def test_configuration_page_is_read_only(this_computer_only):
    at = page("page_configuration").run()
    assert not at.exception
    assert "Nothing can be changed" in " ".join(i.value for i in at.info)
    for kind in ("button", "checkbox", "toggle", "slider", "text_input",
                 "number_input", "selectbox", "radio", "multiselect",
                 "text_area"):
        assert not at.get(kind), kind


def test_configuration_page_shows_the_latest_requests_budget(
        this_computer_only):
    at = page("page_configuration", history=[record(run(TWO))]).run()
    assert not at.exception
    assert len(at.progress) == 4
    assert "Budget used by the latest request" in text_of(at)


def test_configuration_page_reflects_live_mode(this_computer_only,
                                               monkeypatch):
    monkeypatch.setattr(app.sys, "argv", ["app.py", "--live"])
    at = page("page_configuration").run()
    flat = json.dumps([str(df.value.to_dict()) for df in at.dataframe])
    assert "live" in flat and "ON for this server" in text_of(at)


# =================================================================
# The Playground and the whole app
# =================================================================
def test_running_a_request_records_it_for_the_other_pages(
        this_computer_only, diagrams):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(app.__file__, default_timeout=60).run()
    at.selectbox[0].select_index(1).run()
    at.button[0].click().run()
    assert not at.exception
    history = at.session_state[app.HISTORY_KEY]
    assert len(history) == 1 and history[0]["label"] == TWO
    trace = history[0]["trace"]
    assert trace.graph.name == "reason" and trace.escalations
    assert "Node-level execution" in [s.value for s in at.subheader]
    nodes = [d for d, _ in diagrams if d.startswith("flowchart")]
    assert nodes == [app.graph_diagram(
        app.merged_nodes(app.composition_out(trace)),
        app.node_states(trace.node_runs))]
    assert at.session_state["nr_last_result"]["trace"] is trace


def test_the_playground_keeps_the_last_result_when_you_come_back(
        this_computer_only):
    trace = run(ONE)
    last = {"trace": trace, "passages": [], "live": False, "problem": None,
            "label": ONE}
    at = page("playground", nr_last_result=last).run()
    assert not at.exception
    assert any("Showing your last request" in c.value for c in at.caption)
    assert [s.value for s in at.subheader][0] == "Result: " + trace.status


def test_the_playground_still_refuses_an_empty_question(this_computer_only):
    at = page("playground").run()
    at.selectbox[0].select_index(len(NAMES)).run()        # own question
    at.button[0].click().run()
    assert "Type a question first." in [e.value for e in at.error]
    assert not app.HISTORY_KEY in at.session_state


def test_a_high_risk_request_is_never_accepted_through_the_page(
        this_computer_only):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(app.__file__, default_timeout=60).run()
    at.selectbox[0].select_index(3).run()
    at.button[0].click().run()
    trace = at.session_state[app.HISTORY_KEY][0]["trace"]
    assert trace.status == "HUMAN_REVIEW" and trace.status != "ACCEPTED"
    assert "Result: HUMAN_REVIEW" in [s.value for s in at.subheader]


def test_the_shell_opens_on_the_playground_with_a_dark_offline_sidebar(
        this_computer_only):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(app.__file__, default_timeout=60).run()
    assert not at.exception
    assert [t.value for t in at.title] == ["Playground"]
    side = " ".join(m.value for m in at.sidebar.markdown)
    assert "Offline demo" in side and "NeuroRoute" in side
    assert "Billing: none" in " ".join(c.value for c in at.sidebar.caption)


def test_the_sidebar_says_when_a_server_is_live(this_computer_only):
    """Only the status block is run: main() would call enable_live(),
    which reads the key file, and a test must never do that."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_string(
        "import streamlit as st\nimport app\n"
        "app._sidebar_status(st, True, True)", default_timeout=60).run()
    side = " ".join(m.value for m in at.sidebar.markdown)
    assert "LIVE" in side and "sends data to Gemini" in side
    assert "Evidence check on" in side
    assert config.spending_switches()["live_calls"] is False
