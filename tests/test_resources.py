"""Phase 4D: resource and latency estimation.

TEST DOUBLES ONLY: the fake model backend, fake retriever and scorer, the
scripted offline demo and synthetic node records. They show that timings
are labelled by what produced them, that only REAL timings can make an
estimate, that estimates and measurements stay apart, and that an
estimate never changes routing. They say nothing about real latency."""
from __future__ import annotations

import dataclasses
import json
import sys
import types

import pytest

import app
import config
import executor
import llm_client
import router
from test_dashboard import (diagrams, isolated_files,  # noqa: F401
                            never_read_the_key_file, page, record, run)
from test_app import fake_index, fake_search, this_computer_only  # noqa: F401
from test_executor import (GROUNDED, PLAIN, Retriever, nli,  # noqa: F401
                           setup, verdict)
from test_executor_run import FAST_Q, GROUNDED_Q, RISK_Q, go  # noqa: F401

OK = config.NODE_OK
NAMES = list(app.SCENARIOS)
ONE, TWO, THREE, FOUR = NAMES


def node(kind, ms, source, status=OK, attempt=1, **output):
    return config.NodeRun(node=kind, kind=kind, status=status,
                          attempt=attempt, ms=ms, source=source,
                          output=output)


# =================================================================
# What produced a timing
# =================================================================
def test_a_component_can_declare_its_timing_source():
    class Thing:
        timing_source = "real"

    assert executor.timing_source(Thing()) == "real"


def test_a_wrapper_is_judged_by_what_it_wraps():
    class Inner:
        timing_source = "scripted"

    class Wrapper:
        inner = Inner()

    assert executor.timing_source(Wrapper()) == "scripted"


@pytest.mark.parametrize("name,expected", [
    ("ScriptedModel", "scripted"), ("simulated-large", "scripted"),
    ("fake-retriever", "fake"), ("FakeVerifier", "fake"),
    ("a-mock-thing", "fake"), ("HandbookRetriever", "unknown"),
    ("", "unknown")])
def test_the_provenance_name_is_the_fallback(name, expected):
    class Thing:
        provenance = {"name": name}

    assert executor.timing_source(Thing()) == expected


def test_a_component_that_does_not_say_is_unknown_never_real():
    assert executor.timing_source(object()) == "unknown"
    assert executor.timing_source(None) == "unknown"
    assert executor.timing_source(lambda q, k: []) == "unknown"


def test_a_bad_declared_value_is_not_trusted():
    class Thing:
        timing_source = "definitely real"      # not one of the four

    assert executor.timing_source(Thing()) == "unknown"


def test_the_local_evidence_model_is_real_only_with_the_real_loader():
    assert executor.LocalNLI().timing_source == "real"
    assert executor.LocalNLI(loader=lambda folder: None).timing_source == \
        "fake"


def test_the_real_language_client_needs_the_real_backend(setup):
    client = setup(PLAIN).llm
    assert client.timing_source == "fake"       # wired to the fake backend
    assert executor.timing_source(client) == "fake"
    client._backend = llm_client.GeminiBackend.__new__(
        llm_client.GeminiBackend)
    assert client.timing_source == "real"
    client._backend = object()
    assert client.timing_source == "unknown"


def test_the_live_wrapper_reports_the_client_it_wraps(setup):
    live = executor.LiveLLM(setup(PLAIN).llm)
    assert executor.timing_source(live) == "fake"


def test_the_demo_model_and_verifier_are_labelled():
    assert app.ScriptedModel(None).timing_source == "scripted"
    assert executor.FakeVerifier().timing_source == "fake"


# =================================================================
# Node records carry the source
# =================================================================
def sources(trace):
    return {r.kind: r.source for r in trace.node_runs if r.attempt > 0}


def test_node_records_with_fake_components_are_labelled_fake(setup):
    trace = go(setup(GROUNDED, verdict()), RISK_Q)
    found = sources(trace)
    assert found["llm_large"] == "fake"          # the fake model backend
    assert found["retrieve"] == "fake"           # provenance "fake-retriever"
    assert found["nli_check"] == "fake"          # provenance "fake-nli"
    assert found["verify"] == "fake"             # a model does the review
    assert found["format_check"] == "real"       # local deterministic code
    assert found["calc_check"] == "real"


def test_the_calculator_tool_is_real_local_code(setup):
    trace = go(setup(), "What is 2 + 2?")
    assert sources(trace) == {"calc_tool": "real", "format_check": "real"}


def test_the_offline_demo_is_scripted_not_real(this_computer_only):
    trace = run(TWO)
    found = sources(trace)
    assert found["llm_large"] == "scripted"
    assert "real" not in {found["llm_large"]}
    assert trace.node_runs and all(
        r.source in config.TIMING_SOURCES for r in trace.node_runs)


def test_a_simulated_verifier_is_labelled_fake(setup):
    c = setup(GROUNDED, verifier=executor.FakeVerifier(verdict()))
    trace = go(c, RISK_Q)
    verify = [r for r in trace.node_runs if r.kind == "verify"
              and r.attempt > 0][0]
    assert verify.source == "fake"


def test_an_unlabelled_retriever_is_unknown(setup):
    class Plain:
        def __call__(self, text, k):
            return [executor.Passage("hb-1", "Visitors wear a badge.", 0.9)]

    trace = go(setup(GROUNDED, retriever=Plain()), config.Query(
        "q", "What does the handbook say about visitors?").text)
    assert sources(trace)["retrieve"] == "unknown"


def test_not_reached_records_still_have_a_source(setup):
    trace = go(setup(GROUNDED, retriever=None), GROUNDED_Q)
    assert all(r.source in config.TIMING_SOURCES for r in trace.node_runs)


def test_an_old_record_without_a_source_is_unknown():
    old = app._try_build(config.NodeRun, {
        "node": "llm_small", "kind": "llm_small", "status": "succeeded"})
    assert old.source == "unknown"
    trace = app.trace_from_dict(json.loads(json.dumps(
        dataclasses.asdict(run(ONE)), default=str)))
    again = json.loads(json.dumps(dataclasses.asdict(run(ONE)),
                                  default=str))
    for r in again["node_runs"]:
        r.pop("source")
    assert {r.source for r in app.trace_from_dict(again).node_runs} == {
        "unknown"}
    assert trace.node_runs


def test_the_api_record_and_the_export_show_the_source(this_computer_only):
    trace = run(TWO)
    comp = app.build_response(trace, [], live=False).composition
    assert {r.source for r in comp.runs} <= set(config.TIMING_SOURCES)
    assert any(r.source == "scripted" for r in comp.runs)
    text = app.trace_export(record(trace))
    assert '"source": "scripted"' in text
    for secret in (trace.query.text, trace.answer or "\0"):
        assert len(secret) < 8 or secret not in text   # '31' is a number


# =================================================================
# The timing table and the estimate: real timings only
# =================================================================
def test_the_table_groups_by_kind_and_source_and_keeps_only_good_runs():
    runs = [
        node("retrieve", 10, "real"), node("retrieve", 30, "real"),
        node("retrieve", 20, "real"), node("retrieve", 1, "scripted"),
        node("retrieve", 999, "real", status="failed"),
        node("retrieve", 999, "real", status="skipped"),
        node("retrieve", 999, "real", status="not_reached", attempt=0),
        node("llm_small", 5, "real", cached=True),        # a replay
        node("llm_small", 7, "real", cached=False),
        node("llm_small", 3, "bogus"),                    # not a source
    ]
    table = executor.timing_table(runs)
    assert table["retrieve"]["real"] == {
        "n": 3, "median_ms": 20, "min_ms": 10, "max_ms": 30}
    assert table["retrieve"]["scripted"]["n"] == 1
    assert table["llm_small"]["real"]["n"] == 1           # the replay is out
    assert table["llm_small"]["unknown"]["n"] == 1        # bogus -> unknown


def test_an_estimate_uses_real_timings_only():
    table = executor.timing_table(
        [node("retrieve", ms, "real") for ms in (10, 20, 30, 40, 50)]
        + [node("format_check", ms, "real") for ms in (1, 1, 1, 1, 1)]
        + [node("retrieve", 9999, "scripted") for _ in range(50)])
    estimate = executor.estimate_latency(["retrieve", "format_check"], table)
    assert estimate["complete"] and estimate["missing"] == []
    assert estimate["total_ms"] == 30 + 1
    first = estimate["per_node"][0]
    assert first["ms"] == 30 and first["real_samples"] == 5
    assert first["ignored_not_real"] == 50           # counted, never used


def test_scripted_or_fake_timings_never_make_an_estimate():
    for source in ("scripted", "fake", "unknown"):
        table = executor.timing_table(
            [node("llm_small", 5, source) for _ in range(100)])
        estimate = executor.estimate_latency(["llm_small"], table)
        assert estimate["total_ms"] is None and not estimate["complete"]
        assert estimate["missing"] == ["llm_small"]
        assert estimate["per_node"][0]["ms"] is None
        assert estimate["per_node"][0]["ignored_not_real"] == 100


def test_too_few_real_samples_is_not_measured_not_zero():
    table = executor.timing_table(
        [node("retrieve", 10, "real") for _ in range(4)])
    estimate = executor.estimate_latency(["retrieve"], table)
    assert estimate["total_ms"] is None
    assert estimate["per_node"][0]["real_samples"] == 4
    assert executor.estimate_latency(
        ["retrieve"], table, min_samples=4)["total_ms"] == 10


def test_one_missing_node_means_no_total():
    table = executor.timing_table(
        [node("retrieve", 10, "real") for _ in range(5)])
    estimate = executor.estimate_latency(["retrieve", "llm_small"], table)
    assert estimate["total_ms"] is None
    assert estimate["missing"] == ["llm_small"]
    assert estimate["per_node"][0]["ms"] == 10      # the known part stays


def test_no_nodes_and_no_data_give_no_total():
    assert executor.estimate_latency([], {})["total_ms"] is None
    assert executor.estimate_latency(["retrieve"], {})["total_ms"] is None


# =================================================================
# Planned counts: an estimate, stored apart from the measurements
# =================================================================
@pytest.mark.parametrize("name,models,searches,tools,verifier", [
    ("fast", 1, 0, 0, False), ("reason", 1, 0, 0, False),
    ("grounded", 1, 1, 0, False), ("grounded_reason", 1, 1, 0, False),
    ("safe", 1, 1, 0, True)])
def test_planned_counts_for_each_preset(name, models, searches, tools,
                                        verifier):
    graph = router.compose(config.RouterDecision(
        modality="text", reasoning="simple", reasoning_p=None,
        retrieval="no", retrieval_p=None,
        risk="high" if name == "safe" else "low", risk_category=None,
        risk_layer=None, s_pos=0.0, s_neg=0.0, numeric_cue=False)) \
        if name == "safe" else config.Graph(
            name, list(config.GRAPH_STEPS[name]), 3, 2, 5, 20,
            nodes=router.build_nodes(config.GRAPH_STEPS[name]))
    plan = executor.plan_counts(graph)
    assert plan["model_calls_planned"] == models
    assert plan["retrievals_planned"] == searches
    assert plan["tool_calls_planned"] == tools
    assert plan["verifier_planned"] is verifier
    assert plan["verifier_reviews_at_most"] == (
        config.MAX_VERIFIER_CALLS if verifier else 0)
    assert "estimate" in plan["basis"]
    assert plan["step_limit"] == config.MAX_EXECUTION_STEPS


def test_the_tool_graph_plans_no_model_call(setup):
    trace = go(setup(), "What is 2 + 2?")
    plan = trace.totals["estimate"]
    assert plan["model_calls_planned"] == 0 and plan["tool_calls_planned"] == 1
    assert trace.totals["model_calls"] == 0          # measured, separate


def test_the_estimate_is_stored_apart_from_the_measured_totals(setup):
    trace = go(setup(PLAIN), FAST_Q)
    assert set(trace.totals["estimate"]) >= {
        "model_calls_planned", "retrievals_planned", "nodes_planned"}
    assert "model_calls" in trace.totals                # measured
    assert "model_calls" not in trace.totals["estimate"]
    assert trace.totals["model_calls"] == 1 or trace.totals["model_calls"] >= 1


def test_a_graph_with_no_nodes_still_gets_a_plan():
    graph = config.Graph("fast", list(config.GRAPH_STEPS["fast"]),
                         3, 2, 5, 20)
    assert executor.plan_counts(graph)["model_calls_planned"] == 1
    odd = config.Graph("odd", ["mystery"], 3, 2, 5, 20)
    assert executor.plan_counts(odd)["nodes_planned"] == 0


def run_signature(trace):
    return (trace.graph.name, trace.status, trace.totals["reason"],
            [(r.attempt, r.kind, r.status) for r in trace.node_runs])


@pytest.mark.parametrize("text,script", [
    (FAST_Q, [PLAIN]), (GROUNDED_Q, [GROUNDED]),
    (RISK_Q, [GROUNDED, verdict()]), ("What is 2 + 2?", [])])
def test_an_estimate_never_changes_routing(setup, monkeypatch, text, script):
    baseline = run_signature(go(setup(*script), text))
    monkeypatch.setattr(executor, "plan_counts", lambda graph: {
        "model_calls_planned": 10 ** 9, "retrievals_planned": -1,
        "nodes_planned": 0, "call_limit": 0, "step_limit": 0})
    monkeypatch.setattr(executor, "estimate_latency",
                        lambda *a, **k: 1 / 0)       # never even called
    assert run_signature(go(setup(*script), text)) == baseline


def test_nothing_in_routing_or_execution_reads_the_estimate():
    for module in ("router.py", "executor.py"):
        source = open(module, encoding="utf-8").read()
        body = source.split("def plan_counts")[0] if module == \
            "executor.py" else source
        assert 'totals["estimate"]' not in body.replace(
            'trace.totals["estimate"] = plan_counts(graph)', "")
        assert "estimate_latency(" not in body
    execution = open("executor.py", encoding="utf-8").read()
    after = execution.split("def machine_resources")[1]
    assert 'totals["estimate"]' in after            # only the one write
    assert after.count('totals["estimate"]') == 1
    assert "estimate_latency(" not in after
    assert "timing_table(" not in after


# =================================================================
# What this computer has
# =================================================================
class Done:
    def __init__(self, returncode=0, stdout=""):
        self.returncode, self.stdout = returncode, stdout


def test_the_graphics_card_is_read_from_nvidia_smi(monkeypatch):
    monkeypatch.setattr(executor, "_ram_mb", lambda: (16000, 9000))
    seen = []

    def runner(command, **kwargs):
        seen.append((command, kwargs))
        return Done(0, "NVIDIA GeForce RTX 4060 Laptop GPU, 8188\n")

    info = executor.machine_resources(runner)
    assert info["gpus"] == [{"name": "NVIDIA GeForce RTX 4060 Laptop GPU",
                             "memory_mb": 8188}]
    assert info["ram_total_mb"] == 16000 and info["ram_available_mb"] == 9000
    assert info["cpu_threads"] >= 1 and info["gpu_note"] is None
    command, kwargs = seen[0]
    assert command[0] == "nvidia-smi" and kwargs["timeout"] == 5
    assert not kwargs.get("shell")                  # no shell, fixed command


def test_no_nvidia_smi_is_reported_not_guessed(monkeypatch):
    monkeypatch.setattr(executor, "_ram_mb", lambda: (None, None))

    def runner(*a, **k):
        raise FileNotFoundError

    info = executor.machine_resources(runner)
    assert info["gpus"] is None and info["gpu_note"] == "nvidia-smi not found"
    assert info["ram_total_mb"] is None


@pytest.mark.parametrize("result,note", [
    (Done(1, ""), "nvidia-smi failed"),
    (Done(0, ""), "nvidia-smi listed no GPU")])
def test_a_failed_gpu_read_is_explained(monkeypatch, result, note):
    monkeypatch.setattr(executor, "_ram_mb", lambda: (1, 1))
    info = executor.machine_resources(lambda *a, **k: result)
    assert info["gpu_note"] == note and not info["gpus"]


def test_an_odd_gpu_reply_does_not_crash(monkeypatch):
    monkeypatch.setattr(executor, "_ram_mb", lambda: (1, 1))
    info = executor.machine_resources(lambda *a, **k: Done(0, "garbage"))
    assert info["gpus"] is None and "ValueError" in info["gpu_note"]


def test_torch_is_never_imported_just_to_look(monkeypatch):
    monkeypatch.setattr(executor, "_ram_mb", lambda: (1, 1))
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    info = executor.machine_resources(lambda *a, **k: Done(1))
    assert info["torch_cuda_usable"] is None
    assert "not checked" in info["torch_cuda_note"]
    assert "torch" not in sys.modules
    fake = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake)
    assert executor.machine_resources(
        lambda *a, **k: Done(1))["torch_cuda_usable"] is False


def test_memory_is_numbers_or_unknown():
    total, free = executor._ram_mb()
    assert (total is None and free is None) or (
        isinstance(total, int) and isinstance(free, int)
        and 0 < free <= total)


# =================================================================
# The pages
# =================================================================
def history_with_real_timings(count=6):
    """Other requests whose nodes have real timings (synthetic)."""
    out = []
    for i in range(count):
        trace = run(ONE)
        for r in trace.node_runs:
            r.source, r.ms, r.status = "real", 10.0 + i, OK
        out.append(record(trace, label=f"real-{i}"))
    return out


def test_timing_rows_say_what_counts(this_computer_only):
    scripted = [record(run(TWO)), record(run(ONE))]
    rows = app.node_timing_rows(scripted)
    assert rows and all(r["component"] in app.SOURCE_LABEL.values()
                        for r in rows)
    model = [r for r in rows if r["kind"].startswith("llm_")]
    assert model and all(r["used for estimates"] ==
                         "no: not a real component" for r in model)
    few = [r for r in rows if r["component"] == "real component"]
    assert few and all("needs" in r["used for estimates"] for r in few)
    many = app.node_timing_rows(history_with_real_timings())
    assert {r["used for estimates"] for r in many
            if r["component"] == "real component"} == {"yes"}


def test_the_resource_view_keeps_estimate_and_measurement_apart(
        this_computer_only):
    trace = run(TWO)
    view = app.resource_view(trace, [record(trace)])
    assert view["has_plan"]
    by = {row["item"]: row for row in view["counts"]}
    assert by["model calls"]["estimate (planned)"] == "1"
    assert by["model calls"]["measured (this request)"] == str(
        trace.totals["model_calls"])
    assert by["recorded steps"]["estimate (planned)"].startswith("at most")
    assert not view["latency"]["complete"]           # nothing real recorded
    assert {r["estimate (real timings)"] for r in view["latency_rows"]} <= {
        app.NOT_MEASURED, f"{view['latency_rows'][0]['estimate (real timings)']}"}


def test_the_current_request_is_not_part_of_its_own_estimate(
        this_computer_only):
    trace = run(ONE)
    for r in trace.node_runs:
        r.source, r.ms, r.status = "real", 1000.0, OK
    alone = app.resource_view(trace, [record(trace)])
    assert not alone["latency"]["complete"]
    others = history_with_real_timings()
    both = app.resource_view(trace, others + [record(trace)])
    assert both["latency"]["complete"]
    assert all(row["estimate (real timings)"] != "1,000.0 ms"
               for row in both["latency_rows"])
    assert both["latency"]["total_ms"] == pytest.approx(
        sum(n["ms"] for n in both["latency"]["per_node"]))


def test_an_old_trace_has_no_plan_and_says_so(this_computer_only):
    trace = run(ONE)
    trace.totals.pop("estimate")
    view = app.resource_view(trace, [record(trace)])
    assert not view["has_plan"] and view["counts"] == []


def test_machine_rows_mark_the_unmeasured():
    rows = app.machine_rows({"cpu_threads": 8, "ram_total_mb": None,
                             "ram_available_mb": 4096, "gpus": None,
                             "gpu_note": "nvidia-smi not found",
                             "torch_cuda_usable": None,
                             "torch_cuda_note": "not checked"})
    value = {r["resource"]: r["value"] for r in rows}
    assert value["Memory, total"] == app.NOT_MEASURED
    assert value["Memory, available now"] == "4,096 MB"
    assert "none found" in value["Graphics card"]
    assert value["Can torch use it?"] == "not checked"
    gpu = app.machine_rows({"cpu_threads": 1, "ram_total_mb": 1,
                            "ram_available_mb": 1, "torch_cuda_usable": False,
                            "gpus": [{"name": "GPU", "memory_mb": 8188}]})
    assert {r["resource"]: r["value"] for r in gpu}[
        "Graphics card"] == "GPU (8,188 MB)"


def test_the_traces_page_shows_estimate_and_measurement(this_computer_only):
    trace = run(TWO)
    at = page("page_traces", history=[record(trace)]).run()
    assert not at.exception
    assert "Resources: estimate and measurement" in [
        s.value for s in at.subheader]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Latency estimate, first attempt"] == app.NOT_MEASURED
    text = " ".join(c.value for c in at.caption)
    assert "Scripted, fake and unlabelled timings are never used" in text
    assert "does not change how a request is routed" in text
    frames = json.dumps([str(df.value.to_dict()) for df in at.dataframe])
    assert "estimate (planned)" in frames and "scripted" in frames


def test_the_traces_page_shows_an_estimate_when_real_timings_exist(
        this_computer_only):
    trace = run(ONE)
    for r in trace.node_runs:
        r.source, r.status = "real", OK
    history = history_with_real_timings() + [record(trace)]
    at = page("page_traces", history=history).run()
    assert not at.exception
    assert {m.label: m.value for m in at.metric}[
        "Latency estimate, first attempt"] != app.NOT_MEASURED


def test_the_traces_page_copes_with_an_old_trace(this_computer_only):
    trace = run(ONE)
    trace.totals.pop("estimate")
    trace.node_runs = []
    at = page("page_traces", history=[record(trace)]).run()
    assert not at.exception
    assert "this trace has no estimate" in " ".join(
        c.value for c in at.caption)


def test_the_overview_lists_node_timing_evidence(this_computer_only):
    history = [record(run(n), label=n) for n in NAMES]
    at = page("page_overview", history=history).run()
    assert not at.exception
    assert "Node timing evidence" in [s.value for s in at.subheader]
    frames = json.dumps([str(df.value.to_dict()) for df in at.dataframe])
    assert "scripted (not a model)" in frames
    assert "no: not a real component" in frames


def test_the_overview_says_not_measured_with_no_timed_nodes(
        this_computer_only):
    trace = run(ONE)
    trace.node_runs = []
    at = page("page_overview", history=[record(trace)]).run()
    assert not at.exception
    assert "no node record has a timing yet" in " ".join(
        c.value for c in at.caption)


def test_the_node_records_table_shows_the_timing_source(this_computer_only):
    rows = app.run_rows(run(TWO).node_runs)
    assert {r["timing source"] for r in rows} <= set(
        app.SOURCE_LABEL.values())
    assert "scripted (not a model)" in {r["timing source"] for r in rows}


def test_the_components_page_reads_the_machine_only_on_request(
        this_computer_only, monkeypatch):
    calls = []
    monkeypatch.setattr(executor, "machine_resources", lambda: (
        calls.append(1) or {"cpu_threads": 4, "ram_total_mb": 8000,
                            "ram_available_mb": 5000, "gpus": None,
                            "gpu_note": "nvidia-smi not found",
                            "torch_cuda_usable": None,
                            "torch_cuda_note": "not checked"}))
    at = page("page_components").run()
    assert not at.exception and calls == []         # nothing read yet
    assert app.MACHINE_KEY not in at.session_state
    assert "press the button" in " ".join(c.value for c in at.caption)
    check = [b for b in at.button
             if "resources" in (b.label or "").lower()][0]
    check.click().run()
    assert not at.exception and calls == [1]
    assert at.session_state[app.MACHINE_KEY]["info"]["cpu_threads"] == 4
    frames = json.dumps([str(df.value.to_dict()) for df in at.dataframe])
    assert "8,000 MB" in frames and "none found" in frames
