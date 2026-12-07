"""Workstream E: the paired evaluation harness (structural).

TEST DOUBLES ONLY: the fake language backend, fake retriever and scorer,
the scripted demo and hand-built run records. They show how pairing,
accounting and labelling work. They say nothing about real latency or
answer quality, and nothing here claims an improvement."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import app
import config
import evaluate
import executor
import router
from test_app import fake_index, fake_search, this_computer_only  # noqa: F401
from test_dashboard import page
from test_executor import GROUNDED, PLAIN, setup, verdict  # noqa: F401
from test_executor_run import FAST_Q, GROUNDED_Q, RISK_Q, small_profile

ROOT = Path(__file__).resolve().parent.parent
Inp = evaluate.PairInput
ALL = evaluate.ARMS


def inputs(*pairs):
    return [Inp(i, t) for i, t in pairs]


THREE = inputs(("q1", FAST_Q), ("q2", GROUNDED_Q), ("q3", FAST_Q))


@pytest.fixture
def factory(setup):
    """Fresh fake components for every run; the script depends on the arm
    and the input, and the calls are counted."""
    calls = []

    def make(item, arm):
        calls.append((item.id, arm))
        script = {"adaptive": (PLAIN, GROUNDED, verdict()),
                  "always_small": (PLAIN,),
                  "always_large": (PLAIN,),
                  "fixed_full": (GROUNDED, verdict())}[arm]
        if item.id == "q2":
            script = (GROUNDED, GROUNDED, verdict())
        return setup(*script)

    make.calls = calls
    return make


def rec(i, arm, **kw):
    base = {"input_id": i, "group": None, "arm": arm, "position": 0,
            "run_status": "completed", "error": None, "outcome": "ok",
            "stop_reason": "r", "final_graph": "fast",
            "nodes": ["llm_small", "format_check"],
            "node_status": ["succeeded", "succeeded"],
            "node_timings": [
                {"kind": "llm_small", "status": "succeeded", "ms": 10.0,
                 "source": "real", "cached": False},
                {"kind": "format_check", "status": "succeeded", "ms": 1.0,
                 "source": "real", "cached": False}],
            "model_calls": 1, "tool_calls": 0, "escalations": 0,
            "cached_calls": 0, "budget_termination": None, "wall_ms": 11.0,
            "latency_basis": "real", "estimated_counts": {
                "model_calls_planned": 1}}
    base.update(kw)
    return base


# =================================================================
# Pairing
# =================================================================
def test_every_input_runs_in_every_arm(factory):
    report = evaluate.run_paired(THREE, factory)
    assert len(report["runs"]) == 12
    assert sorted((r["input_id"], r["arm"]) for r in report["runs"]) == \
        sorted((i, a) for i in ("q1", "q2", "q3") for a in ALL)
    assert report["pairs"] == {
        "eligible": 3, "completed": 3, "incomplete": 0,
        "incomplete_ids": [], "complete_ids": ["q1", "q2", "q3"]}


def test_the_same_id_and_text_reach_every_arm(setup):
    seen = []

    def make(item, arm):
        seen.append((item.id, item.text, arm))
        return setup(PLAIN, GROUNDED, verdict())

    evaluate.run_paired(THREE, make)
    for i, text in (("q1", FAST_Q), ("q2", GROUNDED_Q)):
        assert {a for x, t, a in seen if x == i and t == text} == set(ALL)


def test_components_are_built_fresh_for_every_run(factory):
    evaluate.run_paired(THREE, factory)
    assert len(factory.calls) == 12 and len(set(factory.calls)) == 12


@pytest.mark.parametrize("bad", [
    [Inp("a", "x"), Inp("a", "y")], [Inp("", "x")]])
def test_unstable_ids_are_refused(factory, bad):
    with pytest.raises(evaluate.EvaluationError):
        evaluate.run_paired(bad, factory)


@pytest.mark.parametrize("arms", [("adaptive", "nope"),
                                  ("adaptive", "adaptive"), ()])
def test_unknown_or_repeated_arms_are_refused(factory, arms):
    with pytest.raises(evaluate.EvaluationError):
        evaluate.run_paired(THREE, factory, arms=arms)


def test_the_order_rotates_and_is_recorded(factory):
    report = evaluate.run_paired(THREE, factory)
    first = {r["input_id"]: r["arm"] for r in report["runs"]
             if r["position"] == 0}
    assert len(set(first.values())) == 3          # not always the same arm
    assert report["order_rotated"] is True
    assert evaluate.arm_order(0, ALL, False) == ALL == \
        evaluate.arm_order(5, ALL, False)
    assert evaluate.arm_order(1, ALL, True) == ALL[1:] + ALL[:1]
    for i in range(8):
        assert sorted(evaluate.arm_order(i, ALL, True)) == sorted(ALL)
    fixed = evaluate.run_paired(THREE, factory, rotate=False)
    assert {r["position"] for r in fixed["runs"]
            if r["arm"] == "adaptive"} == {0}


# =================================================================
# Missing, failed and incomplete runs are kept
# =================================================================
def test_a_crashing_run_is_recorded_and_the_pair_stays_incomplete(
        factory):
    def make(item, arm):
        if (item.id, arm) == ("q2", "always_large"):
            raise OSError("components could not be built: secret C:/x")
        return factory(item, arm)

    report = evaluate.run_paired(THREE, make)
    (bad,) = [r for r in report["runs"] if r["run_status"] == "error"]
    assert (bad["input_id"], bad["arm"], bad["error"]) == (
        "q2", "always_large", "OSError")
    assert "secret" not in json.dumps(report)               # type only
    assert report["pairs"]["eligible"] == 3
    assert report["pairs"]["completed"] == 2
    assert report["pairs"]["incomplete_ids"] == ["q2"]
    large = report["arm_summary"]["always_large"]
    assert (large["eligible"], large["completed"], large["errors"]) == (
        3, 2, 1)
    # the adaptive arm still reports ALL three: nothing was excluded to
    # make it look better, and the excluded pair is named
    assert report["arm_summary"]["adaptive"]["completed"] == 3
    assert report["structural_difference"]["always_large"]["pairs"] == 2


def test_a_failed_baseline_does_not_remove_the_pair_from_the_count(factory):
    def make(item, arm):
        if arm != "adaptive":
            raise RuntimeError("down")
        return factory(item, arm)

    report = evaluate.run_paired(THREE, make)
    assert report["pairs"]["completed"] == 0
    assert report["pairs"]["incomplete"] == 3
    for arm in ("always_small", "always_large", "fixed_full"):
        s = report["arm_summary"][arm]
        assert (s["eligible"], s["completed"], s["errors"]) == (3, 0, 3)
        assert s["model_calls"]["mean"] is None        # None, not 0


def test_a_run_whose_outcome_is_an_error_counts_as_a_failure(setup):
    def make(item, arm):
        return setup(PLAIN)                 # no LLM switched off: fine

    # the live switch off makes every model call blocked: outcome ERROR
    report = evaluate.run_paired(
        inputs(("q1", FAST_Q)),
        lambda item, arm: executor.Components(
            llm=setup(PLAIN).llm.__class__.__new__(
                setup(PLAIN).llm.__class__)),
        arms=("always_small",))
    run = report["runs"][0]
    assert run["outcome"] == "ERROR" or run["run_status"] == "error"
    assert report["arm_summary"]["always_small"]["errors"] == 1


def test_missing_runs_are_counted_as_not_run():
    records = [rec("a", "adaptive"), rec("a", "always_small"),
               rec("b", "adaptive")]
    report = evaluate.summarise(records, ["a", "b"],
                                ("adaptive", "always_small"), None, "x")
    assert report["pairs"]["completed"] == 1
    assert report["pairs"]["incomplete_ids"] == ["b"]
    small = report["arm_summary"]["always_small"]
    assert (small["eligible"], small["attempted"], small["not_run"]) == (
        2, 1, 1)


def test_aggregation_handles_an_empty_arm():
    report = evaluate.summarise([], ["a"], ("adaptive",), None, "x")
    s = report["arm_summary"]["adaptive"]
    assert s["completed"] == 0 and s["model_calls"]["mean"] is None
    assert s["measured_latency"]["valid_samples"] == 0
    assert report["pairs"]["completed"] == 0


# =================================================================
# What the numbers are
# =================================================================
def test_fake_and_scripted_runs_give_no_latency(factory):
    report = evaluate.run_paired(THREE, factory)
    for arm, s in report["arm_summary"].items():
        lat = s["measured_latency"]
        assert lat["valid_samples"] == 0 and lat["ms"] is None
        assert lat["status"].startswith("NOT MEASURED")
        assert all(basis != "real" for basis in lat["bases"]), arm
    assert report["claims"]["improvement_over_fixed_pipeline"] == (
        "NOT ESTABLISHED")


def test_real_components_give_a_latency_and_cached_runs_do_not():
    records = [rec("a", "adaptive", wall_ms=100.0),
               rec("b", "adaptive", wall_ms=200.0),
               rec("c", "adaptive", wall_ms=900.0, cached_calls=1),
               rec("d", "adaptive", wall_ms=5.0,
                   latency_basis="mixed(real+scripted)")]
    report = evaluate.summarise(records, list("abcd"), ("adaptive",),
                                None, "x")
    lat = report["arm_summary"]["adaptive"]["measured_latency"]
    assert lat["valid_samples"] == 2 and lat["of_completed"] == 4
    assert lat["ms"]["mean"] == 150.0
    assert lat["bases"] == {"real": 3, "mixed(real+scripted)": 1}


def test_estimated_latency_is_separate_from_measured():
    records = [rec(c, "adaptive", wall_ms=500.0) for c in "abcdefg"]
    s = evaluate.summarise(records, list("abcdefg"), ("adaptive",), None,
                           "x")["arm_summary"]["adaptive"]
    assert s["measured_latency"]["ms"]["mean"] == 500.0
    assert s["estimated_latency"]["ms"]["mean"] == 11.0   # node medians
    assert s["estimated_latency"]["separate_from_measured"] is True
    assert s["estimated_latency"]["ms"] != s["measured_latency"]["ms"]


def test_a_run_is_not_part_of_its_own_estimate():
    # six runs: each has five OTHER real samples, so an estimate exists
    six = [rec(c, "adaptive") for c in "abcdef"]
    got = evaluate.summarise(six, list("abcdef"), ("adaptive",), None, "x")
    assert got["arm_summary"]["adaptive"]["estimated_latency"][
        "n_estimated"] == 6
    # five runs: only four others each, so there is no estimate
    five = [rec(c, "adaptive") for c in "abcde"]
    got = evaluate.summarise(five, list("abcde"), ("adaptive",), None, "x")
    est = got["arm_summary"]["adaptive"]["estimated_latency"]
    assert est["n_estimated"] == 0 and est["ms"] is None
    assert est["status"].startswith("NOT MEASURED")


def test_scripted_timings_never_make_an_estimate():
    scripted = [rec(c, "adaptive", node_timings=[
        {"kind": "llm_small", "status": "succeeded", "ms": 1.0,
         "source": "scripted", "cached": False}], nodes=["llm_small"],
        latency_basis="scripted") for c in "abcdefgh"]
    s = evaluate.summarise(scripted, list("abcdefgh"), ("adaptive",), None,
                           "x")["arm_summary"]["adaptive"]
    assert s["estimated_latency"]["n_estimated"] == 0
    assert s["measured_latency"]["valid_samples"] == 0


# ---------------------------------------------------- quality
def test_quality_is_not_measured_without_grades(factory):
    report = evaluate.run_paired(THREE, factory)
    assert report["quality"]["status"] == "NOT MEASURED"
    for s in report["arm_summary"].values():
        assert s["quality"]["status"] == "NOT MEASURED"
        assert "grades" in s["quality"]["why"]


def test_grades_on_fake_answers_still_give_no_quality(factory):
    grades = {(i, a): True for i in ("q1", "q2", "q3") for a in ALL}
    report = evaluate.run_paired(THREE, factory, grades=grades)
    for s in report["arm_summary"].values():
        assert s["quality"]["status"] == "NOT MEASURED"
        assert "scripted, fake or unlabelled" in s["quality"]["why"]
    assert report["quality"]["status"] == "NOT MEASURED"


def test_quality_needs_grades_and_real_components():
    records = [rec(c, "adaptive") for c in "abcd"]
    grades = {("a", "adaptive"): True, ("b", "adaptive"): True,
              ("c", "adaptive"): False, ("d", "adaptive"): True}
    s = evaluate.summarise(records, list("abcd"), ("adaptive",), grades,
                           "x")["arm_summary"]["adaptive"]["quality"]
    assert (s["status"], s["k"], s["n"], s["value"]) == (
        "measured", 3, 4, 0.75)
    assert len(s["wilson_95"]) == 2


def test_routing_agreement_and_confidence_are_not_quality():
    text = (ROOT / "evaluate.py").read_text(encoding="utf-8")
    body = text.split("def _arm_summary")[1].split("def summarise")[0]
    for word in ("agreement", "reliability", "confidence", "answer_key"):
        assert word not in body


# =================================================================
# The arms are what they say
# =================================================================
def test_the_arm_definitions_are_the_documented_graphs():
    assert evaluate.ARMS == ("adaptive", "always_small", "always_large",
                             "fixed_full")
    assert evaluate.ARM_GRAPHS == {
        "adaptive": None, "always_small": "fast",
        "always_large": "reason", "fixed_full": "safe"}
    assert set(evaluate.ARM_DEFINITIONS) == set(evaluate.ARMS)
    assert config.GRAPH_STEPS["fast"] == [
        "llm_small", "format_check", "calc_check"]
    assert "llm_large" in config.GRAPH_STEPS["safe"]
    assert "verify" in config.GRAPH_STEPS["safe"]


def test_each_baseline_runs_its_own_graph(factory):
    report = evaluate.run_paired(inputs(("q1", FAST_Q)), factory)
    by = {r["arm"]: r for r in report["runs"]}
    assert by["always_small"]["final_graph"] == "fast"
    assert by["always_large"]["final_graph"] == "reason"
    assert by["fixed_full"]["final_graph"] == "safe"
    assert "llm_small" in by["always_small"]["nodes"]
    assert "llm_large" in by["always_large"]["nodes"]
    assert "verify" in by["fixed_full"]["nodes"]
    assert "retrieve" in by["fixed_full"]["nodes"]
    assert "verify" not in by["always_small"]["nodes"]


def test_baselines_never_escalate_but_the_adaptive_arm_may(setup):
    def make(item, arm):
        return setup("ANSWER: NOT_FOUND", PLAIN, GROUNDED, verdict())

    report = evaluate.run_paired(inputs(("q1", FAST_Q)), make)
    by = {r["arm"]: r for r in report["runs"]}
    assert by["adaptive"]["escalations"] >= 1
    for arm in ("always_small", "always_large", "fixed_full"):
        assert by[arm]["escalations"] == 0
    assert by["always_small"]["stop_reason"] in (
        "baseline_check_failed", "baseline_checks_passed")


def test_baseline_mode_is_on_only_inside_the_harness(factory):
    assert config.BASELINE_MODE_ENABLED is False
    inside = []

    def make(item, arm):
        inside.append(config.BASELINE_MODE_ENABLED)
        return factory(item, arm)

    evaluate.run_paired(inputs(("q1", FAST_Q)), make)
    assert inside and all(inside)
    assert config.BASELINE_MODE_ENABLED is False       # put back
    with pytest.raises(RuntimeError):
        executor.run_baseline(config.Query("q", FAST_Q), None, "fast")


def test_baseline_mode_is_put_back_even_when_a_run_raises(factory):
    def make(item, arm):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        evaluate.run_paired(inputs(("q1", FAST_Q)), make)
    assert config.BASELINE_MODE_ENABLED is False


def test_the_application_never_switches_baseline_mode_on():
    for name in ("app.py", "executor.py", "router.py", "llm_client.py"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "BASELINE_MODE_ENABLED = True" not in text, name
    assert "BASELINE_MODE_ENABLED" not in (ROOT / "app.py").read_text(
        encoding="utf-8")


# =================================================================
# Outcomes, stop reasons and budgets are recorded
# =================================================================
def test_outcome_and_stop_reason_are_recorded_for_every_run(factory):
    report = evaluate.run_paired(THREE, factory)
    for r in report["runs"]:
        assert r["outcome"] in config.TERMINAL_STATUSES
        assert r["stop_reason"] and r["final_graph"]
        assert r["nodes"] and len(r["nodes"]) == len(r["node_status"])
        assert r["model_calls"] is not None and r["tool_calls"] is not None


def test_a_budget_termination_is_recorded_and_counted(setup, configure):
    small_profile(configure, max_calls=0)

    def make(item, arm):
        return setup(PLAIN)

    report = evaluate.run_paired(inputs(("q1", FAST_Q)), make,
                                 arms=("adaptive",))
    (run,) = report["runs"]
    assert run["budget_termination"] == "budget_calls"
    assert report["arm_summary"]["adaptive"]["budget_terminations"] == {
        "budget_calls": 1}


def test_the_calculator_tool_is_counted_as_a_tool_call(setup):
    def make(item, arm):
        return setup(PLAIN)

    report = evaluate.run_paired(inputs(("q1", "What is 2 + 2?")), make,
                                 arms=("adaptive", "always_small"))
    by = {r["arm"]: r for r in report["runs"]}
    assert by["adaptive"]["tool_calls"] == 1
    assert by["adaptive"]["model_calls"] == 0
    assert by["always_small"]["tool_calls"] == 0
    assert by["always_small"]["model_calls"] == 1


def test_planned_counts_are_kept_apart_from_measured_counts(factory):
    report = evaluate.run_paired(inputs(("q1", FAST_Q)), factory)
    for r in report["runs"]:
        assert "model_calls_planned" in r["estimated_counts"]
        assert "model_calls_planned" not in r
    s = report["arm_summary"]["adaptive"]
    assert "planned_model_calls" in s and "model_calls" in s


# =================================================================
# The report holds no free text
# =================================================================
def test_the_report_carries_no_question_or_answer(factory):
    report = evaluate.run_paired(THREE, factory)
    text = evaluate.export_report(report)
    for needle in (FAST_Q, GROUNDED_Q, "Blue", "Visitors wear a badge"):
        assert needle not in text
    for run in report["runs"]:
        assert not {"question", "text", "answer", "passages"} & set(run)


def test_an_export_with_free_text_is_refused():
    report = evaluate.summarise([rec("a", "adaptive", text="secret?")],
                                ["a"], ("adaptive",), None, "x")
    with pytest.raises(evaluate.EvaluationError):
        evaluate.export_report(report)


# =================================================================
# The offline demo, and what stays off
# =================================================================
def test_the_offline_demo_is_structural_and_labelled(tmp_path,
                                                     this_computer_only):
    out = tmp_path / "demo.json"
    report = evaluate.paired_demo(out)
    assert out.is_file() and config.BASELINE_MODE_ENABLED is False
    assert report["pairs"]["eligible"] == 4
    assert report["pairs"]["completed"] == 4
    assert report["kind"] == "structural"
    assert "scripted" in report["components"]
    for s in report["arm_summary"].values():
        assert s["measured_latency"]["valid_samples"] == 0
        assert s["quality"]["status"] == "NOT MEASURED"
    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved["claims"]["improvement_over_fixed_pipeline"] == (
        "NOT ESTABLISHED")
    for scenario in app.SCENARIOS.values():
        assert scenario.question not in out.read_text(encoding="utf-8")


def test_the_demo_keeps_similarity_and_nli_off():
    assert config.SIMILARITY_ENABLED is False
    assert app.load_similarity().state == router.SIM_DISABLED
    assert executor.Components(llm=None).similarity is None
    assert executor.Components(llm=None).nli is None
    source = (ROOT / "evaluate.py").read_text(encoding="utf-8")
    demo = source.split("def paired_demo")[1].split("def build_components")[0]
    assert "nli=None" in demo and "similarity" not in demo
    assert app._mode() == (False, False)
    assert "self_harm" not in source.lower()


def test_the_demo_does_not_read_any_protected_data():
    source = (ROOT / "evaluate.py").read_text(encoding="utf-8")
    block = source.split("# Paired evaluation:")[1].split(
        "def build_components")[0]
    for path in ("data/test", "draft_test", "data/review", "d3_review",
                 ".env", "bank_pos"):
        assert path not in block


def test_high_risk_input_is_sent_to_a_person_in_every_arm(setup):
    def make(item, arm):
        return setup(GROUNDED, GROUNDED, verdict(), verdict())

    report = evaluate.run_paired(inputs(("r1", RISK_Q)), make)
    assert {r["outcome"] for r in report["runs"]} == {"HUMAN_REVIEW"}


# =================================================================
# The dashboard
# =================================================================
def sample_report(factory):
    return evaluate.run_paired(THREE, factory,
                               components_label="test doubles")


def test_the_view_keeps_structure_latency_and_quality_apart(factory):
    view, problem = app.paired_view(sample_report(factory))
    assert problem is None
    assert {"arm", "model calls (mean)", "routes", "outcomes"} <= set(
        view["structural"][0])
    assert "measured latency (mean ms)" in view["latency"][0]
    assert "estimated latency (mean ms)" in view["latency"][0]
    assert "answer quality" in view["quality"][0]
    assert not {"measured latency (mean ms)", "answer quality"} & set(
        view["structural"][0])
    assert {r["answer quality"] for r in view["quality"]} == {
        app.NOT_MEASURED}
    assert {r["measured latency (mean ms)"] for r in view["latency"]} == {
        app.NOT_MEASURED}
    assert view["scripted_or_fake"] is True
    assert view["improvement"] == "NOT ESTABLISHED"
    assert view["pairs"]["eligible"] == 3


def test_the_view_shows_a_real_measurement_only_when_one_exists():
    records = [rec(c, "adaptive") for c in "abcdefg"]
    report = evaluate.summarise(records, list("abcdefg"), ("adaptive",),
                                None, "x")
    view, _ = app.paired_view(report)
    assert view["scripted_or_fake"] is False
    assert view["latency"][0]["measured latency (mean ms)"] == "11"
    assert view["latency"][0]["valid real samples"] == "7 of 7"


@pytest.mark.parametrize("bad", [None, {}, [], "x",
                                 {"format": "other"}])
def test_a_wrong_report_is_refused(bad):
    view, problem = app.paired_view(bad)
    assert view is None and "not a paired evaluation report" in problem


def test_a_hollow_report_does_not_crash():
    view, _ = app.paired_view({"format": evaluate.REPORT_FORMAT,
                               "arms": ["adaptive", "x"],
                               "arm_summary": {"adaptive": "junk"}})
    assert view["structural"][0]["completed"] == "-"
    assert view["improvement"] == app.NOT_MEASURED


def test_the_evaluation_page_without_a_report_says_none_was_run(
        monkeypatch, tmp_path, this_computer_only):
    monkeypatch.setattr(config, "PAIRED_REPORT_PATH",
                        tmp_path / "none.json")
    at = page("page_evaluation").run()
    assert not at.exception
    assert "Paired structural comparison" in [s.value for s in at.subheader]
    assert "No paired run has been recorded" in " ".join(
        i.value for i in at.info)


def test_the_evaluation_page_labels_a_scripted_report(
        monkeypatch, tmp_path, factory, this_computer_only):
    path = tmp_path / "r.json"
    path.write_bytes(evaluate.export_report(sample_report(factory))
                     .encode("utf-8"))
    monkeypatch.setattr(config, "PAIRED_REPORT_PATH", path)
    at = page("page_evaluation").run()
    assert not at.exception
    warning = " ".join(w.value for w in at.warning)
    assert "STRUCTURAL comparison only" in warning
    assert "NOT real model latency" in warning
    assert "Answer quality is NOT MEASURED" in warning
    text = json.dumps([str(df.value.to_dict()) for df in at.dataframe])
    for needle in ("always_small", "fixed_full", "NOT MEASURED",
                   "estimated latency (mean ms)", "answer quality"):
        assert needle in text
    assert "Improvement over a fixed pipeline: NOT ESTABLISHED" in " ".join(
        c.value for c in at.caption)
    assert not any("improved" in c.value.lower() or "faster than" in
                   c.value.lower() for c in at.caption)
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Eligible inputs"] == "3"
    assert metrics["Complete pairs"] == "3"


def test_the_evaluation_page_names_incomplete_pairs(
        monkeypatch, tmp_path, factory, this_computer_only):
    def make(item, arm):
        if (item.id, arm) == ("q2", "fixed_full"):
            raise RuntimeError("x")
        return factory(item, arm)

    path = tmp_path / "r.json"
    path.write_bytes(evaluate.export_report(evaluate.run_paired(
        THREE, make, components_label="test doubles")).encode("utf-8"))
    monkeypatch.setattr(config, "PAIRED_REPORT_PATH", path)
    at = page("page_evaluation").run()
    assert not at.exception
    assert "Incomplete pairs are kept, not dropped: q2" in " ".join(
        c.value for c in at.caption)
    assert {m.label: m.value for m in at.metric}["Incomplete pairs"] == "1"


def test_the_page_does_not_run_anything_or_switch_baseline_mode(
        monkeypatch, this_computer_only):
    def boom(*a, **k):
        raise AssertionError("the page ran an evaluation")

    monkeypatch.setattr(evaluate, "run_paired", boom)
    monkeypatch.setattr(evaluate, "paired_demo", boom)
    monkeypatch.setattr(executor, "run_baseline", boom)
    at = page("page_evaluation").run()
    assert not at.exception and config.BASELINE_MODE_ENABLED is False
