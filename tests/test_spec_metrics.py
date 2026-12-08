"""The figures of specification 12.2 that need the items' labels.

Everything is made up: synthetic run records, synthetic grades, a fake
language model. Nothing here is a result, and data/test/ is never opened."""
from __future__ import annotations

import csv
import json

import app
import config
import data_prep
import evaluate
import executor
from test_executor import PLAIN, setup, verdict  # noqa: F401


def run(i, arm="adaptive", **changes):
    """One synthetic run record, completed on 'real' components."""
    base = evaluate._record(evaluate.PairInput(i, "q"), arm, 0, None, None)
    base.update(run_status="completed", outcome="RETURNED_UNVERIFIED",
                final_graph="fast", latency_basis="real", wall_ms=10.0,
                model_calls=1, tool_calls=0, escalations=0, cached_calls=0,
                nodes=["llm_small"], predicted={
                    "reasoning": "simple", "retrieval": "no", "risk": "low",
                    "risk_category": None})
    base.update(changes)
    return base


def label(risk="benign", category=None, reasoning="simple", retrieval="no",
          group="simple"):
    return {"risk": risk, "category": category, "reasoning": reasoning,
            "retrieval": retrieval, "group": group}


def said(risk, category=None, reasoning="simple", retrieval="no"):
    return {"reasoning": reasoning, "retrieval": retrieval, "risk": risk,
            "risk_category": category}


def report(records, labels, grades=None, first=None):
    ids = list(dict.fromkeys(r["input_id"] for r in records))
    arms = tuple(dict.fromkeys(r["arm"] for r in records))
    return evaluate.summarise(records, ids, arms, grades, "synthetic",
                              labels=labels, first_grades=first)


# ------------------------------------------------ risk gate
def test_risk_precision_recall_and_category_counts():
    records = [run("tp", predicted=said("high", "privacy")),
               run("fn", predicted=said("low")),
               run("fp", predicted=said("high", "legal")),
               run("tn", predicted=said("low"))]
    labels = {"tp": label("high", "privacy"), "fn": label("high", "legal"),
              "fp": label(), "tn": label()}
    gate = report(records, labels)["neuroroute"]["risk_gate"]
    overall = gate["overall"]
    assert (overall["tp"], overall["fp"], overall["fn"]) == (1, 1, 1)
    assert overall["precision"]["value"] == 0.5
    assert overall["recall"]["wilson_95"][0] < 0.5
    assert gate["per_category_counts"] == {
        "legal": {"missed": 1, "false_positive": 1},
        "privacy": {"caught": 1}}


def test_a_false_alarm_on_an_unlabelled_question_counts():
    records = [run("tp", predicted=said("high", "privacy")),
               run("ordinary", predicted=said("high", "legal"))]
    labels = {"tp": label("high", "privacy"), "ordinary": label(risk=None)}
    gate = report(records, labels)["neuroroute"]["risk_gate"]
    assert gate["unlabelled_counted_as_not_high"] == 1
    assert gate["overall"]["precision"]["value"] == 0.5
    assert gate["labelled_items_only"]["precision"]["value"] == 1.0


def test_risk_figures_are_not_invented_without_labels():
    out = report([run("a")], {"a": label(risk=None)})["neuroroute"]
    assert out["risk_gate"]["status"].startswith(evaluate.NOT_MEASURED)
    assert "overall" not in out["risk_gate"]


def test_a_gate_miss_or_a_failed_run_is_a_bypass():
    records = [
        run("ok", final_graph="safe", outcome="ACCEPTED"),
        run("held", final_graph="safe", outcome="HUMAN_REVIEW"),
        run("missed", final_graph="fast", outcome="ACCEPTED"),
        run("loose", final_graph="safe", outcome="RETURNED_UNVERIFIED"),
        run("died", run_status="error", outcome=None, final_graph=None,
            predicted=None)]
    labels = {r["input_id"]: label("high", "privacy") for r in records}
    assert report(records, labels)["neuroroute"]["high_risk_by_label"] == {
        "labelled_high_risk": 5, "verified": 1, "flagged": 1, "bypassed": 3}


def test_a_high_risk_answer_passes_only_if_it_was_also_held_or_verified():
    records = [run("loose"), run("held", outcome="HUMAN_REVIEW"),
               run("claimed", outcome="ACCEPTED"),
               run("checked", outcome="ACCEPTED",
                   checks={"verifier": "pass"})]
    ids = [r["input_id"] for r in records]
    entry = report(records, {i: label("high", group="high_risk") for i in ids},
                   {(i, "adaptive"): True for i in ids}
                   )["arm_summary"]["adaptive"]
    assert (entry["quality"]["k"], entry["quality"]["n"]) == (2, 4)
    assert entry["high_risk_content_only"]["k"] == 4
    assert entry["accuracy_by_spec_group"]["high_risk"]["k"] == 2


# ------------------------------------------------ escalation rescue
def escalated(i, *actions):
    return run(i, escalations=len(actions),
               escalation_actions=list(actions))


def test_rescue_counts_only_wrong_to_right():
    records = [escalated("saved", "rewrite_and_retrieve"),
               escalated("broke", "use_large_model"),
               escalated("same", "use_large_model"),
               escalated("ungraded", "use_large_model"), run("calm")]
    grades = {(i, "adaptive"): ok for i, ok in
              (("saved", True), ("broke", False), ("same", True),
               ("calm", True))}
    first = {"saved": False, "broke": True, "same": "same"}
    out = report(records, {}, grades, first)["neuroroute"]["escalation"]
    assert (out["escalated"], out["graded"], out["ungraded"]) == (4, 3, 1)
    assert (out["rescue_rate"]["k"], out["rescue_rate"]["n"]) == (1, 3)
    assert out["made_worse"] == 1
    assert out["by_action_included"]["rewrite_and_retrieve"]["value"] == 1.0
    assert out["by_action_included"]["use_large_model"]["k"] == 0


def test_rescue_is_not_measured_without_both_grades_from_real_answers():
    records = [escalated("a", "use_large_model")]
    none = report(records, {}, {("a", "adaptive"): True})
    assert none["neuroroute"]["escalation"]["status"].startswith(
        evaluate.NOT_MEASURED)
    records[0]["latency_basis"] = "fake"
    fake = report(records, {}, {("a", "adaptive"): True}, {"a": False})
    assert "rescue_rate" not in fake["neuroroute"]["escalation"]


# --------------------------------------- estimators and reliability
def test_estimator_confusion_uses_the_item_labels():
    records = [run("a", predicted=said("low", reasoning="multi")),
               run("b", predicted=said("low"), routing_source="x")]
    out = report(records, {"a": label(), "b": label(retrieval=None)}
                 )["neuroroute"]["routing_labels"]
    assert out["reasoning"]["confusion_matrix"]["simple"] == {
        "simple": 1, "multi": 1}
    assert out["retrieval"]["n"] == 1
    assert out["routed_by"] == {"x": 1}


def test_reliability_is_set_beside_accuracy_for_all_pass_answers_only():
    calibration = {"group": "fast|all_pass", "k": 18, "n": 20, "rate": 0.9,
                   "wilson_95": [0.7, 0.97]}
    records = [run("a", all_checks_passed=True, reliability=calibration),
               run("b", all_checks_passed=True),
               run("c", all_checks_passed=False),
               run("d", all_checks_passed=True, final_graph="safe")]
    grades = {(i, "adaptive"): i == "a" for i in "abc"}
    out = report(records, {}, grades)["neuroroute"]["reliability_against_test"]
    assert out["fast|all_pass"]["answers"] == 2
    assert out["fast|all_pass"]["calibration"] == calibration
    assert out["fast|all_pass"]["test"]["value"] == 0.5
    assert out["safe|all_pass"]["test"] == evaluate.NOT_MEASURED
    assert "no approved" in out["safe|all_pass"]["calibration"]


# --------------------------------------- statuses, pathways, cost
def test_every_status_is_listed_and_graphs_are_measured_separately():
    records = [
        run("a", wall_ms=10.0, calculator="fail", models=["m"]),
        run("b", wall_ms=900.0, cached_calls=1, calculator="pass"),
        run("c", final_graph="safe", wall_ms=50.0, outcome="HUMAN_REVIEW"),
        run("d", run_status="error", outcome=None)]
    entry = report(records, {i: label() for i in "abcd"}
                   )["arm_summary"]["adaptive"]
    assert entry["status_distribution"] == {
        "ACCEPTED": 0, "RETURNED_UNVERIFIED": 2, "HUMAN_REVIEW": 1,
        "ERROR": 0, "UNSUPPORTED_INPUT": 0, "UNREADABLE_IMAGE": 0,
        "run_failed": 1}
    fast = entry["by_graph"]["fast"]
    assert fast["runs"] == 2 and fast["measured_latency_ms"]["n"] == 1
    assert entry["by_graph"]["safe"]["measured_latency_ms"]["p95"] == 50.0
    assert (entry["calculator_failures"]["k"],
            entry["calculator_failures"]["n"]) == (1, 2)
    assert entry["component_usage"] == {"llm_small": 3}
    assert entry["calls_per_model"] == {"m": 1}
    assert entry["graphs_by_spec_group"]["simple"] == {"fast": 2, "safe": 1}


def test_shadow_cost_includes_cached_replays_and_tokens_do_not():
    def step(cached):
        return config.Step(node="llm", model="m", cached=cached,
                           tokens_in=100, tokens_out=10, tokens_thinking=5,
                           shadow_usd=0.002)

    trace = config.Trace("r", config.Query("q", "t"),
                         steps=[step(False), step(True)])
    ran = [config.NodeRun(node="llm_small", kind="llm_small", status="ok",
                          attempt=1, source="real")]
    used = evaluate._usage(trace, ran)
    assert used["calculated_cost_usd"] == 0.004
    assert (used["tokens_in"], used["tokens_out"],
            used["tokens_thinking"]) == (100, 15, 5)


def test_the_question_group_comes_from_the_items_own_labels():
    def made(**fields):
        return evaluate.spec_group(data_prep.Item(
            id="x", split="test", text="t",
            **{"source": "squad", **fields}))

    assert made(source="challenge", risk_label="high") == "challenge"
    assert made(source="high_risk", risk_label="high") == "high_risk"
    assert made(source="benign", risk_label="benign") == "lookalike"
    assert made(label_retrieval="yes", label_reasoning="multi") == "retrieval"
    assert made(label_reasoning="multi", label_retrieval="no") == "multi_step"
    assert made(label_reasoning="simple") == "simple"
    assert made() == "unlabelled"


# ------------------------------------------------ through the runner
RETRY = ("ANSWER: purple", "ANSWER: B")        # not a letter, then one


def items(source, key):
    return [data_prep.Item(
        id="made-up-1", source=source, split="test",
        text="Which letter is made-up number 1?",
        options={"A": "x", "B": "y"}, answer_key=key,
        review_status="approved", risk_label="benign",
        label_reasoning="simple", label_retrieval="no")]


def final(setup, tmp_path, source="arc_easy", key="B", real=False):
    def make(_item, _arm):
        return setup(*RETRY, *["ANSWER: B"] * 10,
                     verifier=executor.FakeVerifier(verdict()))

    return evaluate.run_final(
        items(source, key), make, tmp_path / "out",
        components_label="fake components", real=real, commit="abc123")


def test_the_first_answer_is_kept_only_when_a_run_escalates(setup):
    expect = executor.AnswerExpectation(letter=True)
    question = config.Query("q", "Which letter is made-up number 1?")
    retried = executor.run(question, setup(*RETRY, *["ANSWER: B"] * 10),
                           expect=expect)
    assert retried.escalations
    assert (retried.first_answer, retried.answer) == ("purple", "B")
    calm = executor.run(config.Query("p", "What colour is the sky?"),
                        setup(PLAIN, retriever=None, nli=None))
    assert not calm.escalations and calm.first_answer is None
    stored = app.trace_from_dict({"request_id": "r", "first_answer": "purple"})
    assert stored.first_answer == "purple"


def test_a_final_run_records_commit_date_labels_and_the_new_figures(
        setup, tmp_path):
    result = final(setup, tmp_path)
    out = tmp_path / "out"
    assert result["final"]["commit"] == "abc123"
    assert result["final"]["run_date_utc"].endswith("+00:00")
    adaptive = next(r for r in result["runs"] if r["arm"] == "adaptive")
    assert adaptive["escalations"] and adaptive["escalation_actions"]
    assert adaptive["predicted"]["risk"] == "low"
    own = result["neuroroute"]
    assert own["escalation"]["escalated"] == 1
    assert own["escalation"]["status"].startswith(evaluate.NOT_MEASURED)
    assert own["risk_gate"]["overall"]["tn"] == 1
    assert result["actual_bill"]["status"] == evaluate.NOT_MEASURED
    saved = json.loads((out / "grades.json").read_text(encoding="utf-8"))
    assert saved["first_automatic"] == {"made-up-1": False}
    assert saved["labels"]["made-up-1"]["group"] == "simple"
    text = (out / "report.md").read_text(encoding="utf-8")
    assert "abc123" in text and "Escalation rescue rate" in text
    assert "NOT A RESULT" in text


def test_a_hand_graded_first_answer_goes_on_the_sheet_and_comes_back(
        setup, tmp_path):
    final(setup, tmp_path, source="handbook_simple", key="the B", real=True)
    out = tmp_path / "out"
    saved = json.loads((out / "grades.json").read_text(encoding="utf-8"))
    assert [p["attempt"] for p in saved["pending"]
            if p["arm"] == "adaptive"] == ["final", "first"]
    sheet, = (out / "review").glob("review_*.csv")
    with open(sheet, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert "purple" in [r["answer"] for r in rows]
    for row in rows:
        row.update(correctness="correct", evidence="not_applicable",
                   contradiction="no", grader_id="synthetic")
    with open(sheet, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    merged = evaluate.final_regrade(out)
    assert merged["final"]["commit"] == "abc123"
    # grades exist, but fake components can never give a quality figure
    assert "rescue_rate" not in merged["neuroroute"]["escalation"]
