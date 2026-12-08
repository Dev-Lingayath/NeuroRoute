"""The fair comparison, the final runner and the answer review report.

Everything is fake: made-up items, a fake language model, fake search and
a fake evidence model. Grades in these tests are SYNTHETIC. Nothing here
is a result, and data/test/ is never opened."""
from __future__ import annotations

import csv
import json
import subprocess

import pytest

import config
import data_prep
import evaluate
import executor
import llm_client
from test_executor import PLAIN, Retriever, nli, setup, verdict  # noqa: F401

REPLY = "ANSWER: B"


def item(n, source="arc_easy", key="B"):
    return data_prep.Item(
        id=f"made-up-{n}", source=source, split="test",
        text=f"Which letter is made-up number {n}?",
        options={"A": "x", "B": "y"}, answer_key=key,
        review_status="approved")


def maker(setup, reply=REPLY):
    def make(_item, _arm):
        return setup(*[reply] * 12, verifier=executor.FakeVerifier(verdict()))

    return make


def final(setup, tmp_path, items=None, real=False):
    return evaluate.run_final(
        items or [item(1), item(2)], maker(setup), tmp_path / "out",
        components_label="fake components", real=real)


# ------------------------------------------------ fairness
def test_every_arm_gets_the_same_expected_answer_format(
        setup, monkeypatch):
    seen = []
    real_run, real_base = executor.run, executor.run_baseline
    monkeypatch.setattr(executor, "run", lambda q, c, **kw: seen.append(
        kw["expect"]) or real_run(q, c, **kw))
    monkeypatch.setattr(executor, "run_baseline", lambda q, c, g, e:
                        seen.append(e) or real_base(q, c, g, e))
    expect = executor.AnswerExpectation(letter=True)
    evaluate.run_paired([evaluate.PairInput("a", "Which letter?", expect)],
                        maker(setup))
    assert seen == [expect] * 4


def test_no_arm_is_answered_from_another_arms_cache(setup, fake_backend):
    before = config.CACHE_DB_PATH
    report = evaluate.run_paired(
        [evaluate.PairInput("a", "What colour is the sky?")], maker(setup),
        arms=("always_small", "adaptive"))
    assert config.CACHE_DB_PATH == before
    assert all(not r["cached_calls"] for r in report["runs"])


def test_different_budgets_are_stated():
    assert evaluate.arm_budgets("adaptive")["max_seconds"] == 20
    assert evaluate.arm_budgets("always_large") == {
        "max_escalations": 0, "max_model_calls": 5, "max_seconds": None}


def test_fake_replies_have_no_tokens_or_cost(setup):
    report = evaluate.run_paired(
        [evaluate.PairInput("a", "What colour is the sky?")], maker(setup))
    for run in report["runs"]:
        assert run["tokens_in"] is None and run["tokens_out"] is None
        assert run["calculated_cost_usd"] is None
        assert run["request_id"] and run["models"]


# ------------------------------------------------ final runner
def test_a_pipeline_test_is_never_a_result(setup, tmp_path):
    report = final(setup, tmp_path)
    assert "NOT A RESULT" in report["final"]["result_kind"]
    assert all(s["quality"]["status"] == evaluate.NOT_MEASURED
               for s in report["arm_summary"].values())
    out = tmp_path / "out"
    assert json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert "NOT A RESULT" in (out / "report.md").read_text(encoding="utf-8")
    assert len((out / "runs.jsonl").read_text(
        encoding="utf-8").splitlines()) == 8


def test_results_are_never_overwritten(setup, tmp_path):
    final(setup, tmp_path)
    with pytest.raises(evaluate.EvaluationError, match="never overwritten"):
        final(setup, tmp_path)


def test_a_failed_run_stays_in_the_results(setup, tmp_path):
    def make(it, arm):
        if arm == "always_large":
            raise RuntimeError("synthetic")
        return maker(setup)(it, arm)

    report = evaluate.run_final(
        [item(1)], make, tmp_path / "out", components_label="fake",
        real=False)
    assert report["arm_summary"]["always_large"]["errors"] == 1
    assert report["pairs"]["incomplete"] == 1


def test_answers_a_person_must_grade_are_put_on_a_blind_sheet(
        setup, tmp_path):
    report = final(setup, tmp_path,
                   [item(1, source="handbook_simple", key="text")])
    assert report["final"]["runs_needing_a_person"] == 4
    sheet, = (tmp_path / "out" / "review").glob("review_*.csv")
    text = sheet.read_text(encoding="utf-8-sig")
    assert not [w for w in ("fake-small", "fake-large", "always_",
                            "grounded", "RETURNED") if w in text]


def test_the_test_set_must_be_complete(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text(json.dumps(item(1).to_dict()) + "\n", encoding="utf-8")
    with pytest.raises(evaluate.EvaluationError, match="170"):
        evaluate.load_test_items(path)


def git(folder, *args):
    subprocess.run(["git", "-C", str(folder), "-c", "user.name=t",
                    "-c", "user.email=t@example.invalid",
                    "-c", "commit.gpgsign=false", *args],
                   check=True, capture_output=True)


def test_the_gates_need_a_clean_tagged_commit(tmp_path):
    git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("1", encoding="utf-8")
    git(tmp_path, "add", "a.txt")
    git(tmp_path, "commit", "-qm", "one")
    assert "does not exist" in evaluate.final_gates(tmp_path)[0]
    git(tmp_path, "tag", "final-eval")
    assert evaluate.final_gates(tmp_path) == []
    (tmp_path / "a.txt").write_text("2", encoding="utf-8")
    assert "uncommitted" in evaluate.final_gates(tmp_path)[0]


def test_final_stops_if_the_quota_cannot_cover_it(monkeypatch, capsys):
    monkeypatch.setattr(evaluate, "final_gates", lambda root=None: [])
    monkeypatch.setattr(evaluate, "load_test_items", lambda path: (
        _ for _ in ()).throw(AssertionError("opened")))
    assert evaluate.main(["--final", "--live"]) == 1
    assert "at least 680" in capsys.readouterr().out
    assert evaluate.main(["--final"]) == 1
    assert "add --live" in capsys.readouterr().out


# ------------------------------------------------ answer review
def stored(n, model="real-small", route="grounded", answer=None):
    return {"request_id": f"req-{n}", "answer": answer or f"answer {n}",
            "query": {"text": f"question {n}", "group": "handbook"},
            "graph": {"name": route}, "totals": {},
            "status": "RETURNED_UNVERIFIED",
            "steps": [{"node": "llm", "model": model}] if model else [],
            "checks": {"nli": {"status": "pass"}}}


def grade_sheet(folder, label):
    """Fill the sheet with SYNTHETIC labels chosen by `label(question)`."""
    sheet, = folder.glob("review_*.csv")
    rows = list(csv.DictReader(sheet.read_text(
        encoding="utf-8-sig").splitlines()))
    for row in rows:
        row.update(label(row["question"]))
    with open(sheet, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def labels(correctness="correct", evidence="sufficient",
           contradiction="no", grader="g1"):
    return {"correctness": correctness, "evidence": evidence,
            "contradiction": contradiction, "grader_id": grader}


def report_for(tmp_path, traces, label):
    folder = tmp_path / "review"
    evaluate.review_export(traces, folder)
    grade_sheet(folder, label)
    return evaluate.reliability_report(evaluate.read_review(folder))


def test_below_twenty_graded_answers_there_is_no_rate(tmp_path):
    report = report_for(tmp_path, [stored(n) for n in range(19)],
                        lambda q: labels())
    group = report["by_route"]["grounded"]
    assert (group["n"], group["status"], group["rate"]) == (
        19, "insufficient data", None)


def test_twenty_graded_answers_give_a_wilson_interval(tmp_path):
    wrong = {"question 0", "question 1"}
    report = report_for(
        tmp_path, [stored(n) for n in range(20)],
        lambda q: labels("incorrect", "insufficient", "yes")
        if q in wrong else labels())
    group = report["by_model"]["real-small"]
    low, high = executor.wilson(18, 20)
    assert (group["k"], group["n"], group["rate"]) == (18, 20, 0.9)
    assert group["wilson_95"] == [round(low, 4), round(high, 4)]
    assert report["contradiction_rate"]["k"] == 2
    assert report["evidence"] == {"sufficient": 18, "insufficient": 2}


@pytest.mark.parametrize("label,counted", [
    (labels(grader=""), 0), (labels(correctness=""), 0),
    (labels(correctness="uncertain"), 1),
    (labels(correctness="partially_correct"), 1)])
def test_only_a_named_graders_label_counts(tmp_path, label, counted):
    report = report_for(tmp_path, [stored(1)], lambda q: label)
    assert report["counted_model_answers"] == counted
    group = report["by_route"].get("grounded", {"n": 0})
    assert group["n"] == (
        1 if label["correctness"] == "partially_correct" and counted else 0)


@pytest.mark.parametrize("model,kind", [
    ("simulated-small", "scripted"), (None, "tool")])
def test_scripted_and_tool_answers_never_count(tmp_path, model, kind):
    report = report_for(tmp_path, [stored(1, model=model)],
                        lambda q: labels())
    assert report["counted_model_answers"] == 0
    assert report["graded_but_not_counted"] == {kind: 1}


def test_a_changed_answer_or_unknown_label_stops_the_report(tmp_path):
    folder = tmp_path / "review"
    evaluate.review_export([stored(1)], folder)
    grade_sheet(folder, lambda q: {**labels(), "answer": "edited"})
    with pytest.raises(evaluate.EvaluationError, match="besides"):
        evaluate.read_review(folder)
    grade_sheet(folder, lambda q: {**labels("brilliant"),
                                   "answer": "answer 1"})
    with pytest.raises(evaluate.EvaluationError, match="correctness"):
        evaluate.read_review(folder)


def test_an_answer_is_put_on_a_sheet_once(tmp_path):
    folder = tmp_path / "review"
    assert evaluate.review_export([stored(1)], folder) == 1
    assert evaluate.review_export([stored(1)], folder) == 0


def test_a_review_never_creates_reliability_records(tmp_path):
    report_for(tmp_path, [stored(n) for n in range(25)], lambda q: labels())
    assert not executor.lookup_reliability("grounded").sufficient


def test_a_yes_no_answer_costs_no_further_calls(setup, fake_backend):
    reply = "ANSWER: Yes\nSTATEMENT: Visitors wear a badge."
    components = setup(reply, retriever=Retriever(), nli=nli(),
                       verifier=None)
    trace = executor.run(config.Query(
        "q", "What does the handbook say about visitors?"), components)
    assert fake_backend.count == 1 and not trace.escalations
    assert trace.status == "RETURNED_UNVERIFIED"
    assert trace.totals["reason"] == "no_step_for_nli_unverifiable"


def test_hand_grades_flow_back_into_the_final_figures(setup, tmp_path):
    final(setup, tmp_path, [item(1, source="handbook_simple", key="the B")],
          real=True)
    out = tmp_path / "out"
    with pytest.raises(evaluate.EvaluationError, match="still need"):
        evaluate.final_regrade(out)
    sheet, = (out / "review").glob("review_*.csv")
    assert "the B" in sheet.read_text(encoding="utf-8-sig")
    grade_sheet(out / "review", lambda q: labels())
    report = evaluate.final_regrade(out)
    # grades exist, but fake components can never give a quality figure
    assert all(s["quality"]["status"] == evaluate.NOT_MEASURED
               for s in report["arm_summary"].values())
    assert (out / "metrics_graded.json").exists()


def test_review_sheet_reads_traces_the_app_stored(
        setup, configure, tmp_path, capsys):
    configure(LOGS_DIR=tmp_path / "logs")
    components = setup(PLAIN, retriever=None, nli=None, verifier=None)
    trace = executor.run(config.Query("q", "What colour is the sky?"),
                         components)
    assert evaluate.main(["review-sheet"]) == 0
    assert "1 answers to grade" in capsys.readouterr().out


# --------------------------------------------- spec 12.2 statistics
def test_p95_is_the_nearest_rank():
    values = list(range(1, 101))
    assert evaluate._latency_stats(values)["p95"] == 95
    assert evaluate._latency_stats([7.0])["p95"] == 7.0
    assert evaluate._latency_stats([])["p95"] is None


def test_paired_bootstrap_is_reproducible_and_brackets_the_difference():
    a, b = [1] * 30 + [0] * 10, [1] * 20 + [0] * 20
    first = evaluate.paired_bootstrap(a, b)
    assert first == evaluate.paired_bootstrap(a, b)
    assert first["difference"] == 0.25 and first["resamples"] == 2000
    low, high = first["interval_95"]
    assert low <= 0.25 <= high


def test_paired_bootstrap_of_identical_arms_is_zero():
    same = evaluate.paired_bootstrap([1, 0, 1], [1, 0, 1])
    assert (same["difference"], same["interval_95"]) == (0.0, [0.0, 0.0])
    assert evaluate.paired_bootstrap([], [])["difference"] is None
    with pytest.raises(evaluate.EvaluationError):
        evaluate.paired_bootstrap([1], [])


def test_no_grades_means_no_accuracy_difference():
    rows = {a: [] for a in evaluate.ARMS}
    summary = {a: {"quality": {"status": evaluate.NOT_MEASURED}}
               for a in evaluate.ARMS}
    assert evaluate._paired_differences(
        rows, evaluate.ARMS, [], summary, None) == {}


# ------------------------------------------ calibration components
def test_calibration_components_are_refused_while_live_is_off():
    with pytest.raises(evaluate.EvaluationError, match="Live calls are off"):
        evaluate.build_components()


def test_calibration_is_refused_when_the_limits_are_too_small(
        live, monkeypatch):
    live(DAILY_CALL_CAP=10)
    monkeypatch.setattr(config, "LIVE_ATTEMPT_TOTAL", 5)
    monkeypatch.setattr(data_prep, "HandbookRetriever",
                        lambda *a, **k: pytest.fail("must refuse first"))
    with pytest.raises(evaluate.EvaluationError, match="allow 5"):
        evaluate.build_components()


def test_the_calibration_command_is_disabled_by_default(capsys):
    assert evaluate.main(["calibrate-run", "--pass", "1", "--live"]) == 1
    assert "Calibration is disabled" in capsys.readouterr().out
