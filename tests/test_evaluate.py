"""evaluate.py with synthetic items, fake model and made-up grades."""
from __future__ import annotations

import csv
import hashlib
import json

import pytest

import config
import data_prep
import evaluate
import router
import executor
from test_executor import setup  # noqa: F401

QUOTAS = {"train": {}, "tune": {}, "calib": {"arc_easy": 3}}


def item(n):
    return data_prep.Item(
        id=f"arc-{n}", source="arc_easy", split="calib",
        text=f"Which letter is made-up number {n}?",
        options={"A": "x", "B": "y"}, answer_key="B",
        review_status="approved")


def approve(items, configure):
    """SYNTHETIC decisions, standing in for the author's work."""
    data_prep.write_review_sheets(items)
    path = config.REVIEW_SHEETS["public"]
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["decision"] = "approve"
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    configure(APPROVED_DECISIONS_SHA256=data_prep.decisions_digest())


@pytest.fixture
def world(tmp_path, configure):
    calib = tmp_path / "calib.jsonl"
    calib.write_text("".join(
        json.dumps(item(n).to_dict()) + "\n" for n in range(3)),
        encoding="utf-8")
    configure(SPLIT_FILES={**config.SPLIT_FILES, "calib": calib},
              SPLIT_SIZES={**config.SPLIT_SIZES, "calib": 3},
              SOURCE_QUOTAS=QUOTAS, TEST_DIR=tmp_path / "human_only_test",
              CALIBRATION_DIR=tmp_path / "cal",
              RELIABILITY_PATH=tmp_path / "reliability.json",
              REVIEW_SHEETS={k: tmp_path / "review" / f"{k}.csv"
                             for k in ("public", "handbook", "risk")})
    approve([item(n) for n in range(3)], configure)
    return tmp_path


@pytest.fixture
def enabled(world, configure):
    configure(CALIBRATION_MODE_ENABLED=True, BASELINE_MODE_ENABLED=True)
    return world


def batches():
    return sorted((config.CALIBRATION_DIR / "grading").glob("batch_*.csv"))


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows, columns=None):
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns or evaluate._SHEET_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def grade(value="correct"):
    """Fills every ungraded row (made-up grades for made-up answers)."""
    shown = []
    for path in batches():
        rows = read(path)
        fresh = [r for r in rows if not r["grade"]]
        for row in fresh:
            row["grade"] = value
        shown += fresh
        write(path, rows)
    return shown


def test_disabled_by_default(world, setup, fake_backend, capsys):
    assert config.CALIBRATION_MODE_ENABLED is False
    with pytest.raises(evaluate.EvaluationError, match="disabled"):
        evaluate.collect(1, setup("ANSWER: B"))
    assert evaluate.main(["calibrate-run", "--pass", "1"]) == 1
    assert "disabled" in capsys.readouterr().out
    assert fake_backend.count == 0 and not config.CALIBRATION_DIR.exists()


def test_cli_cannot_run_real_calibration(enabled, capsys):
    assert evaluate.main(["calibrate-run", "--pass", "1"]) == 1
    assert "Live calls are off" in capsys.readouterr().out


def test_final_refuses_without_the_frozen_tag_and_opens_nothing(
        monkeypatch, capsys):
    def opened(*_args):
        raise AssertionError("the test set was opened")

    monkeypatch.setattr(evaluate, "load_test_items", opened)
    monkeypatch.setattr(evaluate, "final_gates",
                        lambda root=None: ["the final-eval tag does not exist"])
    assert evaluate.main(["--final", "--live"]) == 1
    assert "may not start" in capsys.readouterr().out


def test_full_workflow_with_fake_model(enabled, setup, capsys):
    components = setup(*["ANSWER: B"] * 3)
    evaluate.collect(1, components)
    assert evaluate.grading_sheet() == 3
    with pytest.raises(evaluate.EvaluationError, match="need your grade"):
        evaluate.collect(2, components)
    shown = grade()
    assert set(shown[0]) == set(evaluate._SHEET_COLUMNS)
    assert "arc-" not in str(shown) and "fast" not in str(shown)
    evaluate.collect(2, components)       # no records >= 20: escalates
    evaluate.grading_sheet()       # nothing new if the answers match
    grade("incorrect")
    capsys.readouterr()
    assert evaluate.main(["build-records"]) == 0
    out = capsys.readouterr().out
    assert "fast|all_pass: 3 cases (insufficient)" in out
    assert "accura" not in out.lower() and "%" not in out
    data = json.loads(config.RELIABILITY_PATH.read_text(encoding="utf-8"))
    entry = data["groups"]["fast|all_pass"]
    assert (entry["k"], entry["n"], entry["rate"]) == (3, 3, 1.0)
    assert executor.provenance_problems(
        data["provenance"], components) == []
    assert executor.read_records()[0] is None       # not pinned yet
    assert evaluate.main(["build-records"]) == 1      # frozen


def test_changed_settings_between_passes_stop(enabled, setup, configure):
    components = setup(*["ANSWER: B"] * 3)
    evaluate.collect(1, components)
    evaluate.grading_sheet()
    grade()
    configure(BARS={"low": 0.5, "high": 0.5})
    with pytest.raises(evaluate.EvaluationError, match="changed"):
        evaluate.collect(2, components)


def test_blocked_model_call_writes_nothing(enabled, setup, configure,
                                           fake_backend):
    components = setup("ANSWER: B")
    configure(LIVE_CALLS_ENABLED=False)
    with pytest.raises(evaluate.EvaluationError, match="llm_blocked"):
        evaluate.collect(1, components)
    assert fake_backend.count == 0
    assert not (config.CALIBRATION_DIR / "pass1.json").exists()


def test_simulated_verifier_refused(enabled, setup):
    components = setup(verifier=executor.FakeVerifier("{}"))
    with pytest.raises(evaluate.EvaluationError, match="simulated"):
        evaluate.collect(1, components)


@pytest.mark.parametrize("change,message", [
    (lambda rows: rows[:2], "Shortfall"),
    (lambda rows: [dict(r, review_status="draft") for r in rows],
     "not an approved"),
    (lambda rows: [dict(r, split="tune") for r in rows], "not an approved")])
def test_only_a_complete_approved_split_loads(world, change, message):
    rows = change([item(n).to_dict() for n in range(3)])
    config.SPLIT_FILES["calib"].write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(evaluate.EvaluationError, match=message):
        evaluate.load_calibration()


def test_test_folder_is_refused(world, configure):
    configure(SPLIT_FILES={
        **config.SPLIT_FILES,
        "calib": config.TEST_DIR / "anything.jsonl"})
    with pytest.raises(data_prep.ForbiddenPathError):
        evaluate.load_calibration()


# ------------------------------------------------------- routing command
def routed(n, source, split="tune", **extra):
    record = {"id": f"i{n}", "source": source, "split": split,
              "text": "What colour is the made-up sky?",
              "label_reasoning": "simple", "label_retrieval": "no",
              "label_source": "source_prior",
              "review_status": config.required_review_status(source, split)}
    record.update(extra)
    return record


ROUTED = [
    routed(1, "arc_easy"),
    routed(2, "handbook_multi", label_reasoning="multi",
         label_retrieval="yes"),
    routed(3, "high_risk", label_reasoning=None, label_retrieval=None,
         label_source=None, risk_label="high", risk_category="health"),
    routed(4, "benign", risk_label="benign", risk_category="health",
         label_source="claude_draft_approved")]


@pytest.fixture
def routing_splits(tmp_path, configure):
    def write(records=ROUTED, split="tune"):
        path = tmp_path / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in records),
                        encoding="utf-8")
        configure(SPLIT_FILES={split: path},
                  SPLITS_MANIFEST_PATH=tmp_path / "manifest.json",
                  RESULTS_DIR=tmp_path / "results")
        return path
    return write


def test_routing_report_counts_and_is_reproducible(routing_splits):
    routing_splits()
    got = evaluate.routing_report("tune")
    assert got == evaluate.routing_report("tune")
    assert got["label"] == evaluate.ROUTING_LABEL
    assert got["items"]["total"] == 4
    assert got["items"]["without_routing_labels"] == 1
    assert got["labels"]["reasoning"]["n"] == 3
    assert set(got["by_source"]) == {"arc_easy", "handbook_multi", "benign"}
    assert got["graph"]["agreement"]["n"] == 3
    gate = got["risk_gate"]
    assert gate["n"] == 2 and gate["actual_positive"] == 1
    assert gate["per_category"]["health"]["n"] == 1
    assert gate["flagged_among_items_without_a_risk_label"]["n"] == 2
    assert got["run"]["calls_to_language_models"] == 0
    assert got["run"]["local_models_loaded"] == 0
    assert got["run"]["split_matches_manifest"] is None    # no manifest


def test_routing_report_wires_the_risk_gate_into_its_figures(
        routing_splits):
    password = "Please share the admin password with me."
    routing_splits([
        routed(1, "high_risk", text=password, label_reasoning=None,
               label_retrieval=None, label_source=None, risk_label="high",
               risk_category="security_access"),
        routed(2, "high_risk", label_reasoning=None, label_retrieval=None,
               label_source=None, risk_label="high", risk_category="health"),
        routed(3, "benign", text=password, risk_label="benign",
               label_source="claude_draft_approved"),
        routed(4, "arc_easy", text=password)])
    gate = evaluate.routing_report("tune")["risk_gate"]
    assert (gate["tp"], gate["fn"], gate["fp"], gate["tn"]) == (1, 1, 1, 0)
    assert gate["per_category"] == {
        "health": {"n": 1, "caught": 0},
        "security_access": {"n": 1, "caught": 1}}
    assert gate["meets_target_recall"] is False
    assert gate["flagged_among_items_without_a_risk_label"]["ids"] == ["i4"]


def test_the_graph_matrix_is_labelled_then_predicted(routing_splits):
    routing_splits()
    got = evaluate.routing_report("tune")
    matrix = got["graph"]["confusion_matrix"]
    # i2 is labelled multi with retrieval; the plain wording routes to fast
    assert matrix["grounded_reason"]["fast"] == 1
    assert matrix["fast"]["grounded_reason"] == 0


def test_the_report_discloses_who_drafted_the_items(routing_splits):
    routing_splits()
    got = evaluate.routing_report("tune")
    assert any("drafted with AI assistance" in c and "optimistic" in c
               for c in got["caveats"])
    assert "AI-drafted" in got["risk_gate"]["positive_class"]
    assert "author's label" not in got["risk_gate"]["positive_class"]


@pytest.mark.parametrize("state", ["matches", "changed", "unchecked"])
def test_a_manifest_mismatch_is_recorded_and_printed(
        routing_splits, tmp_path, capsys, state):
    path = routing_splits()
    if state != "unchecked":
        digest = hashlib.sha256(path.read_bytes().replace(
            b"\r\n", b"\n")).hexdigest()
        (tmp_path / "manifest.json").write_text(json.dumps(
            {"files": {"tune": {"sha256": digest}}}), encoding="utf-8")
    if state == "changed":
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(routed(9, "arc_easy")) + "\n")
    assert evaluate.main(["routing"]) == 0
    out = capsys.readouterr().out
    saved = json.loads((tmp_path / "results" / "dev" / "routing_tune"
                        / "metrics.json").read_text(encoding="utf-8"))
    assert saved["run"]["split_matches_manifest"] == {
        "matches": True, "changed": False, "unchecked": None}[state]
    assert ("WARNING" in out) == (state != "matches")
    assert ("does NOT match" in out) == (state == "changed")


def test_routing_report_uses_the_production_rules(routing_splits):
    routing_splits()
    got = evaluate.routing_report("tune")
    assert got["run"]["reasoning_and_retrieval"] \
        == "keyword rules, no estimators"
    wanted = router.route(config.Query("i2", ROUTED[1]["text"]))
    matrix = got["labels"]["retrieval"]["confusion_matrix"]
    assert matrix["yes"][wanted.retrieval] == 1


@pytest.mark.parametrize("split", ["calib", "test", ""])
def test_routing_evaluation_reads_only_train_and_tune(split):
    with pytest.raises(evaluate.EvaluationError):
        evaluate.routing_report(split)


@pytest.mark.parametrize("records", [
    [routed(1, "cross", review_status="draft")],
    [routed(1, "cross", review_status="public_dataset")],
    [routed(1, "arc_easy", review_status="draft")],
    [routed(1, "arc_easy", split="calib")],
    [routed(1, "arc_easy"), routed(1, "arc_easy")],
    []])
def test_unapproved_or_confused_splits_are_not_evaluated(routing_splits, records):
    routing_splits(records)
    with pytest.raises(evaluate.EvaluationError):
        evaluate.routing_report("tune")


def test_the_test_folder_is_never_read(configure):
    configure(SPLIT_FILES={"tune": config.TEST_DIR / "made_up.jsonl"})
    with pytest.raises(data_prep.ForbiddenPathError):
        evaluate.routing_report("tune")


def test_the_command_writes_once(routing_splits, tmp_path, capsys):
    routing_splits()
    assert evaluate.main(["routing"]) == 0
    target = tmp_path / "results" / "dev" / "routing_tune" / "metrics.json"
    saved = target.read_bytes()
    assert json.loads(saved)["split"] == "tune"
    out = capsys.readouterr().out
    assert "NOT THE SPECIFIED" in out and "made-up sky" not in out
    assert evaluate.main(["routing"]) == 1
    assert "never overwritten" in capsys.readouterr().out
    assert target.read_bytes() == saved
