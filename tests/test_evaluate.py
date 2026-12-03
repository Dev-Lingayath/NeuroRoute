"""evaluate.py with synthetic items, fake model and made-up grades."""
from __future__ import annotations

import csv
import json

import pytest

import config
import data_prep
import evaluate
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
    assert "not built" in capsys.readouterr().out


def test_there_is_no_final_command():
    with pytest.raises(SystemExit):
        evaluate.main(["--final"])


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
