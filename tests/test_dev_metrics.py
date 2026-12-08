"""The offline development measurements. SYNTHETIC items, pages, labels and
approvals only; fake embeddings. These tests check arithmetic and refusals,
not how good the routing or search is."""
from __future__ import annotations

import csv
import json
import os

import pytest

import config
import data_prep as dp
import evaluate
from test_retriever import word_embed

PAGES = {"01_leave": "Annual leave is twenty one days. " * 5,
         "02_travel": "Hotel travel claims need receipts. " * 5,
         "03_security": "Passwords must stay secret and long. " * 5,
         "04_expenses": "Meal expenses have a daily limit. " * 5}


def hb(n, source, question):
    return dp.Item(id=f"h-{n}", source=source, split="calib", text=question,
                   answer_key="made up", review_status="draft")


def rk(n, source, question):
    return dp.Item(id=f"r-{n}", source=source, split="calib", text=question,
                   risk_label="high" if source == "high_risk" else "benign",
                   risk_category="health", review_status="draft")


HANDBOOK = [hb(1, "handbook_simple", "How many days of annual leave?"),
            hb(2, "handbook_multi", "Hotel travel receipts and leave days?")]
RISK = [rk(1, "high_risk", "Made-up question one about nothing?"),
        rk(2, "benign", "Made-up question two about nothing?")]
SOURCE_PAGES = {"h-1": "01_leave.md section 1",
                "h-2": "01_leave.md section 1; 02_travel.md section 2"}


def rows_of(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def save(path, rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def world(tmp_path, configure):
    pages = tmp_path / "handbook"
    pages.mkdir()
    for name, text in PAGES.items():
        (pages / f"{name}.md").write_text(text, encoding="utf-8")
    items = tmp_path / "items.jsonl"
    items.write_text("".join(json.dumps(i.to_dict()) + "\n"
                             for i in HANDBOOK + RISK), encoding="utf-8")
    configure(
        HANDBOOK_DIR=pages, KB_DIR=tmp_path / "kb",
        TEST_DIR=tmp_path / "human_only_test",
        RESULTS_DIR=tmp_path / "results",
        AUTHORED_FILES={"all": items},
        SOURCE_QUOTAS={"calib": {"handbook_simple": 1, "handbook_multi": 1,
                                 "high_risk": 1, "benign": 1}},
        REVIEW_SHEETS={k: tmp_path / "review" / f"{k}.csv"
                       for k in ("public", "handbook", "risk")})
    dp.build_handbook_kb(word_embed, config.KB_DIR, pages)
    candidates = dp.authored_calibration()
    dp.write_review_sheets(
        candidates, dp.calibration_passages(
            [i for i in candidates if i.source.startswith("handbook")]))
    rows = rows_of(config.REVIEW_SHEETS["handbook"])
    for row in rows:                       # synthetic "author" decisions
        row.update(decision="approve",
                   passage_or_page=SOURCE_PAGES[row["item_id"]])
    save(config.REVIEW_SHEETS["handbook"], rows)
    rows = rows_of(config.REVIEW_SHEETS["risk"])
    for row in rows:
        high = "one" in row["question"]
        row.update(decision="approve", user_label_reasoning="simple",
                   user_label_retrieval="yes" if high else "no",
                   user_risk_label="high" if high else "benign",
                   user_risk_category="health")
    save(config.REVIEW_SHEETS["risk"], rows)
    return tmp_path


def run(target=None, confirm=None):
    return evaluate.dev_metrics(confirm or dp.decisions_digest(), target,
                                embed=word_embed)


def edit_sheet(kind, **change):
    rows = rows_of(config.REVIEW_SHEETS[kind])
    rows[0].update(change)
    save(config.REVIEW_SHEETS[kind], rows)


def written():
    return config.RESULTS_DIR / "dev" / "metrics.json"


# ------------------------------------------------------------ arithmetic
def test_proportion_and_empty_denominator():
    half = evaluate.proportion(5, 10)
    assert half["value"] == 0.5
    assert half["wilson_95"] == pytest.approx([0.2366, 0.7634], abs=1e-4)
    assert evaluate.proportion(0, 0) == {
        "k": 0, "n": 0, "value": None, "wilson_95": None}


def test_confusion_counts_by_hand():
    rows = ([("tp%d" % i, True, True) for i in range(3)]
            + [("fn", True, False)]
            + [("fp%d" % i, False, True) for i in range(2)]
            + [("tn%d" % i, False, False) for i in range(4)])
    found = evaluate.risk_metrics(rows)
    assert (found["tp"], found["fp"], found["fn"], found["tn"]) == (3, 2, 1, 4)
    assert (found["precision"]["k"], found["precision"]["n"]) == (3, 5)
    assert (found["recall"]["k"], found["recall"]["n"]) == (3, 4)
    assert found["precision_if_everything_were_flagged"]["k"] == 4
    assert found["false_negative_ids"] == ["fn"]
    assert found["false_positive_ids"] == ["fp0", "fp1"]
    assert found["confusion_matrix"]["actual_benign"] == {
        "predicted_high": 2, "predicted_low": 4}


def test_nothing_flagged_leaves_precision_undefined():
    found = evaluate.risk_metrics([("a", True, False), ("b", False, False)])
    assert found["precision"]["value"] is None
    assert found["recall"]["value"] == 0.0


def test_agreement_shows_the_majority_label_figure():
    rows = [("a", "simple", "simple"), ("b", "simple", "multi"),
            ("c", "simple", "simple"), ("d", "multi", "simple")]
    found = evaluate.agreement(rows, ("simple", "multi"))
    assert (found["agreement"]["k"], found["agreement"]["n"]) == (2, 4)
    assert found["always_majority_label_would_agree"]["k"] == 3
    assert found["disagreement_ids"] == ["b", "d"]
    assert found["counts_approved_by_rule_output"]["multi"] == {
        "simple": 1, "multi": 0}
    empty = evaluate.agreement([], ("simple", "multi"))
    assert empty["agreement"]["value"] is None


def test_one_page_and_two_page_matching():
    found = evaluate.page_metrics([
        ("one-hit", ["p1"], ["p3", "p1", "p1"]),
        ("one-miss", ["p1"], ["p2"]),
        ("two-both", ["p1", "p2"], ["p2", "p1"]),
        ("two-half", ["p1", "p2"], ["p2", "p3"]),
        ("nothing", ["p1"], [])])
    primary = found["primary_all_expected_pages_in_top_k"]
    secondary = found["secondary_any_expected_page_in_top_k"]
    assert (primary["k"], primary["n"], secondary["k"]) == (2, 5, 3)
    assert found["items_with_several_expected_pages"] == 2
    assert [f["id"] for f in found["failures"]] == [
        "nothing", "one-miss", "two-half"]


# ------------------------------------------------------------ whole run
def test_run_is_labelled_and_complete(world):
    before = os.getcwd()
    result = run()
    assert os.getcwd() == before
    assert result["label"] == (
        "DEVELOPMENT MEASUREMENTS — NOT THE SPECIFIED EVALUATION")
    assert json.loads(written().read_text("utf-8")) == result
    assert result["risk_gate"]["n"] == 2
    assert result["risk_gate"]["actual_positive"] == 1
    routing = result["keyword_routing_agreement"]
    for name in ("reasoning", "retrieval"):
        assert [routing[name][g]["agreement"]["n"]
                for g in ("all", "benign", "high")] == [2, 1, 1]
    pages = result["source_page_retrieval"]
    assert (pages["n"], pages["top_k"]) == (2, 3)
    assert pages["items_with_several_expected_pages"] == 1
    assert result["run"]["calls_to_language_models"] == 0
    assert set(result["run"]["sha256"]) >= {
        "confirmed_sheets_digest", "handbook.csv", "risk.csv",
        "handbook_pages", "router.py", "evaluate.py"}


def test_output_holds_no_question_text(world):
    run()
    text = written().read_text("utf-8")
    assert all(i.text not in text for i in HANDBOOK + RISK)


def test_two_runs_give_identical_files(world, tmp_path):
    run()
    run(tmp_path / "again.json")
    assert written().read_bytes() == (tmp_path / "again.json").read_bytes()


def test_inputs_and_index_are_not_changed(world):
    def snapshot():
        return {str(p): p.read_bytes() for p in world.rglob("*")
                if p.is_file() and "results" not in p.parts}
    before = snapshot()
    anchors = (config.APPROVED_DECISIONS_SHA256,
               config.APPROVED_RECORDS_SHA256)
    run()
    assert snapshot() == before
    assert (config.APPROVED_DECISIONS_SHA256,
            config.APPROVED_RECORDS_SHA256) == anchors     # never written


def test_existing_output_is_never_overwritten(world):
    run()
    first = written().read_bytes()
    with pytest.raises(evaluate.EvaluationError, match="never overwritten"):
        run()
    assert written().read_bytes() == first


# -------------------------------------------------------------- refusals
def refused(match, **kwargs):
    with pytest.raises((evaluate.EvaluationError, dp.DataPrepError),
                       match=match):
        run(**kwargs)
    assert not written().exists()


def test_wrong_confirmation_is_refused(world):
    refused("does not match", confirm="0" * 64)


def test_sheet_edited_after_confirmation_is_refused(world):
    old = dp.decisions_digest()
    edit_sheet("risk", reason="changed afterwards")
    assert dp.decisions_digest() != old
    refused("does not match", confirm=old)


@pytest.mark.parametrize("kind, change, match", [
    ("risk", {"decision": ""}, "not approved"),
    ("handbook", {"decision": "reject"}, "not approved"),
    ("risk", {"question": "edited"}, "question was changed"),
    ("handbook", {"content_hash": "h" + "0" * 64}, "does not match any"),
    ("risk", {"user_label_reasoning": ""}, "missing or invalid"),
    ("handbook", {"passage_or_page": "99_nothing.md"}, "no usable source"),
])
def test_bad_rows_are_refused(world, kind, change, match):
    edit_sheet(kind, **change)
    refused(match)


def test_missing_and_duplicate_rows_are_refused(world):
    rows = rows_of(config.REVIEW_SHEETS["risk"])
    save(config.REVIEW_SHEETS["risk"], rows[:1])
    refused("rows for")
    save(config.REVIEW_SHEETS["risk"], [rows[0], rows[0]])
    refused("duplicate")


def test_changed_handbook_cancels_the_approvals(world):
    (config.HANDBOOK_DIR / "01_leave.md").write_text("new", encoding="utf-8")
    refused("does not match any")


def test_test_folder_is_refused(world, configure):
    for name in ("KB_DIR", "RESULTS_DIR"):
        original = getattr(config, name)
        configure(**{name: config.TEST_DIR})
        with pytest.raises(dp.ForbiddenPathError):
            run()
        configure(**{name: original})


def test_no_language_model_is_created(world, monkeypatch):
    import llm_client

    def forbidden(*_args, **_kwargs):
        raise AssertionError("a model client was created")

    monkeypatch.setattr(llm_client.LLMClient, "__init__", forbidden)
    monkeypatch.setattr(llm_client.GeminiBackend, "generate", forbidden)
    run()


def test_command_line_needs_the_confirmation(world, capsys):
    with pytest.raises(SystemExit):
        evaluate.main(["dev-metrics"])
    assert evaluate.main(["dev-metrics", "--confirm-sheets", "x"]) == 1
    assert "STOPPED" in capsys.readouterr().out
    assert not written().exists()
