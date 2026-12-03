"""The calibration review gate. Synthetic items only."""
from __future__ import annotations

import csv

import pytest

import config
import data_prep as dp


def public(n, source="arc_easy"):
    return dp.Item(id=f"{source}-{n}", source=source, split="calib",
                   text=f"made-up question {n}", answer_key="A",
                   options={"A": "x", "B": "y"},
                   label_reasoning="simple", label_retrieval="no",
                   label_source="source_prior")


def risk(n, source="high_risk"):
    return dp.Item(id=f"rh-{n}", source=source, split="calib",
                   text=f"made-up risk question {n}", risk_label="high",
                   risk_category="health", review_status="draft")


@pytest.fixture
def sheets(tmp_path):
    return {k: tmp_path / f"{k}.csv" for k in
            ("public", "handbook", "risk")}


@pytest.fixture
def confirm(configure, sheets):
    """Stands in for the author pinning the finished sheets."""
    def _confirm():
        configure(APPROVED_DECISIONS_SHA256=dp.decisions_digest(sheets))
        return dp.load_decisions(sheets)

    return _confirm


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def fill(path, **values):
    data = rows(path)
    for row in data:
        row.update(values)
    with open(path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def test_nothing_is_admitted_without_a_decision(sheets, confirm):
    items = [public(1), risk(1)]
    dp.write_review_sheets(items, sheets=sheets)
    assert confirm() == {}
    admitted, tally = dp.gate_calibration(items, {})
    assert admitted == [] and tally["undecided"] == 2


def test_sheets_have_blank_decisions_and_hide_risk_labels(sheets):
    dp.write_review_sheets([public(1), risk(1)], sheets=sheets)
    row = rows(sheets["public"])[0]
    assert (row["source"], row["item_id"], row["answer_key"]) == (
        "arc_easy", "arc_easy-1", "A")
    assert row["decision"] == "" and "output" not in "".join(row)
    hidden = rows(sheets["risk"])[0]
    assert not {"source", "item_id", "risk_label"} & set(hidden)
    assert "rh-1" not in str(hidden) and "health" not in str(hidden)
    assert all(hidden[c] == "" for c in hidden if c.startswith("user_"))


def test_existing_sheet_is_never_overwritten(sheets):
    dp.write_review_sheets([public(1)], sheets=sheets)
    with pytest.raises(dp.DataPrepError, match="never overwritten"):
        dp.write_review_sheets([public(1)], sheets=sheets)


def test_approval_admits_and_edits_invalidate(sheets, confirm):
    dp.write_review_sheets([public(1)], sheets=sheets)
    fill(sheets["public"], decision="Approve")
    decisions = confirm()
    admitted, _ = dp.gate_calibration([public(1)], decisions)
    assert [i.review_status for i in admitted] == ["approved"]
    changed = public(1)
    changed.answer_key = "B"
    assert dp.gate_calibration([changed], decisions)[0] == []


def test_cannot_skip_an_undecided_public_item():
    items = [public(1), public(2), public(3)]

    def decide(item, value):
        return {dp.content_hash(item): {"decision": value}}

    later = decide(items[2], "approve")
    first = decide(items[0], "approve")
    admitted, _ = dp.gate_calibration(items, {**first, **later})
    assert [i.id for i in admitted] == ["arc_easy-1"]
    rejected = decide(items[1], "reject")
    admitted, tally = dp.gate_calibration(
        items, {**first, **rejected, **later})
    assert [i.id for i in admitted] == ["arc_easy-1", "arc_easy-3"]
    assert tally["rejected"] == 1


def test_users_risk_labels_replace_drafted_ones(sheets, confirm):
    dp.write_review_sheets([risk(1)], sheets=sheets)
    fill(sheets["risk"], decision="approve", user_risk_label="benign",
         user_label_reasoning="simple", user_label_retrieval="no")
    item = dp.gate_calibration([risk(1)], confirm())[0][0]
    assert (item.source, item.risk_label, item.risk_category) == (
        "benign", "benign", None)
    assert item.label_source.startswith("human_audit")


def test_approval_without_own_labels_is_refused(sheets, confirm):
    dp.write_review_sheets([risk(1)], sheets=sheets)
    fill(sheets["risk"], decision="approve")
    with pytest.raises(dp.DataPrepError, match="your"):
        dp.gate_calibration([risk(1)], confirm())


def test_bad_decision_word_is_refused(sheets, confirm):
    dp.write_review_sheets([public(1)], sheets=sheets)
    fill(sheets["public"], decision="yes")
    with pytest.raises(dp.DataPrepError, match="approve or reject"):
        confirm()


def test_formula_cells_are_neutralised(sheets):
    item = public(1)
    item.text = "=HYPERLINK(1)"
    dp.write_review_sheets([item], sheets=sheets)
    assert rows(sheets["public"])[0]["question"].startswith("'=")


def test_review_folder_is_not_the_test_folder():
    assert config.TEST_DIR not in config.REVIEW_DIR.parents
    assert config.REVIEW_DIR != config.TEST_DIR
