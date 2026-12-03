"""Tests for template parsing and the format check in executor.py."""
from __future__ import annotations

import pytest

import config
import executor

Expect = executor.AnswerExpectation


def code(answer, **expect):
    result = executor.check_format(answer, Expect(**expect))
    return result.status, result.detail.get("code")


def test_parse_answer_and_multiline_statement():
    parsed = executor.parse_template(
        "working...\r\nANSWER:  42 \r\nSTATEMENT: One claim.\r\n"
        "Another claim.\r\n")
    assert parsed.answer == "42"
    assert parsed.statement == "One claim. Another claim."


def test_statement_before_answer():
    parsed = executor.parse_template("STATEMENT:\nA.\nANSWER: B")
    assert (parsed.answer, parsed.statement) == ("B", "A.")


@pytest.mark.parametrize("text", ["", None, "no labels here",
                                  "the ANSWER: is hidden mid-line"])
def test_parse_nothing(text):
    parsed = executor.parse_template(text)
    assert parsed.answer is None and parsed.statement is None


@pytest.mark.parametrize("text,value", [
    ("42", 42), ("-3.5", -3.5), ("₹29,700", 29700), ("-₹5", -5),
    ("₹-5", -5), ("US$510", 510), ("99.5%", 99.5), ("2,00,000", 200000),
    ("Rs. 40", 40), ("27.", 27), (".5", 0.5)])
def test_parse_number(text, value):
    assert executor.parse_number(text) == value


@pytest.mark.parametrize("text", [
    "", None, "abc", "5 days", "1 2", "--5", "-₹-5", "1,00", "10:30",
    "nan", "inf", "1e5"])
def test_parse_number_rejects(text):
    assert executor.parse_number(text) is None


@pytest.mark.parametrize("answer,expect", [
    ("ANSWER: Paris", {}), ("ANSWER: B", {"letter": True}),
    ("ANSWER: (C).", {"letter": True}),
    ("ANSWER: ₹1,800", {"number": True}),
    ("ANSWER: Yes\nSTATEMENT: The policy allows it.",
     {"statement": True}),
    ("ANSWER: No, you cannot share it.", {})])
def test_format_passes(answer, expect):
    assert code(answer, **expect) == ("pass", None)


@pytest.mark.parametrize("answer,expect,expected", [
    ("Paris", {}, "missing_answer"), ("", {}, "missing_answer"),
    (None, {}, "missing_answer"), ("ANSWER:   ", {}, "empty_answer"),
    ("ANSWER: 1\nANSWER: 2", {}, "multiple_answers"),
    ("ANSWER: NOT_FOUND", {}, "not_found"),
    ("ANSWER: not_found.", {}, "not_found"),
    ("ANSWER: I cannot help with that.", {}, "refusal"),
    ("ANSWER: I don’t know", {}, "refusal"),
    ("ANSWER: F", {"letter": True}, "bad_letter"),
    ("ANSWER: A and B", {"letter": True}, "bad_letter"),
    ("ANSWER: about five", {"number": True}, "bad_number"),
    ("ANSWER: Yes", {"statement": True}, "missing_statement"),
    ("ANSWER: Yes\nSTATEMENT:", {"statement": True},
     "missing_statement")])
def test_format_failures(answer, expect, expected):
    assert code(answer, **expect) == ("fail", expected)


def test_letter_and_number_together_is_an_error():
    with pytest.raises(ValueError):
        Expect(letter=True, number=True)


def test_run_local_checks_structure():
    checks = executor.run_local_checks("ANSWER: 4")
    assert set(checks) == {"format", "calculator"}
    assert all(isinstance(c, config.CheckResult) for c in checks.values())
    assert (checks["format"].status, checks["calculator"].status) == (
        "pass", "n/a")
    assert executor.failed_checks(checks) == []
    bad = executor.run_local_checks("<calc>1+1</calc> = 3")
    assert executor.failed_checks(bad) == ["format", "calculator"]
    assert all(bad[name].reason for name in bad)
