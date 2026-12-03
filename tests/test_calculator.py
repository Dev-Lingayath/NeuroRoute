"""Tests for the restricted calculator and the calculator check in
executor.py. Made-up fixtures only."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

import config
import executor


@pytest.mark.parametrize("expr,value", [
    ("2 + 2", 4), ("20 - 3", 17), ("17 + 2 * 5", 27), ("(1+2)*3", 9),
    ("7 / 2", 3.5), ("7 % 3", 1), ("2 ** 10", 1024), ("-5 + +2", -3),
    ("2 ** -1", 0.5), ("  3*4  ", 12), ("0.1 + 0.2", 0.3),
    ("1_000 + 1", 1001)])
def test_correct_values(expr, value):
    assert executor.safe_eval(expr) == pytest.approx(value)


@pytest.mark.parametrize("expr", [
    "__import__('os').system('echo hi')", "open('x')", "abs(-1)", "x + 1",
    "(1).real", "().__class__", "[1, 2]", "{1: 2}", "'a' * 3", "b'a'",
    "True + 1", "None", "1j", "1 < 2", "1 and 2", "not 1", "~1",
    "7 // 2", "1 << 3", "1 & 2", "lambda: 1", "[i for i in (1,)]",
    "(a := 1)", "1 if 1 else 2", "1, 2", "x = 1", "1; 2", "f'{1}'",
    "...", "2 @ 3"])
def test_unsafe_or_unsupported_rejected(expr):
    with pytest.raises(executor.CalcError):
        executor.safe_eval(expr)


@pytest.mark.parametrize("expr", [
    "2 ** 11", "2 ** -11", "9 ** 9 ** 9", "((10**10)**10)**10",
    "1e400", "1e19", "10**10 * 10**10", "1 / 0", "5 % 0", "0 ** -1",
    "(-8) ** 0.5", "1" + "+1" * 100, "-" * 5000 + "1", "", "   ", "2 +",
    "((1)", "1\x00", "007"])
def test_limits_and_malformed_rejected(expr):
    with pytest.raises(executor.CalcError):
        executor.safe_eval(expr)


@pytest.mark.parametrize("expr", [None, 5, b"1+1"])
def test_non_text_rejected(expr):
    with pytest.raises(executor.CalcError):
        executor.safe_eval(expr)


def test_no_eval_or_exec_in_source():
    source = Path(executor.__file__).read_text(encoding="utf-8")
    called = {node.func.id for node in ast.walk(ast.parse(source))
              if isinstance(node, ast.Call)
              and isinstance(node.func, ast.Name)}
    assert not called & {"eval", "exec", "compile", "__import__"}


# ------------------------------------------------------ the check
GOOD = ("<calc>20 - 3</calc> = 17\n<calc>17 + 2 * 5</calc> = 27\n"
        "ANSWER: 27")


def code(answer):
    result = executor.check_calc(answer)
    return result.status, result.detail.get("code")


def test_spec_example_passes():
    result = executor.check_calc(GOOD)
    assert result.status == "pass" and result.detail["final_compared"]
    assert [t["computed"] for t in result.detail["tags"]] == [17, 27]


@pytest.mark.parametrize("answer", ["ANSWER: 27", "", None])
def test_no_tags_is_not_applicable(answer):
    assert executor.check_calc(answer).status == "n/a"


@pytest.mark.parametrize("answer", [
    "<calc>9000*3</calc> = ₹27,000\nANSWER: ₹27,000",
    "<calc>2*100000</calc> = 2,00,000.\nANSWER: 2,00,000",
    "<calc>3-5</calc> = -2\nANSWER: -2",
    "<CALC>1+1</CALC> = 2, so\nANSWER: 2",
    "<calc>4*5</calc> = 20\nANSWER: 20 licences",
    "<calc>10/3</calc> = 3.3333333\nANSWER: 3.3333333",
    "ANSWER: <calc>2+3</calc> = 5"])
def test_accepted_forms(answer):
    assert code(answer) == ("pass", None)


def test_non_numeric_answer_passes_without_comparison():
    result = executor.check_calc("<calc>5-2</calc> = 3\nANSWER: Yes")
    assert result.status == "pass"
    assert result.detail["final_compared"] is False


@pytest.mark.parametrize("answer,expected", [
    ("<calc>2+2</calc> = 5\nANSWER: 5", "wrong_result"),
    ("<calc>10/3</calc> = 3.33\nANSWER: 3.33", "wrong_result"),
    ("<calc>2+2</calc>\nANSWER: 4", "missing_result"),
    ("<calc>2+2</calc> = four\nANSWER: 4", "missing_result"),
    ("<calc>2+2</calc> = 4e3\nANSWER: 4", "missing_result"),
    ("<calc>1+1</calc> = 2,00\nANSWER: 2", "missing_result"),
    ("<calc>x+2</calc> = 4\nANSWER: 4", "bad_expression"),
    ("<calc></calc> = 4\nANSWER: 4", "bad_expression"),
    ("<calc>2+2 = 4\nANSWER: 4", "malformed_tags"),
    ("2+2</calc> = 4\nANSWER: 4", "malformed_tags"),
    ("<calc><calc>1</calc></calc> = 1\nANSWER: 1", "malformed_tags"),
    ("<calc>2+2</calc> = 4\nANSWER: 5", "final_mismatch"),
    ("<calc>2+2</calc> = 4", "missing_answer"),
    ("<calc>2+2</calc> = 4\nANSWER:", "missing_answer"),
    ("<calc>2+2</calc> = 4\nANSWER: 4\nANSWER: 4", "missing_answer"),
    ("<calc>2+2</calc> = 4\nANSWER: 4 or 5", "ambiguous_final")])
def test_failures(answer, expected):
    assert code(answer) == ("fail", expected)


def test_all_tags_evaluated_even_after_a_failure():
    result = executor.check_calc(
        "<calc>2+2</calc> = 9\n<calc>3*3</calc> = 9\nANSWER: 9")
    assert result.detail["code"] == "wrong_result"
    assert [t["computed"] for t in result.detail["tags"]] == [4, 9]


def test_final_must_equal_last_not_first():
    answer = ("<calc>1+1</calc> = 2\n<calc>2+2</calc> = 4\nANSWER: 2")
    assert code(answer) == ("fail", "final_mismatch")


# ------------------------------------------- multiple numbers
TWO = ("<calc>1000*1/100</calc> = 10\n<calc>10*60</calc> = 600\n")


@pytest.mark.parametrize("answer,question", [
    (TWO + "ANSWER: 10 hours, 600 minutes", ""),
    ("<calc>9000-7500</calc> = 1500\n<calc>1500*3</calc> = 4500\n"
     "ANSWER: 4500 over 3 nights", ""),
    ("<calc>20-3</calc> = 17\nANSWER: 17 of 20 licences", ""),
    ("<calc>2*5</calc> = 10\nANSWER: 10 licences for team 7",
     "How many licences does team 7 need?")])
def test_correct_multi_number_answers_pass(answer, question):
    assert executor.check_calc(answer, question).status == "pass"


@pytest.mark.parametrize("answer,expected", [
    (TWO + "ANSWER: 10 hours, 700 minutes", "final_mismatch"),
    (TWO + "ANSWER: 99 hours, 600 minutes", "ambiguous_final")])
def test_wrong_multi_number_answers_fail(answer, expected):
    assert code(answer) == ("fail", expected)


def test_missing_and_wrong_results_are_distinguished():
    result = executor.check_calc(
        "<calc>1+1</calc>\n<calc>2+2</calc> = 9\nANSWER: 9")
    assert result.detail["code"] == "wrong_result"
    assert result.detail["codes"] == ["missing_result", "wrong_result"]
    assert [t["code"] for t in result.detail["tags"]] == [
        "missing_result", "wrong_result"]


def test_magnitude_limit_is_configurable(monkeypatch):
    assert executor.safe_eval("10**10") == 1e10
    monkeypatch.setattr(config, "CALC_MAX_MAGNITUDE", 100)
    with pytest.raises(executor.CalcError):
        executor.safe_eval("101")


def test_refusal_phrases_are_configurable(monkeypatch):
    assert executor.check_format("ANSWER: pass").status == "pass"
    monkeypatch.setattr(config, "REFUSAL_PHRASES", ("pass",))
    result = executor.check_format("ANSWER: pass")
    assert result.detail["code"] == "refusal"


# ------------------------------------------- which number is final
SUM = "<calc>2+2</calc> = 4\n"
CHAIN = "<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\n"


@pytest.mark.parametrize("answer", [
    SUM + "ANSWER: 4 or 2", SUM + "ANSWER: 2 or 4", SUM + "ANSWER: 4 or five",
    SUM + "ANSWER: either 4 apples", SUM + "ANSWER: maybe 4",
    SUM + "ANSWER: 4, 2", SUM + "ANSWER: 4/2", SUM + "ANSWER: 4-2",
    SUM + "ANSWER: 2 and 4", SUM + "ANSWER: 4 to 2", SUM + "ANSWER: not 4",
    CHAIN + "ANSWER: 17, not 27", CHAIN + "ANSWER: 17 apples, not 27"])
def test_ambiguous_final_is_rejected(answer):
    assert code(answer) == ("fail", "ambiguous_final")


@pytest.mark.parametrize("answer", [
    CHAIN + "ANSWER: 27", CHAIN + "ANSWER: 27 licences, not 17",
    CHAIN + "ANSWER: 20 licences minus 3, total 27",
    CHAIN + "ANSWER: 17 licences, then 27 in total",
    "<calc>1500*3</calc> = 4500\nANSWER: 3 nights cost 4500"])
def test_clear_final_is_accepted(answer):
    assert code(answer) == ("pass", None)


@pytest.mark.parametrize("answer,expected", [
    (CHAIN + "ANSWER: total 17 of 27", "final_mismatch"),
    (CHAIN + "ANSWER: 17", "final_mismatch"),
    ("<calc>2+2</calc>\nANSWER: 4", "missing_result"),
    ("<calc>2+2</calc> = 3\nANSWER: 4", "wrong_result")])
def test_incorrect_and_missing_stay_distinct(answer, expected):
    assert code(answer) == ("fail", expected)
