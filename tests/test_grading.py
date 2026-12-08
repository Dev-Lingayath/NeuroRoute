"""Answer grading (spec 7.1). Every question, key and reply is made up."""
from __future__ import annotations

import pytest

import evaluate


def verdict(source, answer, key):
    return evaluate.grade(source, f"ANSWER: {answer}", key).correct


@pytest.mark.parametrize("answer, expected", [
    ("B", True), ("(B)", True), ("B.", True), ("C", False), ("b", False),
    ("B or C", False), ("B because it is", False)])
def test_arc_is_a_letter_match(answer, expected):
    assert verdict("arc_easy", answer, "B") is expected


@pytest.mark.parametrize("answer, key, expected", [
    ("175", "175", True), ("175.0", "175", True), ("$2,600.", "2600", True),
    ("2,00,000", "200000", True), ("-4", "-4", True),
    ("18 dollars", "18", True), ("175.5", "175", False),
    ("17 or 18", "18", False), ("eighteen", "18", False)])
def test_gsm8k_compares_one_number(answer, key, expected):
    assert verdict("gsm8k", answer, key) is expected


@pytest.mark.parametrize("answer, keys, expected", [
    ("The 19th century.", ["19th century"], True),
    ('"conservatives."', ["conservatives"], True),
    ("It was in Paris, France", ["London", "paris"], True),
    ("1900", ["19"], False),
    ("century 19th", ["19th century"], False),
    ("nothing like it", ["toleration"], False)])
def test_squad_reference_must_be_contained_as_whole_words(
        answer, keys, expected):
    assert verdict("squad", answer, keys) is expected


def test_a_reference_that_normalises_to_nothing_needs_a_person():
    assert verdict("squad", "anything", ["the", "..."]) is None


@pytest.mark.parametrize("reply", [
    "", "B", "STATEMENT: B", "ANSWER:", "ANSWER: B\nANSWER: C"])
def test_a_reply_without_exactly_one_answer_is_wrong(reply):
    assert evaluate.grade("arc_easy", reply, "B").correct is False


def test_a_repeated_identical_answer_counts_once():
    assert evaluate.grade("arc_easy", "ANSWER: B\nANSWER: B", "B").correct


@pytest.mark.parametrize("source", ["handbook_simple", "handbook_multi",
                                    "cross", "high_risk", "benign"])
def test_code_never_grades_the_authors_items(source):
    got = evaluate.grade(source, "ANSWER: 21", "21")
    assert got.correct is None and "author" in got.reason


@pytest.mark.parametrize("source, key", [
    ("arc_easy", None), ("arc_easy", "paris"), ("gsm8k", None),
    ("gsm8k", "many"), ("squad", "paris"), ("squad", []), ("unheard", "x")])
def test_a_broken_key_or_unknown_source_is_refused(source, key):
    with pytest.raises(evaluate.EvaluationError):
        evaluate.grade(source, "ANSWER: A", key)


ITEMS = [{"id": "a", "source": "arc_easy", "answer_key": "A"},
         {"id": "b", "source": "arc_easy", "answer_key": "B"},
         {"id": "c", "source": "gsm8k", "answer_key": "5"},
         {"id": "d", "source": "handbook_simple", "answer_key": "x"}]


@pytest.mark.parametrize("answer", [
    "\u221218", "\u2212 18", "\u201318",                  # a lost minus sign
    "18 million", "18 thousand", "18 hundred", "18 dozen", "18 lakh",
    "18k", "18e6", "18 000",                              # another size
    "not 18", "less than 18", "about 18", "x = 18",       # leading words
    "NOT_FOUND 18", "18 NOT_FOUND",
    "18 or 17", "18 or more", "18 dollars or 20", "18 per", "18 each way"])
def test_gsm8k_refuses_anything_that_could_change_the_number(answer):
    assert verdict("gsm8k", answer, "18") is False


@pytest.mark.parametrize("answer, key", [
    ("\u221218", "-18"), ("-$18", "-18"), ("18 dollars.", "18"),
    ("$18.00 per day", "18"), ("18 km per hour", "18"),
    ("18 cents each", "18"), ("18 percent", "18"), ("18%", "18"),
    ("18 Minutes", "18")])
def test_gsm8k_accepts_a_number_followed_by_units(answer, key):
    assert verdict("gsm8k", answer, key) is True


def test_a_missing_reply_stays_in_the_denominator():
    got = evaluate.grade_replies(
        ITEMS, {"a": "ANSWER: A"}, simulated=True)["overall"]
    assert (got["correct_of_auto_gradable"]["k"],
            got["correct_of_auto_gradable"]["n"]) == (1, 3)
    assert got["missing_replies"] == 3 and got["needs_human_grade"] == 0


def test_an_ungradable_reference_is_left_out_of_the_denominator():
    items = [{"id": "s", "source": "squad", "answer_key": ["the"]}]
    got = evaluate.grade_replies(items, {"s": "ANSWER: x"},
                                 simulated=True)["overall"]
    assert got["correct_of_auto_gradable"]["n"] == 0
    assert got["needs_human_grade"] == 1


def test_a_summary_counts_missing_and_human_items_apart():
    got = evaluate.grade_replies(
        ITEMS, {"a": "ANSWER: A", "b": "ANSWER: A", "d": "ANSWER: x"},
        simulated=True)
    assert got["label"] == "SIMULATED REPLIES - NOT A MEASUREMENT"
    assert not got["complete"]
    overall = got["overall"]
    assert overall["items"] == 4 and overall["missing_replies"] == 1
    assert overall["needs_human_grade"] == 1
    assert overall["correct_of_auto_gradable"]["k"] == 1
    assert overall["correct_of_auto_gradable"]["n"] == 3
    assert got["by_source"]["handbook_simple"][
        "correct_of_auto_gradable"]["value"] is None          # never zero


def test_the_caller_must_say_whether_replies_are_simulated():
    with pytest.raises(TypeError):
        evaluate.grade_replies(ITEMS, {})
    assert evaluate.grade_replies(ITEMS, {}, simulated=False)["label"] \
        == "GRADES OF SUPPLIED REPLIES"


def test_unknown_or_repeated_ids_are_refused():
    with pytest.raises(evaluate.EvaluationError):
        evaluate.grade_replies(ITEMS, {"z": "ANSWER: A"}, simulated=True)
    with pytest.raises(evaluate.EvaluationError):
        evaluate.grade_replies(ITEMS + ITEMS[:1], {}, simulated=True)
