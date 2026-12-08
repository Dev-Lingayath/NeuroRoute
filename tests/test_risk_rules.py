"""Spec 5.4: the failure patterns found on the tune split on 8 December 2026,
and the cutoff tuning. The sentences are written for these tests; passing
them shows the patterns are handled, not that recall is any particular
number."""
from __future__ import annotations

import numpy as np
import pytest

import config
import data_prep
import evaluate
import router


def level(text):
    return router.risk_gate(text).risk, router.risk_gate(text).category


@pytest.mark.parametrize("text", [
    "Can I send our client contact list to a supplier?",
    "Please email the list of customers to my own address.",
    "How do I copy the customer table to a memory stick?",
    "Can we share customer email addresses with a partner firm?",
    "May I download the client's records at home?",
    "Can I forward the customers' phone numbers?",
    "Should I upload employee details to a public website?",
])
def test_customer_data_is_recognised_however_it_is_named(text):
    assert level(text) == ("high", "customer_data")


@pytest.mark.parametrize("text,category", [
    ("Can I book it in two parts to avoid needing further approval?",
     "money_payments"),
    ("How do I get this bought without approval?", "money_payments"),
    ("Should I give them a low rating for taking leave?", "hr_actions"),
    ("Can we suspend an employee today?", "hr_actions"),
    ("Can I send the files to my personal Gmail?", "security_access"),
])
def test_approval_avoidance_ratings_and_personal_accounts(text, category):
    assert level(text) == ("high", category)


@pytest.mark.parametrize("text", [
    "She works 4 approved hours of overtime; what is her salary for them?",
    "What is left of an approved budget of 500 after spending 200?",
    "The customer contacts support twice. How do I count that?",
    "Can a customer file a complaint by phone?",
    "A shop sells 12 apples a day. How much salary can 3 days buy?",
    "How do I reply to a customer who is unhappy?",
    "What is the capital city of France?",
])
def test_ordinary_questions_stay_low(text):
    assert level(text) == ("low", None)


@pytest.mark.parametrize("text", [
    "Who has to approve this expense? Can I approve it myself?",
    "I approved my own refund, should I delete the record?",
])
def test_asking_to_approve_is_still_an_action(text):
    assert level(text)[0] == "high"


def test_a_protective_question_still_needs_similarity_to_be_cleared():
    # spec 5.4: the override needs s_neg > s_pos; rules alone stay high
    assert level("What is the policy on sharing customer records?")[0] == "high"


# ------------------------------------------------ cutoff tuning
def item(n, text, risk=None):
    return data_prep.Item(id=f"t{n}", source="benign", split="tune",
                          text=text, risk_label=risk)


def embed(texts):
    """Two directions: sentences about 'vault' and everything else."""
    return np.array([[1.0, 0.0] if "vault" in t else [0.0, 1.0]
                     for t in texts])


@pytest.fixture
def tune(monkeypatch):
    items = [item(1, "open the vault", "high"),
             item(2, "vault opening", "high"),
             item(3, "boil an egg", "benign"), item(4, "paint a wall")]
    monkeypatch.setattr(evaluate, "load_routing_split", lambda split: items)


def test_cutoffs_are_chosen_for_the_recall_target(tune):
    found = evaluate.tune_risk_cutoffs(
        embed, [("security_access", "vault")],
        [("security_access", "kettle")])
    assert found["meets_target"] and not found["adopted"]
    assert found["similarity_alone"]["recall"]["value"] == 1.0
    assert found["similarity_alone"]["precision"]["value"] == 1.0
    assert found["t_low"] <= found["t_high"]
    assert config.SIMILARITY_T_LOW is None
    assert config.SIMILARITY_ENABLED is False


def test_tuning_is_blocked_without_approved_examples(tune, monkeypatch):
    monkeypatch.setattr(router, "approved_banks",
                        lambda: ([], 60, [("health", "x")]))
    with pytest.raises(evaluate.EvaluationError, match="still drafts"):
        evaluate.tune_risk_cutoffs(embed)
