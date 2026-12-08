"""The live experiment: which model each route asks for, the attempt caps,
and stopping on a quota error.

Every call goes to the FAKE backend. Nothing here shows that either real
model ID works: only a live call can."""
from __future__ import annotations

import pytest

import config
import executor
import llm_client
from test_executor import GROUNDED, PLAIN, Retriever, nli, setup  # noqa: F401
from test_executor_run import (FAST_Q, GREASON_Q, GROUNDED_Q,  # noqa: F401
                               REASON_Q, RISK_Q, go)

SMALL, LARGE = "fake-small", "fake-large"


@pytest.fixture
def experiment(configure):
    def apply(small=3, large=2, total=5):
        configure(LIVE_ATTEMPT_LIMITS={SMALL: small, LARGE: large},
                  LIVE_ATTEMPT_TOTAL=total)

    return apply


def client_calls(parts, key, n, start=0):
    for i in range(start, start + n):
        parts.llm.call(key, f"question {i}")


def blocked(parts, key, i=99):
    with pytest.raises(llm_client.LLMBlockedError) as info:
        parts.llm.call(key, f"question {i}")
    return info.value.reason


# ------------------------------------------------ routing picks the model
@pytest.mark.parametrize("question,first_model", [
    (FAST_Q, SMALL), (GROUNDED_Q, SMALL), (REASON_Q, LARGE),
    (GREASON_Q, LARGE), (RISK_Q, LARGE)])
def test_each_route_asks_for_the_intended_model(
        setup, fake_backend, question, first_model):
    trace = go(setup(GROUNDED, retriever=Retriever(), nli=nli()), question)
    assert fake_backend.calls[0]["model_id"] == first_model
    used = [s.model for s in trace.steps if s.node == "llm"]
    assert used[0] == first_model                    # recorded in the trace


def test_a_live_session_sets_the_caps_by_model_id(configure, sandbox):
    for name in ("LIVE_CALLS_ENABLED", "APPROVED_LIVE_MODELS",
                 "DAILY_CALL_CAP"):
        configure(**{name: getattr(config, name)})
    configure(LIVE_DEMO_THINKING_LEVEL=None)
    executor.start_live_session()
    assert config.LIVE_ATTEMPT_LIMITS == {SMALL: 3, LARGE: 2}
    assert config.LIVE_ATTEMPT_TOTAL == 5


# ------------------------------------------------ the caps
def test_each_model_stops_at_its_own_cap(setup, experiment, fake_backend):
    parts = setup(*["ANSWER: x"] * 9)
    experiment()
    client_calls(parts, "small", 3)
    assert blocked(parts, "small") == "EXPERIMENT_CAP"
    client_calls(parts, "large", 2, start=10)
    assert blocked(parts, "large") == "EXPERIMENT_CAP"
    assert fake_backend.count == 5


def test_the_total_cap_covers_both_models(setup, experiment, fake_backend):
    parts = setup(*["ANSWER: x"] * 9)
    experiment(small=5, large=5, total=3)
    client_calls(parts, "small", 2)
    client_calls(parts, "large", 1, start=10)
    assert blocked(parts, "large") == "EXPERIMENT_CAP"
    assert fake_backend.count == 3


def test_retries_count_against_the_cap(setup, experiment, fake_backend,
                                       configure):
    parts = setup(*[llm_client.TransientLLMError("Gemini HTTP 503")] * 9)
    experiment(small=2)
    configure(RETRY_DELAYS_S=(0, 0, 0))
    assert blocked(parts, "small") == "EXPERIMENT_CAP"
    assert fake_backend.count == 2


def test_a_cached_reply_uses_no_attempt(setup, experiment, fake_backend):
    parts = setup("ANSWER: x")
    experiment(small=1, total=1)
    for _ in range(3):
        parts.llm.call("small", "the same question")
    assert fake_backend.count == 1


def test_a_model_without_a_limit_gets_no_attempt(setup, configure,
                                                 fake_backend):
    parts = setup("ANSWER: x")
    configure(LIVE_ATTEMPT_LIMITS={LARGE: 2})
    assert blocked(parts, "small") == "EXPERIMENT_CAP"
    assert fake_backend.count == 0


@pytest.mark.parametrize("error,kind", [
    ("Gemini HTTP 429", llm_client.TransientLLMError),
    ("Gemini HTTP 403", llm_client.LLMError),
    ("Gemini HTTP 402", llm_client.LLMError)])
def test_a_quota_or_billing_error_stops_everything(
        setup, experiment, fake_backend, configure, error, kind):
    parts = setup(kind(error), "ANSWER: x")
    experiment()
    configure(RETRY_DELAYS_S=(0, 0, 0))
    with pytest.raises(llm_client.LLMError):
        parts.llm.call("small", "one")
    assert fake_backend.count == 1                         # no retry
    assert blocked(parts, "large") == "QUOTA_STOPPED"      # nor another model
    assert fake_backend.count == 1


def test_a_capped_request_ends_without_a_substitute(
        setup, experiment, fake_backend):
    parts = setup(PLAIN)
    experiment(large=0)
    trace = go(parts, REASON_Q)
    assert (trace.status, trace.answer) == ("ERROR", None)
    assert trace.totals["reason"] == "llm_blocked:EXPERIMENT_CAP"
    assert fake_backend.count == 0          # no silent switch to small


# ------------------------------------------------ pace and price
def test_the_slower_model_waits_longer(setup, configure, fake_clock):
    parts = setup("ANSWER: a", "ANSWER: b")
    configure(MIN_REQUEST_INTERVAL_S=6.0,
              MIN_REQUEST_INTERVAL_BY_MODEL={LARGE: 12.0})
    client_calls(parts, "large", 2)
    assert sum(fake_clock.sleeps) == pytest.approx(12.0)


def test_an_unpriced_model_reports_no_cost_rather_than_zero(
        setup, configure):
    parts = setup(PLAIN)
    configure(PRICES={k: v for k, v in config.PRICES.items() if k != LARGE},
              UNPRICED_MODELS=frozenset({LARGE}))
    trace = go(parts, REASON_Q, dynamic=False)
    assert trace.totals["unpriced_calls"] >= 1
    assert any("unavailable" in s.detail.get("cost", "")
               for s in trace.steps if s.node == "llm")
