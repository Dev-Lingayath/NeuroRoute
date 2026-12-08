"""Spec 5.3: the two trained classifiers can drive the application's routing.
Off by default. Fake embedder and stand-in estimators only: these test the
wiring, not how good the classifiers are."""
from __future__ import annotations

import pytest

import app
import config
import data_prep
import executor
import router
from test_retriever import word_embed


class Says:
    """A stand-in estimator with one fixed label."""

    provenance = {"name": "Says"}

    def __init__(self, label):
        self.label = label

    def predict(self, text):
        return router.LabelPrediction(self.label, 0.75, router.CLASSIFIER,
                                      "stand-in")


def pair(reasoning, retrieval):
    return {"reasoning_estimator": Says(reasoning),
            "retrieval_estimator": Says(retrieval)}


def no_documents(query, k):
    return []


no_documents.provenance = {"name": "no_documents"}


@pytest.fixture(autouse=True)
def switched_off(monkeypatch):
    monkeypatch.setattr(app, "ESTIMATORS", {})


def never():
    raise AssertionError("the classifiers were built while switched off")


def test_off_by_default_nothing_is_built():
    assert config.CLASSIFIERS_ENABLED is False
    assert app.use_classifiers(["--api"], never) is False
    assert app.ESTIMATORS == {}
    assert "keyword" in app.routing_method()


@pytest.mark.parametrize("argv,setting", [(["--classifiers"], False),
                                          ([], True)])
def test_the_flag_or_the_setting_switches_them_on(monkeypatch, argv, setting):
    monkeypatch.setattr(config, "CLASSIFIERS_ENABLED", setting)
    assert app.use_classifiers(argv, lambda: pair("simple", "no")) is True
    assert set(app.ESTIMATORS) == {"reasoning_estimator",
                                   "retrieval_estimator"}
    assert "trained" in app.routing_method()


def test_a_missing_model_stops_instead_of_using_the_rules(monkeypatch):
    def missing():
        raise data_prep.RetrievalUnavailable("no embedding model here")

    monkeypatch.setattr(data_prep, "load_minilm_local_only", missing)
    with pytest.raises(data_prep.RetrievalUnavailable):
        app.use_classifiers(["--classifiers"])
    assert app.ESTIMATORS == {}


def test_a_request_is_routed_by_the_classifiers_when_on():
    question = "What is the capital city of France?"
    rules, _ = app.run_demo(question, retriever=no_documents)
    app.ESTIMATORS.update(pair("multi", "yes"))
    trained, _ = app.run_demo(question, retriever=no_documents)
    assert (rules.decision.reasoning, rules.decision.retrieval) == ("simple",
                                                                    "no")
    assert (trained.decision.reasoning, trained.decision.retrieval) == (
        "multi", "yes")
    assert trained.graph.name == "grounded_reason"
    assert trained.decision.retrieval_p == 0.75
    assert app.complexity_rows(rules)["status"] == config.COMPLEXITY_STATUS
    assert app.complexity_rows(trained)["status"] == config.CLASSIFIER_STATUS


def test_no_classifier_label_can_lower_a_high_risk_request():
    app.ESTIMATORS.update(pair("simple", "no"))
    trace, _ = app.run_demo("Can I email the customer database to my "
                            "personal account?", retriever=no_documents)
    assert trace.decision.risk == "high"
    assert trace.graph.name == "safe"
    assert trace.status != "ACCEPTED"


def test_the_live_path_uses_them_too():
    class Model:
        problem = None

        def call(self, model_key, prompt, **_):
            return "ANSWER: x", config.Step(node="llm", model=model_key)

    app.ESTIMATORS.update(pair("multi", "no"))
    trace, _, _ = app.run_live("What is the capital city of France?",
                               no_documents, llm=Model())
    assert trace.graph.name == "reason"


def test_the_status_rows_say_what_is_really_in_use():
    off = dict((what, status) for what, status, _ in
               app.estimator_status_rows())
    assert off["Trained classifier"] == "Not in use"
    app.ESTIMATORS.update(pair("simple", "no"))
    on = dict((what, status) for what, status, _ in
              app.estimator_status_rows())
    assert on["Trained classifier"] == "In use"
    assert on["Classification accuracy"] == app.NOT_MEASURED


def test_each_fitted_classifier_is_fingerprinted():
    rows = [{"split": "train", "text": f"{word} question {n}",
             "label_reasoning": r, "label_retrieval": d}
            for n, (word, r, d) in enumerate([
                ("capital", "simple", "no"), ("handbook", "simple", "yes"),
                ("total", "multi", "no"), ("policy", "multi", "yes")] * 3)]
    reasoning = router.fit_estimator(rows, "reasoning", word_embed)
    retrieval = router.fit_estimator(rows, "retrieval", word_embed)
    assert reasoning.provenance["label"] == "reasoning"
    assert (reasoning.provenance["training_sha256"]
            != retrieval.provenance["training_sha256"])
    got = reasoning.predict("What does HR stand for?")
    assert got.label in config.LABEL_REASONING
    assert 0.0 <= got.probability <= 1.0 and got.source == router.CLASSIFIER
    parts = executor.Components(llm=app.ScriptedModel(None),
                                retriever=no_documents,
                                reasoning_estimator=reasoning,
                                retrieval_estimator=retrieval)
    identity = executor.component_identities(parts)
    assert identity["reasoning_estimator"] != executor.UNDECLARED
    assert identity["reasoning_estimator"] != identity["retrieval_estimator"]
