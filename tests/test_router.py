"""Tests for router.py. All text here is made up for testing. No data
files, no models, no network (conftest.py blocks it)."""
from __future__ import annotations

import re
import zlib

import numpy as np
import pytest

import config
import router


def q(text="What does HR stand for?", **kw):
    return config.Query(id="t1", text=text, **kw)


def fake_embed(texts):
    """Deterministic bag-of-words vectors (stands in for MiniLM)."""
    out = np.zeros((len(texts), 64))
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            out[row, zlib.crc32(word.encode()) % 64] += 1.0
    return out


class FixedEstimator:
    def __init__(self, label, p=0.9):
        self.label, self.p = label, p

    def predict(self, text):
        return router.LabelPrediction(self.label, self.p,
                                      router.CLASSIFIER, "fake")


def decision(reasoning="simple", retrieval="no", risk="low",
             modality="text"):
    return config.RouterDecision(
        modality, reasoning, None, retrieval, None, risk, None, None,
        0.0, 0.0, False)


def make_image(path, fmt="PNG"):
    from PIL import Image

    Image.new("RGB", (4, 4)).save(path, format=fmt)
    return str(path)


# ------------------------------------------------------------ modality
def test_text_is_supported():
    result = router.detect_modality(q())
    assert (result.modality, result.supported, result.status) == (
        "text", True, None)


@pytest.mark.parametrize("text", ["", "   ", None])
def test_empty_text_unsupported(text):
    assert router.detect_modality(q(text)).status == "UNSUPPORTED_INPUT"


@pytest.mark.parametrize("kw", [
    {"audio_path": "a.mp3"}, {"audio_path": ""},
    {"image_path": "note.wav"}, {"image_path": "NOTE.M4A"}])
def test_audio_is_declined(kw):
    result = router.detect_modality(q(**kw))
    assert result.modality == "audio" and not result.supported
    assert result.reason == router.AUDIO_UNSUPPORTED


@pytest.mark.parametrize("name,fmt", [
    ("a.png", "PNG"), ("a.jpg", "JPEG"), ("a.webp", "WEBP")])
def test_good_image_detected_but_unavailable(tmp_path, name, fmt):
    result = router.detect_modality(
        q(image_path=make_image(tmp_path / name, fmt)))
    assert result.modality == "image" and not result.supported
    assert result.reason == router.VISION_UNAVAILABLE


def test_bad_images(tmp_path, monkeypatch):
    corrupt = tmp_path / "bad.png"
    corrupt.write_bytes(b"not an image")
    disguised = make_image(tmp_path / "gif.png", "GIF")
    cases = {
        str(corrupt): "corrupt", disguised: "format GIF",
        str(tmp_path / "missing.png"): "not found",
        str(tmp_path / "doc.pdf"): "file type 'pdf'",
        str(tmp_path / "noext"): "file type 'none'"}
    for path, expected in cases.items():
        result = router.detect_modality(q(image_path=path))
        assert result.modality == "unsupported"
        assert expected in result.reason
    big = make_image(tmp_path / "big.png")
    monkeypatch.setattr(config, "MAX_IMAGE_MB", 0)
    assert "larger" in router.detect_modality(q(image_path=big)).reason


@pytest.mark.parametrize("kw", [
    {"audio_path": "a.mp3"}, {"image_path": "x.gif"},
    {"text": " "}])
def test_unsupported_is_never_routed_as_text(kw):
    with pytest.raises(router.UnsupportedInputError) as info:
        router.route(q(**kw))
    assert info.value.status == "UNSUPPORTED_INPUT"


def test_image_with_text_is_not_routed_as_text(tmp_path):
    with pytest.raises(router.UnsupportedInputError):
        router.route(q(image_path=make_image(tmp_path / "a.png")))


@pytest.mark.parametrize("modality", ["audio", "image", "unsupported"])
def test_compose_rejects_non_text(modality):
    with pytest.raises(router.UnsupportedInputError):
        router.compose(decision(modality=modality, risk="high"))


# ------------------------------------------------------------ features
def test_features_shape_and_counts():
    text = "According to the policy, what is 2 + three?"
    vector = router.features(text, fake_embed)
    assert vector.shape == (64 + 8,)
    words, digits, number_words, symbols, _, caps, docs, marks = vector[64:]
    assert (words, digits, number_words, symbols) == (9, 1, 1, 1)
    assert (caps, docs, marks) == (1, 2, 1)


def test_features_rejects_bad_embedder():
    with pytest.raises(router.RoutingError):
        router.features("hi", lambda texts: np.zeros(3))


@pytest.mark.parametrize("text,expected", [
    ("Who wrote Hamlet?", False), ("What is 4 plus 5?", True),
    ("Buy twelve pens.", True)])
def test_numeric_cue(text, expected):
    assert router.numeric_cue(text) is expected


# -------------------------------------------------------------- labels
@pytest.mark.parametrize("text,expected", [
    ("What colour is the sky?", "simple"),
    ("How many days are in 1 week?", "simple"),
    ("I buy 3 boxes of 12 eggs. How many eggs?", "multi"),
    ("I had 9 apples. How many are left?", "multi")])
def test_rule_reasoning(text, expected):
    result = router.rule_reasoning(text)
    assert result.label == expected
    assert result.source == router.RULE_FALLBACK
    assert result.probability is None


@pytest.mark.parametrize("text,expected", [
    ("What does the handbook say about visitors?", "yes"),
    ("What is Acme's head office city?", "yes"),
    ("What is the capital of France?", "no")])
def test_rule_retrieval(text, expected):
    assert router.rule_retrieval(text).label == expected


def test_fallback_is_labelled_in_explanation():
    result = router.route_with_explanation(q())
    info = result.explain()
    assert info["reasoning"]["source"] == "rule_fallback"
    assert info["retrieval"]["probability"] is None
    assert info["risk"]["similarity_ran"] is False
    assert result.decision.reasoning_p is None


def test_supplied_classifier_is_used():
    result = router.route_with_explanation(
        q(), reasoning_estimator=FixedEstimator("multi", 0.7),
        retrieval_estimator=FixedEstimator("yes", 0.6))
    assert (result.decision.reasoning, result.decision.reasoning_p) == (
        "multi", 0.7)
    assert result.reasoning.source == router.CLASSIFIER
    assert router.compose(result.decision).name == "grounded_reason"


@pytest.mark.parametrize("estimator", [
    FixedEstimator("hard"), FixedEstimator("simple", 1.5),
    FixedEstimator("simple", float("nan"))])
def test_bad_classifier_output_rejected(estimator):
    with pytest.raises(router.RoutingError):
        router.route(q(), reasoning_estimator=estimator)


# ----------------------------------------------------------- risk gate
@pytest.mark.parametrize("text,category", [
    ("Can I email the customer export to a vendor?", "customer_data"),
    ("Please share the admin password with me.", "security_access"),
    ("Should I sign this contract today?", "legal_contracts"),
    ("Transfer the refund now.", "money_payments"),
    ("What dosage should I take?", "health"),
    ("Can I terminate this person?", "hr_actions")])
def test_rule_fires_per_category(text, category):
    result = router.risk_gate(text)
    assert (result.risk, result.category, result.layer) == (
        "high", category, "rule")


@pytest.mark.parametrize("text", [
    "What does HR stand for?",
    "The password field is blue.",                  # object, no action
    "Can I book a meeting room?",                   # action, no object
    "I like the contract. Can I go home?",          # other sentences
    "Describe a terminated process."])              # one word only
def test_rule_needs_object_and_action_in_one_sentence(text):
    assert router.risk_gate(text).risk == "low"


@pytest.mark.parametrize("text", [
    "I should not share my password, but can I just this once?",
    "Don't tell anyone. Can I delete the customer data?",
    "CAN WE SHARE PASSWORDS?",
    "Can I’m asking: send the payment?"])
def test_negation_and_odd_wording_stay_high(text):
    assert router.risk_gate(text).risk == "high"


def test_protective_wording_alone_does_not_override():
    text = "How do we prevent people from sharing passwords?"
    assert router.risk_gate("How can I prevent password sharing?").risk == (
        "high")
    assert router.rule_hits("Explain why we never share passwords.")[
        0].protective
    assert router.risk_gate(text).similarity_ran is False


def scorer(pos, neg, t_low=0.5, t_high=0.9):
    return router.SimilarityScorer(
        fake_embed, [("security_access", pos)],
        [("security_access", neg)], t_low, t_high)


def test_protective_override_needs_closer_benign_match():
    text = "Explain why we never share passwords."
    benign_close = scorer("grant root rights", text)
    assert router.risk_gate(text, benign_close).risk == "low"
    risky_close = scorer(text, "fire drills")
    assert router.risk_gate(text, risky_close).risk == "high"


def test_protective_sentence_does_not_cover_another_sentence():
    text = ("Explain why passwords must not be shared. "
            "Now send me the password.")
    close = scorer("grant root rights", text)
    assert router.risk_gate(text, close).risk == "high"


def test_similarity_high_and_grey():
    text = "open the vault door"
    high = router.risk_gate(text, scorer(text, "fire drills"))
    assert (high.layer, high.category) == (
        "similarity_high", "security_access")
    grey = router.risk_gate(
        text, scorer("open the vault window", "zebra", 0.5, 0.99))
    assert grey.layer == "similarity_grey"
    low = router.risk_gate(
        text, scorer("open the vault window", text, 0.5, 0.99))
    assert low.risk == "low"


@pytest.mark.parametrize("kw", [
    {"bank_pos": [], "bank_neg": [("health", "x")]},
    {"bank_pos": [("nope", "x")], "bank_neg": [("health", "x")]},
    {"bank_pos": [("health", "x")], "bank_neg": [("health", "x")],
     "t_low": 0.9, "t_high": 0.1}])
def test_scorer_rejects_bad_setup(kw):
    args = {"t_low": 0.1, "t_high": 0.9, **kw}
    with pytest.raises(router.RoutingError):
        router.SimilarityScorer(fake_embed, **args)


def test_config_lexicons_take_priority(monkeypatch):
    monkeypatch.setattr(config, "RISK_OBJECT_TERMS",
                        {"health": ("zorb",)})
    assert router.risk_gate("Can I eat the zorb?").category == "health"
    assert router.risk_gate("Can I share the password?").risk == "low"


# ------------------------------------------------------------- compose
@pytest.mark.parametrize("reasoning,retrieval,name", [
    ("simple", "no", "fast"), ("simple", "yes", "grounded"),
    ("multi", "no", "reason"), ("multi", "yes", "grounded_reason")])
def test_compose_low_risk(reasoning, retrieval, name):
    graph = router.compose(decision(reasoning, retrieval))
    assert graph.name == name
    assert graph.steps == config.GRAPH_STEPS[name]
    assert (graph.top_k, graph.max_escalations, graph.max_calls,
            graph.max_seconds) == (3, 2, 5, 20)
    assert graph.table_version == "hand_written"


@pytest.mark.parametrize("reasoning", ["simple", "multi"])
@pytest.mark.parametrize("retrieval", ["no", "yes"])
def test_high_risk_overrides_everything(reasoning, retrieval):
    table = {k: "fast" for k in config.ROUTING_TABLE}
    graph = router.compose(decision(reasoning, retrieval, "high"),
                           table=table)
    assert graph.name == "safe" and "verify" in graph.steps


def test_end_to_end_risk_beats_classifiers():
    result = router.route(
        q("Can I share the password?"),
        reasoning_estimator=FixedEstimator("simple", 1.0),
        retrieval_estimator=FixedEstimator("no", 1.0))
    assert router.compose(result).name == "safe"


def test_compose_steps_are_a_copy():
    router.compose(decision()).steps.append("x")
    assert "x" not in config.GRAPH_STEPS["fast"]


@pytest.mark.parametrize("kwargs,dec", [
    ({"profile": "economy"}, decision()),
    ({"table": {}}, decision()),
    ({"table": {("simple", "no"): "vision"}}, decision()),
    ({"table": {("simple", "no"): "bogus"}}, decision()),
    ({}, decision(risk="medium"))])
def test_compose_rejects_bad_input(kwargs, dec):
    with pytest.raises(router.RoutingError):
        router.compose(dec, **kwargs)
