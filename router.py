"""router.py - decides what kind of request this is and what will run.

Beginner note: two main jobs.
  route(query)       -> what KIND of request is this?
  compose(decision)  -> which GRAPH (list of steps) should run?
Neither one calls Gemini, downloads anything or reads any data file.

HONEST STATUS: no classifier has been trained. Until one is supplied,
the reasoning and retrieval labels come from simple hand-written rules
("rule_fallback") and carry NO probability (None). The risk gate's
similarity layer runs only when a caller supplies an embedder, the two
banks and two cutoffs; none of these exist yet.

Source of truth: docs/NeuroRoute_Specification.pdf, sections 4 and 5.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

import numpy as np

import config

Embedder = Callable[[list], Any]   # list of texts -> (n, d) array

# Where a label came from.
RULE_FALLBACK = "rule_fallback"
CLASSIFIER = "classifier"


class RoutingError(ValueError):
    """The router was given something it cannot route."""


class UnsupportedInputError(RoutingError):
    """Audio, a bad image or an empty request. Carries the terminal
    status so the caller can log it. The input is never treated as
    text."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason
        self.status = "UNSUPPORTED_INPUT"


# ===================================================================
# 1. Modality gate (spec 5.1)
# ===================================================================
# The Vision route is a stretch goal and is NOT built. A good image is
# detected and then declined (spec cut order, item 4).
VISION_UNAVAILABLE = "image detected, vision route unavailable in this build"
AUDIO_UNSUPPORTED = "audio is not supported in this build"
_IMAGE_FORMATS = ("PNG", "JPEG", "WEBP")


@dataclass(frozen=True)
class ModalityResult:
    modality: str                  # text | image | audio | unsupported
    supported: bool
    reason: Optional[str] = None   # why it is not supported

    @property
    def status(self) -> Optional[str]:
        return None if self.supported else "UNSUPPORTED_INPUT"


def _extension(path: str) -> str:
    return Path(path).suffix.lower().lstrip(".")


def _check_image(path: str) -> ModalityResult:
    def bad(reason: str, modality: str = "unsupported") -> ModalityResult:
        return ModalityResult(modality, False, reason)

    ext = _extension(path)
    if ext not in config.IMAGE_EXTENSIONS:
        return bad(f"file type '{ext or 'none'}' is not supported")
    file = Path(path)
    if not file.is_file():
        return bad("image file not found")
    if file.stat().st_size > config.MAX_IMAGE_MB * 1024 * 1024:
        return bad(f"image is larger than {config.MAX_IMAGE_MB} MB")
    try:
        from PIL import Image  # imported only when an image arrives

        with Image.open(file) as image:
            real_format = image.format
            image.verify()
    except Exception:  # noqa: BLE001 - any failure means "unusable"
        return bad("image is corrupt or cannot be opened")
    if real_format not in _IMAGE_FORMATS:
        return bad(f"image format {real_format} is not supported")
    return bad(VISION_UNAVAILABLE, "image")


def detect_modality(query: config.Query) -> ModalityResult:
    """Classify the input. Any attached file takes priority over the
    text, so a file can never be silently ignored."""
    if query.audio_path is not None:
        return ModalityResult("audio", False, AUDIO_UNSUPPORTED)
    if query.image_path is not None:
        if _extension(query.image_path) in config.AUDIO_EXTENSIONS:
            return ModalityResult("audio", False, AUDIO_UNSUPPORTED)
        return _check_image(query.image_path)
    if not isinstance(query.text, str) or not query.text.strip():
        return ModalityResult("unsupported", False, "empty question")
    return ModalityResult("text", True)


# ===================================================================
# 2. Text helpers
# ===================================================================
def _term_pattern(term: str) -> re.Pattern:
    """Whole-word match that also accepts simple endings, so "password"
    matches "passwords" and "share" matches "sharing"."""
    words = term.lower().split()
    parts = [re.escape(w) for w in words[:-1]]
    last = words[-1]
    if len(words) == 1 and last.endswith("e") and len(last) > 2:
        parts.append(re.escape(last[:-1]) + r"(?:e|es|ed|ing)")
    else:
        parts.append(re.escape(last) + r"(?:s|es|ed|ing)?")
    return re.compile(r"\b" + r"\s+".join(parts) + r"\b")


def _find(terms: Sequence[str], text: str) -> list[tuple[str, int, int]]:
    hits = []
    for term in terms:
        for match in _term_pattern(term).finditer(text):
            hits.append((term, match.start(), match.end()))
    return hits


def _normalise(text: str) -> str:
    return " ".join(text.replace("’", "'").lower().split())


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|[\r\n]+", text)
    return [p.strip() for p in parts if p.strip()]


_NUMBER = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")
_NUMBER_WORDS = (
    "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "twenty", "thirty", "fifty", "hundred",
    "thousand", "half", "twice", "double")
_MATH_SYMBOL = re.compile(r"[+*/=%×÷]|(?<=\d)\s*-\s*(?=\d)")
_MULTI_CUES = (
    "total", "altogether", "remain", "remaining", "left", "difference",
    "then", "after", "average", "in all", "combined", "how much more")
_DOCUMENT_CUES = ("policy", "handbook", "according to")  # spec 5.3
# Extra cues used ONLY by the fallback rules, not by the features.
_FALLBACK_COMPANY_CUES = ("acme", "acmeflow", "our company")


def count_features(text: str) -> np.ndarray:
    """The 8 counts of spec 5.3, in the spec's order."""
    low = _normalise(text)
    tokens = text.split()
    return np.array([
        len(tokens),
        sum(ch.isdigit() for ch in text),
        len(_find(_NUMBER_WORDS, low)),
        len(_MATH_SYMBOL.findall(text)),
        len(_find(_MULTI_CUES, low)),
        sum(t[:1].isupper() for t in tokens),
        len(_find(_DOCUMENT_CUES, low)),
        text.count("?"),
    ], dtype=float)


def features(text: str, embed: Embedder) -> np.ndarray:
    """Embedding (384 numbers with MiniLM) followed by the 8 counts.
    The embedder is passed in; this file never loads a model."""
    vector = np.asarray(embed([text]), dtype=float)
    if vector.ndim != 2 or vector.shape[0] != 1:
        raise RoutingError("embedder must return one row per text")
    return np.concatenate([vector[0], count_features(text)])


def _quantity_count(low: str) -> int:
    return len(_NUMBER.findall(low)) + len(_find(_NUMBER_WORDS, low))


def numeric_cue(text: str) -> bool:
    """True if the calculator is likely to be needed."""
    return _quantity_count(_normalise(text)) > 0 or bool(
        _MATH_SYMBOL.search(text))


# ===================================================================
# 3. Reasoning and retrieval labels
# ===================================================================
@dataclass(frozen=True)
class LabelPrediction:
    label: str
    probability: Optional[float]   # None: no classifier produced it
    source: str                    # RULE_FALLBACK or CLASSIFIER
    reason: str


class Estimator(Protocol):
    """What a future trained classifier must provide."""

    def predict(self, text: str) -> LabelPrediction: ...


def rule_reasoning(text: str) -> LabelPrediction:
    """Fallback only: multi-step if several quantities appear, or one
    quantity together with a multi-step word."""
    low = _normalise(text)
    quantities = _quantity_count(low)
    cues = sorted({term for term, _, _ in _find(_MULTI_CUES, low)})
    multi = quantities >= 2 or (quantities >= 1 and bool(cues))
    reason = f"{quantities} quantities; multi-step words: {cues or 'none'}"
    return LabelPrediction("multi" if multi else "simple", None,
                           RULE_FALLBACK, reason)


def rule_retrieval(text: str) -> LabelPrediction:
    """Fallback only: retrieval if the question names a document or
    the company."""
    low = _normalise(text)
    cues = sorted({t for t, _, _ in _find(
        _DOCUMENT_CUES + _FALLBACK_COMPANY_CUES, low)})
    return LabelPrediction("yes" if cues else "no", None, RULE_FALLBACK,
                           f"document or company words: {cues or 'none'}")


def _predict(estimator: Optional[Estimator], fallback: Callable,
             text: str, allowed: tuple) -> LabelPrediction:
    result = fallback(text) if estimator is None else estimator.predict(text)
    if result.label not in allowed:
        raise RoutingError(f"estimator returned label '{result.label}'")
    p = result.probability
    if p is not None and not 0.0 <= p <= 1.0:
        raise RoutingError(f"estimator returned probability {p}")
    return result


# ===================================================================
# 4. Risk gate (spec 5.4). Independent of the two labels above.
# ===================================================================
# The word lists live in config.py (spec 5.4).
def _lexicons() -> tuple[Mapping, Sequence, Sequence]:
    return (config.RISK_OBJECT_TERMS, config.RISK_ACTION_CUES,
            config.RISK_PROTECTIVE_CUES)


@dataclass(frozen=True)
class RuleHit:
    category: str
    object_term: str
    action_cue: str
    protective: bool   # a protective cue is in the same sentence


def rule_hits(text: str) -> list[RuleHit]:
    """A sensitive object AND a separate action cue in one sentence."""
    objects, actions, protective = _lexicons()
    hits = []
    for sentence in sentences(text):
        low = _normalise(sentence)
        cues = _find(actions, low)
        guarded = bool(_find(protective, low))
        for category in config.RISK_CATEGORIES:
            for term, start, end in _find(objects.get(category, ()), low):
                # The same word cannot be both object and action.
                other = [c for c, s, e in cues if e <= start or s >= end]
                if other:
                    hits.append(RuleHit(category, term, other[0], guarded))
                    break
    return hits


def _unit_rows(matrix: Any) -> np.ndarray:
    array = np.asarray(matrix, dtype=float)
    if array.ndim != 2:
        raise RoutingError("embedder must return a 2-D array")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return array / np.where(norms == 0.0, 1.0, norms)


class SimilarityScorer:
    """Cosine similarity to the positive and benign banks.

    Every input is passed in by the caller: the embedder, the banks as
    (category, text) pairs and the two cutoffs. No defaults exist,
    because the cutoffs come from tuning that has not happened."""

    def __init__(self, embed: Embedder,
                 bank_pos: Sequence[tuple[str, str]],
                 bank_neg: Sequence[tuple[str, str]],
                 t_low: float, t_high: float):
        if not bank_pos or not bank_neg:
            raise RoutingError("both risk banks must be non-empty")
        if not t_low <= t_high:
            raise RoutingError("t_low must not exceed t_high")
        unknown = {c for c, _ in bank_pos} - set(config.RISK_CATEGORIES)
        if unknown:
            raise RoutingError(f"unknown risk categories: {sorted(unknown)}")
        self._embed = embed
        self.t_low, self.t_high = t_low, t_high
        self._categories = [c for c, _ in bank_pos]
        self._pos = _unit_rows(embed([t for _, t in bank_pos]))
        self._neg = _unit_rows(embed([t for _, t in bank_neg]))

    def score(self, text: str) -> tuple[float, str, float]:
        """Return (s_pos, category of the best positive, s_neg)."""
        vector = _unit_rows(self._embed([text]))[0]
        pos = self._pos @ vector
        best = int(np.argmax(pos))
        return (float(pos[best]), self._categories[best],
                float(np.max(self._neg @ vector)))


@dataclass(frozen=True)
class RiskResult:
    risk: str                          # high | low
    category: Optional[str]
    layer: Optional[str]    # rule | similarity_high | similarity_grey
    s_pos: float                       # 0.0 when similarity did not run
    s_neg: float
    similarity_ran: bool
    hits: tuple = field(default_factory=tuple)
    reason: str = ""


def risk_gate(text: str,
              similarity: Optional[SimilarityScorer] = None) -> RiskResult:
    """Spec 5.4 decision. Without a scorer, s_pos = s_neg = 0, so a
    protective cue cannot override a rule hit (the cautious choice)."""
    s_pos = s_neg = 0.0
    nearest: Optional[str] = None
    if similarity is not None:
        s_pos, nearest, s_neg = similarity.score(text)
    ran = similarity is not None
    hits = tuple(rule_hits(text))

    def result(risk: str, category: Optional[str], layer: Optional[str],
               reason: str) -> RiskResult:
        return RiskResult(risk, category, layer, s_pos, s_neg, ran,
                          hits, reason)

    for hit in hits:
        if not (hit.protective and s_neg > s_pos):
            return result(
                "high", hit.category, "rule",
                f"'{hit.object_term}' with '{hit.action_cue}' in one "
                "sentence")
    if similarity is not None:
        if s_pos >= similarity.t_high:
            return result("high", nearest, "similarity_high",
                          "very close to a risky example")
        if similarity.t_low <= s_pos and s_pos >= s_neg:
            return result("high", nearest, "similarity_grey",
                          "grey zone, closer to risky than to benign")
    if hits:
        return result("low", None, None,
                      "rule fired but protective wording and benign "
                      "similarity overrode it")
    note = "" if ran else "; similarity layer not run"
    return result("low", None, None, "no rule fired" + note)


# ===================================================================
# 5. route and compose
# ===================================================================
@dataclass(frozen=True)
class RoutingResult:
    decision: config.RouterDecision
    reasoning: LabelPrediction
    retrieval: LabelPrediction
    risk: RiskResult

    def explain(self) -> dict[str, Any]:
        """Plain data for the trace and the app."""
        d = self.decision
        return {
            "modality": d.modality,
            "reasoning": {"label": self.reasoning.label,
                          "probability": self.reasoning.probability,
                          "source": self.reasoning.source,
                          "reason": self.reasoning.reason},
            "retrieval": {"label": self.retrieval.label,
                          "probability": self.retrieval.probability,
                          "source": self.retrieval.source,
                          "reason": self.retrieval.reason},
            "risk": {"label": self.risk.risk,
                     "category": self.risk.category,
                     "layer": self.risk.layer,
                     "s_pos": self.risk.s_pos, "s_neg": self.risk.s_neg,
                     "similarity_ran": self.risk.similarity_ran,
                     "reason": self.risk.reason},
            "numeric_cue": d.numeric_cue,
        }


def route_with_explanation(
        query: config.Query,
        reasoning_estimator: Optional[Estimator] = None,
        retrieval_estimator: Optional[Estimator] = None,
        similarity: Optional[SimilarityScorer] = None) -> RoutingResult:
    """Label a TEXT request. Raises UnsupportedInputError otherwise."""
    modality = detect_modality(query)
    if not modality.supported:
        raise UnsupportedInputError(modality.reason or "unsupported input")
    text = query.text.strip()
    reasoning = _predict(reasoning_estimator, rule_reasoning, text,
                         config.LABEL_REASONING)
    retrieval = _predict(retrieval_estimator, rule_retrieval, text,
                         config.LABEL_RETRIEVAL)
    risk = risk_gate(text, similarity)
    decision = config.RouterDecision(
        modality=modality.modality,
        reasoning=reasoning.label, reasoning_p=reasoning.probability,
        retrieval=retrieval.label, retrieval_p=retrieval.probability,
        risk=risk.risk, risk_category=risk.category,
        risk_layer=risk.layer, s_pos=risk.s_pos, s_neg=risk.s_neg,
        numeric_cue=numeric_cue(text))
    return RoutingResult(decision, reasoning, retrieval, risk)


def route(query: config.Query, **kwargs: Any) -> config.RouterDecision:
    """The decision only (spec 10.3). See route_with_explanation."""
    return route_with_explanation(query, **kwargs).decision


def compose(decision: config.RouterDecision,
            profile: str = config.DEFAULT_PROFILE,
            table: Optional[Mapping] = None) -> config.Graph:
    """Build the graph (spec 4.1). High risk ALWAYS gives Safe, whatever
    the labels or the routing table say."""
    if decision.modality != "text":
        raise UnsupportedInputError(
            f"cannot compose a graph for modality '{decision.modality}'")
    if profile not in config.PROFILES:
        raise RoutingError(f"unknown profile '{profile}'")
    chosen = config.ROUTING_TABLE if table is None else table
    if decision.risk == "high":
        name = "safe"
    elif decision.risk == "low":
        key = (decision.reasoning, decision.retrieval)
        if key not in chosen:
            raise RoutingError(f"no route for labels {key}")
        name = chosen[key]
        if name not in config.GRAPH_STEPS or name == "vision":
            raise RoutingError(f"routing table names bad graph '{name}'")
    else:
        raise RoutingError(f"unknown risk label '{decision.risk}'")
    limits = config.PROFILES[profile]
    version = ("hand_written" if chosen == config.ROUTING_TABLE
               else "custom")
    return config.Graph(
        name=name, steps=list(config.GRAPH_STEPS[name]),
        top_k=limits["top_k"],
        max_escalations=limits["max_escalations"],
        max_calls=limits["max_calls"],
        max_seconds=limits["max_seconds"], table_version=version)
