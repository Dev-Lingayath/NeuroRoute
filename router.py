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

import hashlib
import json
import math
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


def usable_image(query: config.Query) -> bool:
    """True when the attached file passed every image check, so an image
    reader may be given it. Audio always wins and is always declined."""
    if query.audio_path is not None or query.image_path is None:
        return False
    found = detect_modality(query)
    return found.modality == "image" and found.reason == VISION_UNAVAILABLE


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


FEATURE_NAMES = ("words", "digits", "number_words", "math_symbols",
                 "multi_step_words", "capitalised_words",
                 "document_words", "question_marks")
# What each count is for, and whether the fallback rules read it. The
# counts are the inputs a future trained estimator would use (with the
# embedding); the rules below read only some of them.
FEATURE_DOC = {
    "words": ("Length of the request.", False),
    "digits": ("Digit characters: numbers, dates, ids.", False),
    "number_words": ("Spelled-out quantities such as 'twelve'; counted "
                     "with the digit runs as quantities.", True),
    "math_symbols": ("+ - * / = % between numbers.", False),
    "multi_step_words": ("Words like 'total' or 'remaining' that suggest "
                         "a second step after a quantity.", True),
    "capitalised_words": ("Names and titles; a weak sign of a specific "
                          "entity.", False),
    "document_words": ("'policy', 'handbook', 'according to': a "
                       "document is named.", True),
    "question_marks": ("How many questions are asked.", False)}


def count_features(text: str) -> np.ndarray:
    """The 8 counts of spec 5.3, in the spec's order. Anything that is
    not text counts as an empty request."""
    text = text if isinstance(text, str) else ""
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
    # True when only a weak cue was seen, so the label is a default that
    # the wording did not settle. Not a probability and not calibrated.
    uncertain: bool = False
    cues: tuple = ()               # the words that decided or hinted


class Estimator(Protocol):
    """What a future trained classifier must provide."""

    def predict(self, text: str) -> LabelPrediction: ...


_YEAR = re.compile(r"\b(?:19|20)\d\d\b")
_REFERENCE = re.compile(
    r"\b(?:section|clause|article|chapter|page|table|figure|item|step|"
    r"rule|annex|appendix|version|v)s?\s*\d+(?:\.\d+)*", re.IGNORECASE)
_SEQUENCE = re.compile(r"\bfirst\b.{1,120}\bthen\b")


def _quantities(text: str) -> int:
    """Quantities that could be arithmetic: numbers and number words,
    leaving out years and reference numbers ('section 4.2')."""
    low = _normalise(text)
    low = _REFERENCE.sub(" ", _YEAR.sub(" ", low))
    return _quantity_count(low)


def _cue_terms(terms, low: str) -> list:
    return sorted({term for term, _, _ in _find(terms, low)})


def rule_reasoning(text: str) -> LabelPrediction:
    """Fallback only. Multi-step if several quantities appear, or one
    quantity together with a multi-step word, or an explicit analytic
    phrase ('step by step', 'break it into', 'analyse'). Wording that
    often but not always means reasoning ('compare', 'differences
    between', two questions in one) leaves the label at simple and marks
    it uncertain. Years and reference numbers are not quantities."""
    text = text if isinstance(text, str) else ""
    text = text[:config.MAX_ESTIMATE_CHARS]
    low = _normalise(text)
    quantities = _quantities(text)
    cues = _cue_terms(_MULTI_CUES, low)
    strong = _cue_terms(config.REASONING_STRONG_CUES, low)
    weak = _cue_terms(config.REASONING_WEAK_CUES, low)
    if text.count("?") >= 2:
        weak.append("more than one question")
    if _SEQUENCE.search(low):
        weak.append("first ... then")
    arithmetic = quantities >= 2 or (quantities >= 1 and bool(cues))
    multi = arithmetic or bool(strong)
    reason = f"{quantities} quantities; multi-step words: {cues or 'none'}"
    if strong:
        reason += f"; analytic phrases: {strong}"
    uncertain = not multi and bool(weak)
    if uncertain:
        reason += (f"; weak reasoning cues {weak} were not enough to "
                   "choose multi-step")
    return LabelPrediction("multi" if multi else "simple", None,
                           RULE_FALLBACK, reason, uncertain,
                           tuple(strong or (weak if uncertain else ())))


def rule_retrieval(text: str) -> LabelPrediction:
    """Fallback only. Yes if the question names a document or the
    company, or a specific handbook matter ('casual leave', 'travel
    advance'). A general organisation or topic word ('employee',
    'vendor') does NOT change the label: it stays no, marked uncertain,
    and the cues are shown. No cue at all gives no."""
    text = text if isinstance(text, str) else ""
    low = _normalise(text[:config.MAX_ESTIMATE_CHARS])
    strong = _cue_terms(_DOCUMENT_CUES + _FALLBACK_COMPANY_CUES
                        + config.RETRIEVAL_STRONG_CUES
                        + config.RETRIEVAL_HANDBOOK_TERMS, low)
    if strong:
        return LabelPrediction(
            "yes", None, RULE_FALLBACK,
            f"document or company words: {strong}", False, tuple(strong))
    weak = _cue_terms(config.RETRIEVAL_ORG_CUES
                      + config.RETRIEVAL_TOPIC_CUES, low)
    if weak:
        return LabelPrediction(
            "no", None, RULE_FALLBACK,
            f"no document is named, but organisation or handbook-topic "
            f"words appear: {weak}; the label stays no and is uncertain",
            True, tuple(weak))
    return LabelPrediction("no", None, RULE_FALLBACK,
                           "document or company words: none")


def _predict(estimator: Optional[Estimator], fallback: Callable,
             text: str, allowed: tuple) -> LabelPrediction:
    result = fallback(text) if estimator is None else estimator.predict(text)
    if result.label not in allowed:
        raise RoutingError(f"estimator returned label '{result.label}'")
    p = result.probability
    if p is not None and not 0.0 <= p <= 1.0:
        raise RoutingError(f"estimator returned probability {p}")
    return result


# ------------------------------------------------------------------
# 3b. The complexity estimate: one explainable result. It is separate
#     from risk (section 4) and is read only for the reasoning and
#     retrieval labels; compose_dynamic checks risk FIRST, so no
#     complexity result can lower a high-risk decision.
# ------------------------------------------------------------------
COMPLEXITY_LEVELS = ("direct", "reasoning", "grounded",
                     "grounded_reasoning", "calculation")


@dataclass(frozen=True)
class ComplexityEstimate:
    level: str                       # one of COMPLEXITY_LEVELS
    reasoning: LabelPrediction
    retrieval: LabelPrediction
    tool: bool                       # the whole request is arithmetic
    numeric: bool                    # a quantity is present
    features: dict                   # name -> count
    uncertain: tuple                 # which labels the wording left open
    truncated: bool = False
    status: str = config.COMPLEXITY_STATUS

    def explain(self) -> dict:
        """Plain data for the trace and the screen: no request text."""
        return {
            "level": self.level, "status": self.status,
            "reasoning": {"label": self.reasoning.label,
                          "uncertain": self.reasoning.uncertain,
                          "cues": list(self.reasoning.cues)},
            "retrieval": {"label": self.retrieval.label,
                          "uncertain": self.retrieval.uncertain,
                          "cues": list(self.retrieval.cues)},
            "calculation_tool": self.tool, "quantity_present": self.numeric,
            "uncertain": list(self.uncertain),
            "features": dict(self.features),
            "truncated": self.truncated,
            "calibrated_confidence": "NOT MEASURED",
            "accuracy": "NOT MEASURED"}


def estimate_complexity(
        text: str, reasoning_estimator: Optional[Estimator] = None,
        retrieval_estimator: Optional[Estimator] = None
) -> ComplexityEstimate:
    """Reasoning, retrieval and calculation needs of one request, with
    the cues behind them. Deterministic, never raises on odd text, and
    makes no claim of accuracy or calibrated confidence."""
    text = text if isinstance(text, str) else ""
    cut = len(text) > config.MAX_ESTIMATE_CHARS
    text = text[:config.MAX_ESTIMATE_CHARS]
    reasoning = _predict(reasoning_estimator, rule_reasoning, text,
                         config.LABEL_REASONING)
    retrieval = _predict(retrieval_estimator, rule_retrieval, text,
                         config.LABEL_RETRIEVAL)
    tool = retrieval.label == "no" and extract_arithmetic(text) is not None
    if tool:
        level = "calculation"
    elif retrieval.label == "yes":
        level = ("grounded_reasoning" if reasoning.label == "multi"
                 else "grounded")
    else:
        level = "reasoning" if reasoning.label == "multi" else "direct"
    counts = count_features(text)
    return ComplexityEstimate(
        level, reasoning, retrieval, tool, numeric_cue(text),
        {name: int(value) for name, value in zip(FEATURE_NAMES, counts)},
        tuple(n for n, p in (("reasoning", reasoning),
                             ("retrieval", retrieval)) if p.uncertain),
        cut,
        config.CLASSIFIER_STATUS
        if CLASSIFIER in (reasoning.source, retrieval.source)
        else config.COMPLEXITY_STATUS)


# ------------------------------------------------------------------
# 3c. Training is REFUSED unless the splits pass the review-status gate.
#     Nothing here trains, tunes or calibrates a model.
# ------------------------------------------------------------------
class TrainingRefused(RoutingError):
    """Training was asked for without what it needs."""


def _gate_problem(row: Any, split: str) -> Optional[str]:
    if not isinstance(row, dict):
        return "has rows that are not records"
    source = row.get("source")
    wanted = config.required_review_status(source, split) \
        if isinstance(source, str) else None
    if wanted is None or row.get("review_status") != wanted:
        return ("has items that are not approved (public dataset rows "
                "excepted)")
    if row.get("split") != split:
        return "has items that belong to another split"
    return None


def _matches_manifest(path: Path, split: str, manifest: Any) -> bool:
    try:
        wanted = json.loads(Path(manifest).read_text(encoding="utf-8"))
        wanted = wanted["files"][split]["sha256"]
        data = path.read_bytes().replace(b"\r\n", b"\n")
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return hashlib.sha256(data).hexdigest() == wanted


def training_blockers(files: Optional[Mapping] = None,
                      manifest: Any = None) -> list:
    """Why a complexity estimator cannot be trained now. An empty list
    means every item has the review status its source requires
    (config.required_review_status) and, for the project's own splits,
    that the files are unchanged since data_prep built them. It does not
    mean the labels are right: most are guesses from the source.

    The project's split files are always checked against the project's
    manifest, however they are passed in. The manifest argument applies
    to other files only."""
    files = config.SPLIT_FILES if files is None else files
    own = {Path(p).resolve() for p in config.SPLIT_FILES.values()}
    blockers = []
    for name in ("train", "tune", "calib"):
        path = Path(files.get(name, ""))
        if not path.is_file():
            blockers.append(f"the {name} split does not exist "
                            f"({path.name})")
            continue
        try:
            rows = [json.loads(line) for line in
                    path.read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        except (OSError, ValueError):
            blockers.append(f"the {name} split cannot be read")
            continue
        if not rows:
            blockers.append(f"the {name} split is empty")
            continue
        found = sorted({p for p in (_gate_problem(r, name) for r in rows)
                        if p})
        blockers += [f"the {name} split {p}" for p in found]
        wanted = (config.SPLITS_MANIFEST_PATH if path.resolve() in own
                  else manifest)
        if wanted is not None and \
                not _matches_manifest(path, name, wanted):
            blockers.append(f"the {name} split does not match "
                            "splits_manifest.json")
    return blockers


def require_training_data(files: Optional[Mapping] = None,
                          manifest: Any = None) -> None:
    blockers = training_blockers(files, manifest)
    if blockers:
        raise TrainingRefused("; ".join(blockers))


class EmbeddingEstimator:
    """Adapter: a model fitted elsewhere on APPROVED data, used through
    the Estimator protocol. It reports the model's raw probability, which
    is not calibrated, and never marks a label uncertain on its own."""

    def __init__(self, model: Any, embed: Embedder, labels: tuple):
        self._model, self._embed, self._labels = model, embed, tuple(labels)

    def predict(self, text: str) -> LabelPrediction:
        row = features(text, self._embed).reshape(1, -1)
        probabilities = np.asarray(self._model.predict_proba(row))[0]
        best = int(np.argmax(probabilities))
        return LabelPrediction(
            self._labels[best], float(probabilities[best]), CLASSIFIER,
            "fitted classifier; probability is raw, not calibrated")


# ------------------------------------------------------------------
# 3d. Fitting the two estimators (spec 5.3). TRAIN SPLIT ONLY. Nothing
#     here is saved to disk. Routing stays on the keyword rules unless a
#     caller passes an estimator in (app.py does, when switched on).
# ------------------------------------------------------------------
ESTIMATOR_LABELS = {"reasoning": config.LABEL_REASONING,
                    "retrieval": config.LABEL_RETRIEVAL}
# Fixed before any evaluation, so nothing is chosen by looking at tune.
ESTIMATOR_C = 1.0
ESTIMATOR_MAX_ITER = 2000


def fit_estimator(rows: Sequence[Mapping], which: str,
                  embed: Embedder) -> EmbeddingEstimator:
    """Logistic regression on the embedding and the 8 counts, after
    scaling each column. Refuses anything but train-split records."""
    if which not in ESTIMATOR_LABELS:
        raise TrainingRefused(f"unknown estimator '{which}'")
    if any(r.get("split") != "train" for r in rows):
        raise TrainingRefused("only the train split may be fitted")
    labels = [r.get(f"label_{which}") for r in rows]
    if set(labels) != set(ESTIMATOR_LABELS[which]):
        raise TrainingRefused(
            f"{which} training needs both labels and no others")
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    texts = [r["text"] for r in rows]
    matrix = np.hstack([np.asarray(embed(texts), dtype=float),
                        np.vstack([count_features(t) for t in texts])])
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=ESTIMATOR_C, max_iter=ESTIMATOR_MAX_ITER,
        random_state=config.SEED))
    model.fit(matrix, labels)
    # classes_ is in alphabetical order, not in config's order.
    fitted = EmbeddingEstimator(model, embed,
                                tuple(str(c) for c in model.classes_))
    # Part of the calibration fingerprint: records made with another
    # training set or setting must not be reused.
    data = json.dumps(list(zip(texts, labels))).encode("utf-8")
    fitted.provenance = {
        "name": "EmbeddingEstimator", "label": which,
        "embedding": config.EMBEDDING_MODEL_NAME,
        "training_sha256": hashlib.sha256(data).hexdigest(),
        "C": ESTIMATOR_C, "seed": config.SEED}
    return fitted


def training_records() -> list:
    """The train split, after the whole review gate has passed."""
    require_training_data()
    path = Path(config.SPLIT_FILES["train"])
    return [json.loads(line) for line in
            path.read_text(encoding="utf-8").splitlines() if line.strip()]


def train_estimators(embed: Embedder) -> dict:
    rows = training_records()
    return {w: fit_estimator(rows, w, embed) for w in ESTIMATOR_LABELS}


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


_POSSESSIVE = re.compile(r"(?<=\w)'s\b|(?<=\w)s'(?!\w)")
_BEFORE_ADJECTIVE = re.compile(r"(?:\b(?:an?|the|any|all|each)|\d) $")


def _describes(text: str, cue: tuple) -> bool:
    """"5 approved hours" or "an approved budget" describes something; it
    does not ask for an approval."""
    term, start, end = cue
    return (term == "approve" and text[start:end] == "approved"
            and bool(_BEFORE_ADJECTIVE.search(text[:start])))


def rule_hits(text: str) -> list[RuleHit]:
    """A sensitive object AND a separate action cue in one sentence."""
    objects, actions, protective = _lexicons()
    hits = []
    for sentence in sentences(text):
        # "the customer's records" must match "customer record"
        low = _POSSESSIVE.sub("", _normalise(sentence))
        cues = [c for c in _find(actions, low) if not _describes(low, c)]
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


# ------------------------------------------------------------------
# 4a. Building the similarity layer. OFF unless explicitly configured.
#     It can only ADD a high-risk decision; with rules_floor (below) it
#     can never remove one. Nothing here supplies a default cutoff.
# ------------------------------------------------------------------
SIM_DISABLED, SIM_ENABLED, SIM_UNAVAILABLE = (
    "disabled", "enabled", "unavailable")


@dataclass(frozen=True)
class SimilarityStatus:
    state: str                         # disabled | enabled | unavailable
    reason: str
    scorer: Optional["SimilarityScorer"] = None
    t_low: Optional[float] = None
    t_high: Optional[float] = None
    n_pos: int = 0
    n_neg: int = 0
    skipped_unapproved: int = 0

    @property
    def label(self) -> str:
        if self.state == SIM_ENABLED:
            return (f"enabled with supplied cutoffs {self.t_low} / "
                    f"{self.t_high}; NOT calibrated or validated")
        if self.state == SIM_UNAVAILABLE:
            return f"unavailable ({self.reason}); rules only"
        return "off (disabled by default); rules only"


def load_approved_bank(path: Any) -> tuple[list, int]:
    """([(category, text)] of items marked approved, count skipped). An
    item that is not approved is counted and dropped unread: its text is
    never embedded or kept."""
    items, skipped = [], 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("review_status") != "approved":
                skipped += 1
                continue
            items.append((row["category"], row["text"]))
    return items, skipped


def approved_banks() -> tuple[list, int, list]:
    """(approved risky examples, unapproved risky count, approved benign
    examples). Unapproved text is never returned."""
    positive, drafts = load_approved_bank(config.SIMILARITY_BANK_POS)
    benign, _ = load_approved_bank(config.SIMILARITY_BANK_NEG)
    return positive, drafts, benign


def _cutoff(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) and -1.0 <= number <= 1.0 \
        else None


def build_similarity(embed_factory: Optional[Callable[[], Any]], *,
                     enabled: bool = False, t_low: Any = None,
                     t_high: Any = None, pos_path: Any = None,
                     neg_path: Any = None) -> SimilarityStatus:
    """Never raises. Every missing or bad input gives an explicit
    unavailable state; nothing is guessed. The embedder is loaded last,
    so a layer that is off or unavailable loads no model."""
    if enabled is not True:
        return SimilarityStatus(SIM_DISABLED, "not enabled")
    low, high = _cutoff(t_low), _cutoff(t_high)
    if t_low is None or t_high is None:
        return SimilarityStatus(SIM_UNAVAILABLE, "cutoffs were not supplied")
    if low is None or high is None or low > high:
        return SimilarityStatus(
            SIM_UNAVAILABLE, "cutoffs are invalid (need numbers from -1 "
            "to 1 with the low one not above the high one)")
    try:
        pos, skipped_pos = load_approved_bank(
            pos_path if pos_path is not None else config.SIMILARITY_BANK_POS)
        neg, skipped_neg = load_approved_bank(
            neg_path if neg_path is not None else config.SIMILARITY_BANK_NEG)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return SimilarityStatus(
            SIM_UNAVAILABLE, f"a risk bank could not be read "
            f"({type(exc).__name__})")
    skipped = skipped_pos + skipped_neg
    if not pos or not neg:
        which = "positive" if not pos else "benign"
        return SimilarityStatus(
            SIM_UNAVAILABLE, f"the {which} bank has no approved items "
            f"({skipped} unapproved items were not used)",
            skipped_unapproved=skipped)
    if embed_factory is None:
        return SimilarityStatus(SIM_UNAVAILABLE, "no embedding model was "
                                "supplied", skipped_unapproved=skipped)
    try:
        scorer = SimilarityScorer(embed_factory(), pos, neg, low, high)
    except Exception as exc:  # noqa: BLE001 - say what, not the message
        return SimilarityStatus(
            SIM_UNAVAILABLE, f"the scorer could not start "
            f"({type(exc).__name__})", skipped_unapproved=skipped)
    return SimilarityStatus(SIM_ENABLED, "enabled with supplied cutoffs",
                            scorer, low, high, len(pos), len(neg), skipped)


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
    # Set when the scorer failed while scoring: the rules alone decided.
    similarity_error: Optional[str] = None


def risk_gate(text: str,
              similarity: Optional[SimilarityScorer] = None, *,
              rules_floor: bool = False) -> RiskResult:
    """Spec 5.4 decision. Without a scorer, s_pos = s_neg = 0, so a
    protective cue cannot override a rule hit (the cautious choice).
    A scorer that fails while scoring is dropped and the rules decide.
    With rules_floor, similarity can only ADD a high-risk decision: a
    rule hit stays high even when protective wording and a closer benign
    example would have overridden it. The live paths use it."""
    s_pos = s_neg = 0.0
    nearest: Optional[str] = None
    error: Optional[str] = None
    if similarity is not None:
        try:
            s_pos, nearest, s_neg = similarity.score(text)
        except Exception as exc:  # noqa: BLE001 - rules alone decide
            error = type(exc).__name__
            similarity, s_pos, s_neg, nearest = None, 0.0, 0.0, None
    ran = similarity is not None
    hits = tuple(rule_hits(text))

    def result(risk: str, category: Optional[str], layer: Optional[str],
               reason: str) -> RiskResult:
        if error:
            reason += f"; similarity failed ({error}), rules only"
        return RiskResult(risk, category, layer, s_pos, s_neg, ran,
                          hits, reason, error)

    for hit in hits:
        overridden = hit.protective and s_neg > s_pos
        if rules_floor or not overridden:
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
    complexity: Optional[ComplexityEstimate] = None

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
                     "similarity_error": self.risk.similarity_error,
                     "reason": self.risk.reason},
            "numeric_cue": d.numeric_cue,
            "complexity": (self.complexity.explain()
                           if self.complexity is not None else None),
        }


def route_with_explanation(
        query: config.Query,
        reasoning_estimator: Optional[Estimator] = None,
        retrieval_estimator: Optional[Estimator] = None,
        similarity: Optional[SimilarityScorer] = None,
        rules_floor: bool = False) -> RoutingResult:
    """Label a TEXT request. Raises UnsupportedInputError otherwise."""
    modality = detect_modality(query)
    if not modality.supported:
        raise UnsupportedInputError(modality.reason or "unsupported input")
    text = query.text.strip()
    complexity = estimate_complexity(text, reasoning_estimator,
                                     retrieval_estimator)
    reasoning, retrieval = complexity.reasoning, complexity.retrieval
    risk = risk_gate(text, similarity, rules_floor=rules_floor)
    decision = config.RouterDecision(
        modality=modality.modality,
        reasoning=reasoning.label, reasoning_p=reasoning.probability,
        retrieval=retrieval.label, retrieval_p=retrieval.probability,
        risk=risk.risk, risk_category=risk.category,
        risk_layer=risk.layer, s_pos=risk.s_pos, s_neg=risk.s_neg,
        numeric_cue=numeric_cue(text))
    return RoutingResult(decision, reasoning, retrieval, risk, complexity)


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
        nodes=build_nodes(config.GRAPH_STEPS[name]),
        top_k=limits["top_k"],
        max_escalations=limits["max_escalations"],
        max_calls=limits["max_calls"],
        max_seconds=limits["max_seconds"], table_version=version)


# ===================================================================
# 6. Dynamic graph composition
#    compose() above picks one of five fixed presets. compose_dynamic()
#    builds the node list for THIS request, checks it (validate_graph)
#    and orders it by its dependencies. For a request that needs no tool
#    the result is the same node list as the matching preset, so the
#    presets stay valid. A request that is only an arithmetic expression
#    gets a graph no preset has: the calculator is a tool node and no
#    model, search or verifier runs. High risk always gets the Safe
#    nodes. HONEST STATUS: the choices are keyword rules, not learned.
# ===================================================================
class GraphError(RoutingError):
    """A node list that cannot be run: unknown kind, missing
    dependency, cycle, too many steps or calls, or a missing safety
    node."""


# What a high-risk graph must contain (spec 4.1: high risk is Safe).
SAFE_REQUIRED = ("retrieve", "llm_large", "format_check", "calc_check",
                 "nli_check", "verify")

# The calculator-only graph (no preset has it).
TOOL_STEPS = ("calc_tool", "format_check")

_LEAD_IN = re.compile(
    r"^(?:please\s+)?(?:what\s+is|what's|whats|how\s+much\s+is|calculate|"
    r"compute|evaluate|solve|work\s+out)\s+"
    r"(?:the\s+(?:value|result|answer)\s+of\s+)?")
_ARITHMETIC_ONLY = re.compile(r"^[0-9\s.+\-*/%()^×÷]+$")
_OPERATOR = re.compile(r"[+\-*/%^×÷]")


def extract_arithmetic(text: str) -> Optional[str]:
    """The expression if the WHOLE request is plain arithmetic such as
    "What is 2 + 2?" or "(3+4)*5 =", else None. Numbers, brackets and
    + - * / % ^ x only. This is a syntax filter, not an evaluation: the
    calculator tool still validates and computes it, and a word problem
    is never matched."""
    low = " ".join((text or "").lower().split())
    low = re.sub(r"[?!.=\s]+$", "", low)
    low = _LEAD_IN.sub("", low)
    low = re.sub(r"(?<=[\d)])\s*x\s*(?=[\d(])", "*", low)
    if (not low or len(low) > 200 or not _ARITHMETIC_ONLY.match(low)
            or len(re.findall(r"\d+(?:\.\d+)?", low)) < 2
            or not _OPERATOR.search(low)):
        return None
    return low.replace("×", "*").replace("÷", "/").replace("^", "**")


def build_nodes(steps: Sequence[str]) -> list[config.GraphNode]:
    """Attach the standard dependencies to a list of step kinds. An
    unknown kind is rejected here; whether the whole list makes sense
    is validate_graph's question."""
    kinds = config.canonical_steps(steps)     # NODE_ORDER, whatever the input
    for kind in kinds:
        if kind not in config.NODE_KINDS:
            raise GraphError(f"unknown node kind '{kind}'")
    generator = next((k for k in kinds
                      if config.NODE_KINDS[k]["role"] == "generator"),
                     None)
    checks = [k for k in kinds if k in ("format_check", "calc_check",
                                        "nli_check")]
    nodes = []
    for kind in kinds:
        if kind in ("llm_small", "llm_large"):
            needs = ("retrieve",) if "retrieve" in kinds else ()
        elif kind in ("format_check", "calc_check"):
            needs = (generator,) if generator else ()
        elif kind == "nli_check":
            needs = tuple(n for n in (generator, "retrieve")
                          if n and n in kinds)
        elif kind == "verify":
            needs = tuple(([generator] if generator else []) + checks)
        else:
            needs = ()
        nodes.append(config.GraphNode(kind, kind, needs))
    return nodes


def execution_order(nodes: Sequence[config.GraphNode]
                    ) -> list[config.GraphNode]:
    """Dependency order; among nodes that are ready the one earliest in
    config.NODE_ORDER goes first, so the result is always the canonical
    order when the dependencies allow it. Raises GraphError on a missing
    dependency or a cycle."""
    ids = [n.id for n in nodes]
    if len(set(ids)) != len(ids):
        raise GraphError("duplicate node id")
    for node in nodes:
        for need in node.needs:
            if need not in ids:
                raise GraphError(
                    f"'{node.id}' needs '{need}', which is not in the graph")
            if need == node.id:
                raise GraphError(f"'{node.id}' needs itself")
    done: set = set()
    ordered: list = []
    waiting = list(nodes)
    rank = {kind: i for i, kind in enumerate(config.NODE_ORDER)}
    while waiting:
        ready = min((n for n in waiting if set(n.needs) <= done),
                    key=lambda n: rank.get(n.kind, len(rank)),
                    default=None)
        if ready is None:
            raise GraphError("cycle between "
                             + ", ".join(n.id for n in waiting))
        ordered.append(ready)
        done.add(ready.id)
        waiting.remove(ready)
    return ordered


def _depends_on(nodes: Mapping, start: str, target: str) -> bool:
    seen, stack = set(), [start]
    while stack:
        current = stack.pop()
        if current == target:
            return True
        if current in seen:
            continue
        seen.add(current)
        stack.extend(nodes[current].needs)
    return False


def validate_graph(nodes: Sequence[config.GraphNode], *,
                   high_risk: bool = False,
                   max_calls: Optional[int] = None,
                   max_steps: int = config.MAX_EXECUTION_STEPS) -> None:
    """Raise GraphError unless the node list can run safely."""
    if not nodes:
        raise GraphError("empty graph")
    for node in nodes:
        if node.kind not in config.NODE_KINDS:
            raise GraphError(f"unknown node kind '{node.kind}'")
    kinds = [n.kind for n in nodes]
    if len(set(kinds)) != len(kinds):
        raise GraphError("each kind may appear once")
    if len(nodes) > max_steps:
        raise GraphError(f"{len(nodes)} nodes exceed the {max_steps} limit")
    execution_order(nodes)                   # ids, dependencies, cycles
    by_id = {n.id: n for n in nodes}
    roles = {r: [n for n in nodes if config.NODE_KINDS[n.kind]["role"] == r]
             for r in ("generator", "context", "check")}
    if len(roles["generator"]) != 1:
        raise GraphError("exactly one of calc_tool, llm_small, llm_large "
                         "must produce the answer")
    generator = roles["generator"][0]
    if "format_check" not in kinds:
        raise GraphError("format_check is required")
    for node in roles["context"]:
        if generator.kind == "calc_tool":
            raise GraphError("retrieve cannot feed the calculator tool")
        if node.id not in generator.needs:
            raise GraphError("retrieved passages would not reach the "
                             "model")
    for node in roles["check"]:
        if not _depends_on(by_id, node.id, generator.id):
            raise GraphError(f"'{node.id}' does not depend on the answer")
        if node.kind == "nli_check" and "retrieve" not in kinds:
            raise GraphError("nli_check needs retrieve")
    if "verify" in kinds:
        verify = by_id["verify"]
        if generator.kind == "calc_tool":
            raise GraphError("verify cannot review a calculator result")
        others = {n.id for n in roles["check"] if n.kind != "verify"}
        if not others <= set(verify.needs):
            raise GraphError("verify must wait for every other check")
    if max_calls is not None:
        planned = sum(bool(config.NODE_KINDS[k]["model_call"])
                      for k in kinds)
        if planned > max_calls:
            raise GraphError(
                f"{planned} planned model calls exceed the budget of "
                f"{max_calls}")
    if high_risk:
        missing = [k for k in SAFE_REQUIRED if k not in kinds]
        if missing:
            raise GraphError("high risk needs " + ", ".join(missing))


def compose_dynamic(decision: config.RouterDecision, text: str,
                    profile: str = config.DEFAULT_PROFILE) -> config.Graph:
    """Build, validate and order the graph for one request. High risk
    ALWAYS gets the Safe nodes, whatever the labels say."""
    if decision.modality != "text":
        raise UnsupportedInputError(
            f"cannot compose a graph for modality '{decision.modality}'")
    if profile not in config.PROFILES:
        raise RoutingError(f"unknown profile '{profile}'")
    limits = config.PROFILES[profile]
    if decision.risk == "high":
        name, steps = "safe", list(config.GRAPH_STEPS["safe"])
    elif decision.risk == "low":
        large = decision.reasoning == "multi"
        search = decision.retrieval == "yes"
        if not search and extract_arithmetic(text):
            name, steps = config.TOOL_GRAPH_NAME, list(TOOL_STEPS)
        else:
            name = ("grounded_reason" if search and large else
                    "grounded" if search else
                    "reason" if large else "fast")
            steps = ((["retrieve"] if search else [])
                     + ["llm_large" if large else "llm_small",
                        "format_check"]
                     + (["nli_check"] if search else [])
                     + ["calc_check"])
    else:
        raise RoutingError(f"unknown risk label '{decision.risk}'")
    nodes = build_nodes(steps)
    # The call and time budgets are enforced while the graph runs
    # (executor.Execution._guard), as for the presets, so a request over
    # budget stops with a status instead of failing to compose.
    validate_graph(nodes, high_risk=decision.risk == "high")
    ordered = execution_order(nodes)
    return config.Graph(
        name=name, steps=[n.kind for n in ordered],
        top_k=limits["top_k"],
        max_escalations=limits["max_escalations"],
        max_calls=limits["max_calls"],
        max_seconds=limits["max_seconds"], table_version="dynamic",
        composition="dynamic", nodes=ordered)
