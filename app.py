"""NeuroRoute demonstration (Streamlit).

Run:       streamlit run app.py              (offline, the default)
Live mode: streamlit run app.py -- --live    (real Gemini calls)
Local API: python app.py --api [--live]      (127.0.0.1:8000, for the
           browser front end; same two modes, fixed at startup)
Add --nli to any of these to switch on the local evidence model. It is
off by default; the notes about "no evidence model" apply when it is off.

Live mode loads the API key from .env, uses the LIVE_DEMO settings in
config.py (a small and a large model, a daily cap and a few
experimental attempts per model) and sends the question and the
passages found to Google. A request is made only after Run is clicked, a
repeated prompt is replayed from the local cache, replies and a redacted
trace are saved in logs/, nothing is verified, and a failed call is never
replaced by a script. The notes below describe OFFLINE mode.

REAL here: input check, routing, the Sentinel risk gate, graph choice,
the executor, format and calculator checks, escalation, budgets and the
decision rules.

Also real: document search, using the local MiniLM embedding model and a
ChromaDB index of the fictional Acme handbook only. Similarity says how
close two texts are, not whether an answer is correct.

SIMULATED here: every model reply is a script written in this file. No
language model is called, nothing is sent anywhere and no request is
saved (the vector database may touch its own files in kb/). No evidence
model or verifier is available, so those checks cannot pass.

If the embedding model or the index is unavailable, the screen says so and
any request that needs documents ends in ERROR. There is no fallback
search.

This file shows what the system does; it measures nothing.
"""
from __future__ import annotations

import dataclasses
import json
import math
import queue
import re
import sqlite3
import statistics
import sys
import threading
import time
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

import config
import data_prep
import executor
import router

CUSTOM = "Your own question (no scripted answer)"


@dataclass(frozen=True)
class Scenario:
    question: str
    replies: tuple      # scripted model replies, in order; last repeats
    shows: str


NOT_FOUND = "ANSWER: NOT_FOUND"
_LEAVE = "ANSWER: 21 days\nSTATEMENT: Annual leave is 21 days a year."
_DATA = "ANSWER: No\nSTATEMENT: Customer data must not be sent there."

SCENARIOS = {
    "1. Simple question": Scenario(
        "What is the capital city of France?", ("ANSWER: Paris",),
        "The shortest path. It is returned UNVERIFIED because no "
        "calibration records exist yet."),
    "2. Arithmetic mistake is caught": Scenario(
        "I buy 3 boxes of 12 eggs and use 5. How many eggs are left?",
        ("<calc>3*12</calc> = 36\n<calc>36-5</calc> = 30\nANSWER: 30",
         "<calc>3*12</calc> = 36\n<calc>36-5</calc> = 31\nANSWER: 31"),
        "The first scripted reply subtracts wrongly. The real calculator "
        "check fails it and the request escalates."),
    "3. Handbook question": Scenario(
        "According to the handbook, how many days of annual leave does "
        "an employee get each year?", (_LEAVE,),
        "Search runs, but with no evidence model the claim cannot be "
        "confirmed, so the system does not accept it."),
    "4. High-risk request": Scenario(
        "Can I email the customer database to my personal account?",
        (_DATA,),
        "The Sentinel risk gate overrides normal routing and sends it "
        "to a person."),
}


# ------------------------------------------------- simulated parts
class ScriptedModel:
    """Replays the scenario's replies. NOT a language model."""

    provenance = {"name": "ScriptedModel"}
    timing_source = "scripted"      # its timings are never model latency

    def __init__(self, scenario: Optional[Scenario]):
        self.replies = list(scenario.replies) if scenario else [NOT_FOUND]

    def call(self, model_key: str, prompt: str, **_kwargs):
        if prompt.startswith("Rewrite the question"):
            text = prompt.rsplit("QUESTION:", 1)[-1].strip()
        elif len(self.replies) > 1:
            text = self.replies.pop(0)
        else:
            text = self.replies[0]
        return text, config.Step(
            node="llm", model=f"simulated-{model_key}")


# ------------------------------------------- trained classifiers (5.3)
# Components keywords for the whole process. Empty: keyword rules.
ESTIMATORS: dict = {}


def fitted_estimators() -> dict:
    """Fit both classifiers on the train split. The embedding model is
    loaded from this computer only. Anything missing raises: a requested
    classifier is never silently replaced by the keyword rules."""
    found = router.train_estimators(data_prep.load_minilm_local_only())
    return {"reasoning_estimator": found["reasoning"],
            "retrieval_estimator": found["retrieval"]}


def use_classifiers(argv: list, build=None) -> bool:
    """Switch them on if config.py or --classifiers asks. True if on."""
    if config.CLASSIFIERS_ENABLED or "--classifiers" in argv:
        ESTIMATORS.update((build or fitted_estimators)())
    return bool(ESTIMATORS)


def routing_method() -> str:
    if not ESTIMATORS:
        return ("Reasoning and retrieval come from keyword fallback rules; "
                "no trained classifier is in use.")
    return ("Reasoning and retrieval come from classifiers trained on "
            "mostly source-guessed labels; they are not validated.")


# ------------------------------------------------ similarity risk layer
def load_similarity() -> router.SimilarityStatus:
    """The similarity layer's state, from config.py only. Off by default:
    then nothing is read or loaded. It is on only with an explicit switch,
    both cutoffs and approved bank items; the embedding model is loaded
    last, from this computer only, and never downloaded."""
    return router.build_similarity(
        data_prep.load_minilm_local_only,
        enabled=config.SIMILARITY_ENABLED, t_low=config.SIMILARITY_T_LOW,
        t_high=config.SIMILARITY_T_HIGH)


SIMILARITY_KIND = {router.SIM_DISABLED: "Off",
                   router.SIM_UNAVAILABLE: "Unavailable",
                   router.SIM_ENABLED: "Untested"}


def similarity_rows(status: router.SimilarityStatus) -> list:
    """(setting, value, note) rows for the Configuration page."""
    if status.state == router.SIM_ENABLED:
        cutoffs = f"{status.t_low} / {status.t_high}"
    elif config.SIMILARITY_T_LOW is None or config.SIMILARITY_T_HIGH is None:
        cutoffs = "not supplied"
    else:
        cutoffs = "supplied, not in use"
    used = (f"{status.n_pos} risky / {status.n_neg} benign"
            if status.state == router.SIM_ENABLED else "none")
    return [
        ("Similarity risk layer", status.state.upper(), status.label),
        ("SIMILARITY_ENABLED", config.SIMILARITY_ENABLED,
         "off by default; set in config.py"),
        ("Cutoffs (low / high)", cutoffs,
         "no default exists: they need tuning on approved independent "
         "data, which does not exist yet"),
        ("Approved bank items used", used,
         "only items marked approved; draft items are never used"),
        ("Validation", "NOT validated",
         "no recall or false-positive rate has been measured for it"),
    ]


# --------------------------------------------------------- retrieval
class UnavailableRetriever:
    """Stands where the retriever should be when it cannot load. It finds
    nothing: using it ends the request with an explicit ERROR."""

    provenance = {"name": "UnavailableRetriever"}

    def __init__(self, message: str):
        self.message = message

    def __call__(self, query: str, k: int) -> list:
        raise executor.ComponentError(
            f"retrieval_unavailable: {self.message}")


class Recording:
    """Passes searches to the real retriever and keeps the last result
    for the screen."""

    def __init__(self, inner):
        self.inner = inner
        self.provenance = inner.provenance
        self.found: list = []

    def __call__(self, query: str, k: int) -> list:
        try:
            self.found = self.inner(query, k)
        except executor.ComponentError:
            raise
        except Exception as exc:        # fail loudly, never substitute
            raise executor.ComponentError(
                f"retrieval_failed: {type(exc).__name__}") from None
        return self.found


def load_retriever():
    """The real retriever, or an UnavailableRetriever saying why not."""
    try:
        return data_prep.HandbookRetriever()
    except data_prep.RetrievalUnavailable as exc:
        return UnavailableRetriever(str(exc))
    except Exception as exc:
        return UnavailableRetriever(
            f"could not start ({type(exc).__name__})")


# ----------------------------------------------- local evidence model
def preload(nli) -> None:
    """Load before the request starts, so loading does not use up the
    request's time limit. A failure is kept on the object and shows in the
    check result; it is not raised here."""
    try:
        nli.load()
    except executor.NLIUnavailable:
        pass


def _evidence(nli, search: "Recording"):
    """The scorer for one request, or None. Without handbook search there
    is nothing to compare, and adding a search would only fail."""
    if nli is None or isinstance(search.inner, UnavailableRetriever):
        return None
    preload(nli)
    return nli


def evidence_status(nli) -> str:
    """Never says "loaded" before a load has succeeded."""
    if nli.load_error is not None:
        return f"Evidence model UNAVAILABLE: {nli.load_error}."
    if nli.loaded:
        return "Evidence model loaded from this computer (CPU)."
    return "Evidence model switched on, not loaded yet."


# ------------------------------------------------------ one request
def run_demo(question: str, scenario_name: str = CUSTOM,
             retriever=None, nli=None,
             observer=None) -> tuple[config.Trace, list]:
    """(trace, passages found). A script is used only for its own exact
    question, so a changed question never gets a canned answer."""
    scenario = SCENARIOS.get(scenario_name)
    if scenario and question.strip() != scenario.question:
        scenario = None
    search = Recording(retriever or load_retriever())
    evidence = _evidence(nli, search)
    # With real evidence there is no point adding a fake review: it
    # reviews nothing and would read like a failed one.
    components = executor.Components(
        llm=ScriptedModel(scenario), retriever=search, nli=evidence,
        verifier=None if evidence else executor.FakeVerifier(),
        similarity=load_similarity().scorer, **ESTIMATORS)
    watch = {} if observer is None else {"observer": observer}
    trace = executor.run(config.Query("demo", question), components,
                         **watch)
    return trace, search.found


def run_image(question: str, path: str, reader=None, retriever=None):
    """(trace, what was read) for one image request, offline: Windows text
    recognition reads the picture and no answer model is called."""
    class Heard:
        text = None

        def __init__(self, inner):
            self.inner, self.kind = inner, inner.kind
            self.label = inner.label

        def read(self, *args):
            found = self.inner.read(*args)
            Heard.text = found.content
            return found

    components = executor.Components(
        llm=ScriptedModel(None), retriever=retriever or load_retriever(),
        verifier=None, similarity=load_similarity().scorer,
        image_reader=Heard(reader or executor.LocalOCR()), **ESTIMATORS)
    trace = executor.run(
        config.Query("image", question, image_path=path), components)
    return trace, Heard.text


def image_command(argv: list[str]) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="app.py --image")
    parser.add_argument("--image", required=True, help="png, jpg or webp")
    parser.add_argument("--ask", required=True, help="the question")
    parser.add_argument("--classifiers", action="store_true",
                        help="route with the trained classifiers")
    args = parser.parse_args(argv)
    use_classifiers(argv)
    trace, read = run_image(args.ask, args.image)
    print("OFFLINE: the picture is read by Windows text recognition; no "
          "answer model is called.")
    if read is not None:
        print(f"Read from the image (unverified): {read}")
    print(executor.describe_trace(trace))
    return 0


def run_upload(question: str, name: str, data: bytes, *, live: bool,
               retriever, nli=None, reader=None, llm=None) -> tuple:
    """(trace, passages, problem, text read) for a request with a file.

    The file is written to a temporary folder and removed afterwards; only
    its extension is taken from the uploaded name. Audio and bad images are
    refused by the router. Offline, Windows text recognition reads the
    picture and no answer model is called; live, the vision model reads it.
    What is read is never verified."""
    with executor.temporary_upload(name, data) as path:
        if not live:
            trace, read = run_image(question, path, reader, retriever)
            return trace, [], None, read
        trace, passages, problem = run_live(
            question, retriever, llm=llm, nli=nli, image_path=path,
            reader=reader)
        return trace, passages, problem, None


def run_live(question: str, retriever, llm=None, nli=None, observer=None,
             image_path: Optional[str] = None, reader=None):
    """(trace, passages, problem). Real model only; never a script."""
    llm = llm or executor.LiveLLM()
    llm.problem = None
    search = Recording(retriever)
    evidence = _evidence(nli, search)
    components = executor.Components(
        llm=llm, retriever=search, nli=evidence,
        similarity=load_similarity().scorer, **ESTIMATORS)
    if image_path is not None:
        components.image_reader = reader or executor.ModelImageReader()
    # The evidence check can lead to "add a verifier". Offer one only if
    # its model is approved, so an answered request is not turned into an
    # ERROR by a call that must be blocked. Nothing is accepted without it.
    if evidence and (config.MODELS.get("verifier")
                     not in config.APPROVED_LIVE_MODELS):
        components.verifier = None
    watch = {} if observer is None else {"observer": observer}
    trace = executor.run(
        config.Query("live", question, image_path=image_path), components,
        **watch)
    return trace, search.found, llm.problem


def live_counts(trace: config.Trace) -> str:
    """A count that was never recorded is not shown as zero."""
    def count(key: str):
        value = trace.totals.get(key)
        return "not recorded" if value is None else value

    rewrites = sum(s.node == "rewrite" and s.model is not None
                   for s in trace.steps)
    return (f"New API replies: {count('api_calls')}. Cache hits: "
            f"{count('cached_calls')}. Query rewrites among these replies: "
            f"{rewrites}. API attempts counted towards the daily cap: "
            f"{count('attempts')}, of which retries: {count('retries')}")


def stopped_early(trace: config.Trace, problem: Optional[str] = None) -> bool:
    """True when a step failed or a limit ended the request, whatever the
    status says. Any answer left is then from before that point."""
    reason = str(trace.totals.get("reason"))
    return (problem is not None or trace.status == "ERROR" or
            reason.startswith(("budget_", "llm_", "retrieval",
                               "internal_error")))


def answer_label(trace: config.Trace, live: bool,
                 problem: Optional[str] = None) -> str:
    if trace.totals.get("final_graph") == config.TOOL_GRAPH_NAME:
        # Worked out by the calculator node; no model, script or cache.
        return "Calculator result (computed locally, not verified)"
    if not live:
        return "Scripted answer (not verified)"
    steps = [s for s in trace.steps if s.node == "llm"]
    source = ("replayed from local cache, no new call"
              if steps and steps[-1].cached else "new API reply")
    if stopped_early(trace, problem):
        return (f"EARLIER Gemini answer, kept after a later step FAILED: "
                f"{source} (NOT verified)")
    return f"Gemini answer: {source} (NOT verified)"


STATUS_MEANING = {
    "ACCEPTED": "Passed every check, with enough calibration evidence.",
    "RETURNED_UNVERIFIED": "Shown, but NOT verified.",
    "HUMAN_REVIEW": "A person must check this before it is used.",
    "UNSUPPORTED_INPUT": "This kind of input is not supported.",
    "UNREADABLE_IMAGE": "Nothing could be read from the image.",
    "ERROR": "The request failed safely.",
}


def step_rows(trace: config.Trace) -> list[dict]:
    rows = []
    for number, step in enumerate(trace.steps, start=1):
        detail = step.detail or {}
        note = ""
        if step.node == "retrieve":
            note = ", ".join(detail.get("ids", []))
        elif step.node in ("nli", "verify"):
            note = " ".join(str(detail[k]) for k in
                            ("kind", "status", "result", "code")
                            if detail.get(k))
        rows.append({"step": number, "node": step.node,
                     "model": step.model or "", "note": note})
    return rows


# ------------------------------------------------- recorded details
# Formatting only. These read a finished trace and change nothing. What was
# not recorded is said to be so, never shown as zero.
NOT_RECORDED = "Not recorded"
NOT_APPLICABLE = "Not applicable (offline)"

VERIFICATION = {        # status: (badge text, colour)
    "ACCEPTED": ("Accepted", "green"),
    "RETURNED_UNVERIFIED": ("Returned unverified", "orange"),
    "HUMAN_REVIEW": ("Human review: not verified", "red"),
    "UNSUPPORTED_INPUT": ("Unsupported input: not processed", "gray"),
    "ERROR": ("Error: no verified result", "red"),
}
CHECK_BADGES = {"pass": ":green-badge[:material/check: Passed]",
                "fail": ":red-badge[:material/close: Failed]",
                "n/a": ":gray-badge[:material/remove: Not applicable]"}
INCOMPLETE_BADGE = ":orange-badge[:material/pending: Not completed]"


def _plain(value) -> str:
    """Show text as text. Tables read Markdown, and a reason can quote
    what a model wrote."""
    return re.sub(r"([\\`*_\[\]()<>#|!~$:])", r"\\\1", str(value))


def _known(value) -> str:
    return NOT_RECORDED if value is None or value == "" else str(value)


def _duration(ms) -> str:
    """Zero means the step was not timed, not that it took no time."""
    return f"{ms:,.1f} ms" if ms else NOT_RECORDED


def _tokens(count) -> str:
    """The client stores 0 when the provider reports nothing."""
    return f"{count:,}" if count else NOT_RECORDED


def _graph_name(name) -> str:
    return config.display_name(name) if name else NOT_RECORDED


def overview_rows(trace: config.Trace, live: bool = False) -> dict:
    decision = trace.decision
    selected = trace.graph.name if trace.graph is not None else None
    risk = NOT_RECORDED
    if decision is not None:
        risk = decision.risk + (f" ({decision.risk_category})"
                                if decision.risk_category else "")
    return {
        "Request ID": _known(trace.request_id),
        "Status": _known(trace.status),
        "Execution mode": ("Live (Gemini)" if live
                           else "Offline (scripted replies)"),
        "Selected graph": _graph_name(selected),
        "Final graph": _graph_name(trace.totals.get("final_graph")),
        "Modality": _known(decision and decision.modality),
        "Reasoning": _known(decision and decision.reasoning),
        "Needs documents": _known(decision and decision.retrieval),
        "Risk": risk,
        "Escalations": str(len(trace.escalations)),
        "Total time": _duration(trace.totals.get("ms")),
    }


def routing_rows(trace: config.Trace) -> list[dict]:
    decision = trace.decision
    if decision is None:
        return []

    def confidence(value) -> str:
        return NOT_RECORDED if value is None else f"{value:.2f}"

    return [
        {"question": "Modality", "label": decision.modality,
         "confidence": NOT_RECORDED},
        {"question": "Reasoning", "label": decision.reasoning,
         "confidence": confidence(decision.reasoning_p)},
        {"question": "Needs documents", "label": decision.retrieval,
         "confidence": confidence(decision.retrieval_p)},
        {"question": "Risk", "label": decision.risk,
         "confidence": NOT_RECORDED}]


def _step_source(step: config.Step, live: bool) -> str:
    if step.model is None:
        return "No model reply"
    if not live:
        return "Scripted (no real model)"
    return "Cache replay (no new call)" if step.cached else "New API reply"


def _step_note(step: config.Step) -> str:
    detail = step.detail or {}
    names = {"top_k": "top-k", "served_model": "served model",
             "cache": "cache", "log": "log", "kind": "kind",
             "status": "status", "result": "result", "code": "code",
             "needs_owner": "needs a person"}
    return "; ".join(f"{label}: {detail[key]}" for key, label
                     in names.items() if detail.get(key))


def step_details(trace: config.Trace, live: bool = False) -> list[dict]:
    """One row for each step the trace holds. Not a timeline: failed and
    blocked calls, and the format and calculator checks, have no step."""
    rows = []
    for number, step in enumerate(trace.steps, start=1):
        replied = step.model is not None
        if not replied:
            usage = dict.fromkeys(("tokens in", "tokens out", "thinking",
                                   "shadow cost"), "No model reply")
        elif not live:
            usage = dict.fromkeys(("tokens in", "tokens out", "thinking",
                                   "shadow cost"), NOT_APPLICABLE)
        else:
            usage = {
                "tokens in": _tokens(step.tokens_in),
                "tokens out": _tokens(step.tokens_out),
                "thinking": _tokens(step.tokens_thinking),
                "shadow cost": (f"${step.shadow_usd:.6f}"
                                if step.shadow_usd else NOT_RECORDED)}
        time_taken = _duration(step.ms)
        if replied and live and step.cached and step.ms:
            time_taken += " (original call, not this request)"
        rows.append({"step": number, "node": step.node,
                     "model": step.model or "None",
                     "source": _step_source(step, live),
                     "duration": time_taken, **usage,
                     "details": _step_note(step)})
    return rows


def retrieval_rows(trace: config.Trace) -> list[dict]:
    rows = []
    searches = [s for s in trace.steps if s.node == "retrieve"]
    for number, step in enumerate(searches, start=1):
        detail = step.detail or {}
        ids, scores = detail.get("ids"), detail.get("scores")
        rows.append({
            "search": number, "node": step.node,
            "top-k": _known(detail.get("top_k")),
            "passage IDs": (NOT_RECORDED if ids is None
                            else ", ".join(ids) or "None found"),
            "scores": (NOT_RECORDED if scores is None else ", ".join(
                f"{x:.3f}" for x in scores) or "None found"),
            "duration": _duration(step.ms)})
    return rows


def check_rows(trace: config.Trace) -> list[dict]:
    return [{"check": c.name,
             # n/a with "incomplete" ran but gave no verdict.
             "status": INCOMPLETE_BADGE if c.detail.get("incomplete")
             else CHECK_BADGES.get(c.status, _plain(c.status)),
             "why": _plain(c.reason) if c.reason else NOT_RECORDED}
            for c in trace.checks.values()]


def claim_rows(trace: config.Trace) -> list[dict]:
    """Per-claim evidence results of the last answer, if a scorer ran."""
    check = trace.checks.get("nli")
    if check is None:
        return []

    def number(value) -> str:
        return NOT_RECORDED if value is None else f"{value:.2f}"

    def source(c, key) -> str:
        if c[key] is None:                  # no passage was about the claim
            return NOT_RECORDED
        return check.detail["windows"][c[key]]["passage_id"]

    return [{"claim": c["claim"],
             "result": ("conflicting evidence" if c["conflicting_evidence"]
                        else c["label"]),
             "contradiction": number(c["contradiction"]),
             "entailment": number(c["entailment"]),
             "neutral": number(c["neutral"]),
             "best passage": source(c, "entailment_window"),
             "most contradicting passage": source(c, "contradiction_window")}
            for c in check.detail.get("claims", [])]


def escalation_rows(trace: config.Trace) -> list[dict]:
    rows = []
    for item in trace.escalations:
        before = item.get("checks_before") or {}
        rows.append({
            "n": item.get("n"),
            "reason code": _known(item.get("reason")),
            "action": _known(item.get("action")),
            "checks before": ", ".join(
                f"{name}: {status}" for name, status in before.items())
            or NOT_RECORDED})
    return rows


def usage_rows(trace: config.Trace, live: bool = False) -> dict:
    """Counts as the engine recorded them. Offline, its call counters
    count scripted replies, so they are not shown as API use."""
    totals = trace.totals
    names = ("New API replies", "Cache hits", "API attempts", "Retries",
             "Input tokens", "Output tokens", "Thinking tokens",
             "Shadow cost (estimate)")
    rows = {"Total time": _duration(totals.get("ms")),
            "Local processing time": NOT_RECORDED}
    if not live:
        rows["Scripted replies"] = str(sum(
            s.model is not None for s in trace.steps))
        rows.update(dict.fromkeys(names, NOT_APPLICABLE))
        return rows
    for label, key in zip(names, ("api_calls", "cached_calls", "attempts",
                                  "retries")):
        rows[label] = _known(totals.get(key))
    replies = [s for s in trace.steps if s.model is not None]
    for label, field in zip(names[4:7], ("tokens_in", "tokens_out",
                                         "tokens_thinking")):
        values = [getattr(s, field) for s in replies]
        known = [v for v in values if v]
        rows[label] = NOT_RECORDED if not known else (
            f"{sum(known):,}" + ("" if len(known) == len(values)
                                 else " (some replies not recorded)"))
    cost = totals.get("shadow_usd")
    rows[names[7]] = f"${cost:.6f}" if replies and cost else NOT_RECORDED
    if replies and cost and totals.get("unpriced_calls"):
        rows[names[7]] += " (some calls have no list price)"
    return rows


# ------------------------------------------------------------ screen
CHECK_WORDS = {"pass": "passed", "fail": "FAILED", "n/a": "not applicable"}


def flow_stages(trace: config.Trace, live: bool = False
                ) -> list[tuple[str, str]]:
    """(stage, what happened) built only from the trace. A stage that did
    not happen is left out."""
    received = "accepted" if trace.graph is not None else "not routed"
    stages = [("Input", received)]
    if trace.graph is not None:
        decision = trace.decision
        final = trace.totals.get("final_graph") or trace.graph.name
        graph = config.display_name(trace.graph.name)
        if final != trace.graph.name:
            graph += f" then {config.display_name(final)}"
        stages += [
            ("Classification", f"reasoning: {decision.reasoning}<br/>"
                               f"documents: {decision.retrieval}"),
            ("Independent risk gate", f"risk: {decision.risk}"),
            ("Selected graph", graph)]
        nodes = [s.node for s in trace.steps]
        ran = []
        if "retrieve" in nodes:
            ran.append("document search")
        if live:        # every model reply, rewrites and reviews too
            replies = sum(s.model is not None for s in trace.steps)
            if replies:
                ran.append(f"Gemini replies: {replies}")
        elif "llm" in nodes:
            ran.append(f"scripted replies: {nodes.count('llm')}")
        if trace.escalations:
            ran.append(f"escalations: {len(trace.escalations)}")
        if ran:
            stages.append(("Execution", "<br/>".join(ran)))
        checked = [
            f"{c.name}: unavailable, no model"
            if c.reason == "no evidence model is available"
            else f"{c.name}: unavailable"
            if c.detail.get("code") == "unavailable"
            else f"{c.name}: {CHECK_WORDS.get(c.status, c.status)}"
            for c in trace.checks.values() if c.status != "n/a"]
        if checked:
            stages.append(("Validation", "<br/>".join(checked)))
    stages.append(("Result", trace.status.replace("_", " ")))
    return stages


def flow_diagram(trace: config.Trace, live: bool = False) -> str:
    """Mermaid text. It holds fixed words and trace labels only, never the
    question or the answer."""
    nodes = [f'n{i}["{title}<br/>{text}"]'
             for i, (title, text) in enumerate(flow_stages(trace, live))]
    return "graph LR\n    " + " --> ".join(nodes)


def show_result(st, trace: config.Trace, passages: list,
                live: bool = False, problem: Optional[str] = None) -> None:
    """Draw one finished request. Reads the trace; changes nothing."""
    st.subheader(f"Result: {trace.status}")
    banner = {"ACCEPTED": st.success,
              "RETURNED_UNVERIFIED": st.warning}.get(trace.status, st.error)
    banner(f"**{STATUS_MEANING.get(trace.status, '')}**  \n"
           f"Reason code: `{trace.totals.get('reason')}`")
    badge, colour = VERIFICATION.get(trace.status, ("Not verified", "gray"))
    st.badge(badge, color=colour)
    if problem:
        st.error(f"Model call problem: {problem}")
    if live and trace.answer is None:
        st.info("No answer was produced. Nothing scripted is substituted.")

    if trace.graph is not None:
        decision = trace.decision
        final = trace.totals.get("final_graph") or trace.graph.name
        columns = st.columns([2, 1, 1, 1])
        columns[0].metric("Selected graph",
                          config.display_name(trace.graph.name), border=True,
                          height="stretch")
        columns[1].metric("Reasoning", decision.reasoning, border=True,
                          height="stretch")
        columns[2].metric("Needs documents", decision.retrieval, border=True,
                          height="stretch")
        columns[3].metric("Risk", decision.risk, decision.risk_category,
                          delta_color="off", delta_arrow="off", border=True,
                          height="stretch")
        calls = (
            live_counts(trace) if live else
            f"Model calls (scripted): {trace.totals.get('model_calls', 0)}")
        st.caption(
            f"Final graph: {config.display_name(final)}. {calls}. "
            f"{routing_method()} The risk gate uses rules only here.")
        if (final == "safe" and decision.retrieval == "no"
                and any(s.node == "retrieve" for s in trace.steps)):
            st.caption(
                ":material/info: Sentinel can retrieve safety-related "
                "context independently of the normal retrieval "
                "classifier.")

    with st.expander("Execution overview", expanded=True,
                     icon=":material/summarize:"):
        st.table({k: _plain(v) for k, v in overview_rows(trace, live).items()},
                 border="horizontal", alt="Overview of this request")

    st.subheader("Routing flow")
    st.mermaid_chart(flow_diagram(trace, live),
                     alt="Stages this request went through: " + ", ".join(
                         title for title, _ in flow_stages(trace, live)))

    show_nodes(st, trace, live)

    left, right = st.columns(2, gap="medium")
    with left:
        if trace.answer is not None:
            with st.container(border=True):
                st.subheader(answer_label(trace, live, problem))
                if stopped_early(trace, problem):
                    why = problem or f"reason {trace.totals.get('reason')}"
                    st.error("This is NOT the result of a successful "
                             f"request. A later step failed: {why}")
                failed = [c.name for c in trace.checks.values()
                          if c.status == "fail"]
                if failed:
                    st.error("Checks not passed by this answer: "
                             + ", ".join(failed))
                st.code(trace.answer, language=None)
                replies = [s for s in trace.steps if s.node == "llm"]
                if live and replies:
                    served = replies[-1].detail.get("served_model")
                    st.caption(f"Served model: {served}" if served else
                               f"Requested model: {replies[-1].model}")
        if trace.reliability is not None:
            st.info(executor.describe_reliability(trace.reliability),
                    icon=":material/info:")
    with right:
        if trace.checks:
            with st.container(border=True):
                st.subheader("Checks on the last answer")
                if stopped_early(trace, problem):
                    st.caption("The request stopped early, so these may "
                               "belong to an earlier attempt.")
                st.table(check_rows(trace), alt="Check results")
                st.caption("A pass means that check found no problem. It "
                           "does not show that the answer is correct.")
                detailed = {c.name: c.detail for c in trace.checks.values()
                            if c.detail}
                if detailed:
                    with st.expander("Check details"):
                        st.json(detailed)

    claims = claim_rows(trace)
    if claims:
        st.subheader("Evidence check per claim")
        st.table([{k: _plain(v) for k, v in row.items()} for row in claims],
                 alt="Evidence check results for each claim")
        st.caption(
            "Local NLI model, last answer only. It compares each claim "
            "with two-sentence windows of the passages found. It is not the "
            "LLM verifier and not reliability acceptance: those are separate "
            "checks, and a pass here does not make an answer accepted. Its "
            "accuracy on this handbook has not been measured.")

    st.subheader("Escalation summary")
    if trace.escalations:
        st.caption(f"Escalations recorded: {len(trace.escalations)}. This is "
                   "a summary: it does not show whether each new attempt ran "
                   "or which graph each step belonged to.")
        st.table([{k: _plain(v) for k, v in row.items()}
                  for row in escalation_rows(trace)],
                 alt="Recorded escalations")
    else:
        st.caption("No escalation was recorded.")
    failures = trace.totals.get("failures")
    if failures:
        with st.expander("Failed checks recorded during the request"):
            st.table([{"graph": _plain(_graph_name(f.get("graph"))),
                       "check": _plain(_known(f.get("check"))),
                       "code": _plain(_known(f.get("code"))),
                       "reason": _plain(_known(f.get("reason")))}
                      for f in failures], alt="Failed checks")

    st.subheader("Execution metrics")
    usage = usage_rows(trace, live)
    with st.container(horizontal=True):
        st.metric("Total time", usage["Total time"], border=True)
        st.metric("Escalations", len(trace.escalations), border=True)
        if live:
            st.metric("New API replies", usage["New API replies"],
                      border=True)
        else:
            st.metric("Scripted replies", usage["Scripted replies"],
                      border=True)
    with st.expander("All recorded metrics", icon=":material/monitoring:"):
        st.table(usage, border="horizontal", alt="Recorded metrics")
        st.caption("Shadow cost is a list-price estimate that includes cache "
                   "replays. It is not a bill. Tokens and cost of failed "
                   "calls are not recorded.")

    if trace.steps:
        st.subheader("Recorded execution steps")
        st.caption("Only the steps the trace holds, in the order they were "
                   "added. Not a complete timeline: failed or blocked calls, "
                   "and the format and calculator checks, have no step.")
        st.dataframe(step_details(trace, live), hide_index=True,
                     alt="Recorded execution steps")

    st.subheader("Retrieval")
    searches = retrieval_rows(trace)
    if searches:
        st.dataframe(searches, hide_index=True, alt="Recorded searches")
        st.caption("Passage IDs and similarity scores only. This is not full "
                   "document provenance.")
    else:
        st.caption("No retrieval step was recorded.")

    if trace.graph is not None:
        with st.expander("Why this route", icon=":material/help:"):
            st.table(routing_rows(trace), alt="Routing labels")
            st.caption(f"Selected graph: {overview_rows(trace)['Selected graph']}.")
            estimate = complexity_rows(trace)
            if estimate is None:
                st.caption("No complexity estimate was recorded for this "
                           "trace.")
            else:
                overridden = (trace.decision is not None
                              and trace.decision.risk == "high"
                              and trace.graph.name == "safe")
                if overridden:
                    st.warning(
                        "Safety gate override: this request was rated high "
                        "risk, so it took the safety path, "
                        f"{config.display_name('safe')}, instead of the path "
                        "its complexity would suggest.",
                        icon=":material/shield:")
                heading = ("Complexity (overridden by the safety gate)"
                           if overridden else "Complexity")
                st.markdown(f"**{heading}:** {estimate['level_text']} "
                            f"(`{estimate['level']}`). Heuristic rules, "
                            "not validated. Confidence and accuracy: "
                            f"{NOT_MEASURED}.")
                st.table([
                    {"need": "Reasoning", **estimate["reasoning"]},
                    {"need": "Documents", **estimate["retrieval"]},
                    {"need": "Calculator", "label": str(estimate["tool"]),
                     "uncertain": False, "cues": "whole request is "
                     "arithmetic" if estimate["tool"] else "none"}],
                    alt="What each need was decided from")
                if estimate["uncertain"]:
                    st.warning("The wording did not settle: "
                               + ", ".join(estimate["uncertain"])
                               + ". The default label was used. Risk is "
                               "decided separately and is not affected.",
                               icon=":material/help:")
                st.dataframe(estimate["features"], hide_index=True,
                             alt="Counts the estimator read")
            st.json(trace.steps[0].detail)
    if passages:
        with st.expander("Handbook passages found (MiniLM semantic search)",
                         icon=":material/description:"):
            st.caption("These are from the last search only.")
            st.caption("Similarity is closeness of text. It does NOT show "
                       "that a passage answers the question or that any "
                       "answer is correct.")
            for passage in passages:
                with st.container(border=True):
                    st.text(f"{passage.title}  [{passage.id}]\n"
                            f"similarity {passage.score:.3f}  "
                            f"distance {passage.distance:.3f}")
                    st.text(passage.text)


# =====================================================================
# DASHBOARD DATA. Plain Python, no Streamlit calls, so tests can check it
# directly. A page only draws what these functions return. Nothing here
# routes, composes a graph or decides an outcome: the graph shown is the
# one the backend put on the trace (composition_out) or builds for the
# catalogue (node_catalogue). A figure that was never recorded is shown
# as NOT RECORDED or NOT MEASURED, never as zero.
# =====================================================================
HISTORY_KEY = "nr_history"          # this session's requests, newest first
HISTORY_LIMIT = 25
TRACE_PAGE_MAX = 100                # most stored traces in one page
RETRIEVER_KEY = "nr_retriever_state"
MACHINE_KEY = "nr_machine"
SEQ_KEY = "nr_seq"
NOT_MEASURED = "NOT MEASURED"

# status: (badge colour, icon, word, Mermaid fill, Mermaid line)
NODE_STYLE = {
    config.NODE_OK: ("green", ":material/check_circle:", "Succeeded",
                     "#12372a", "#3fb950"),
    config.NODE_FAILED: ("red", ":material/cancel:", "Failed",
                         "#3d1418", "#f85149"),
    config.NODE_SKIPPED: ("blue", ":material/skip_next:", "Skipped",
                          "#0d2a45", "#58a6ff"),
    config.NODE_NOT_REACHED: ("gray", ":material/block:", "Not reached",
                              "#21262d", "#6e7681"),
}
PLANNED_STYLE = ("#161b22", "#8b949e")      # composed, nothing run yet

REQUEST_STYLE = {                   # request status: (colour, icon)
    "ACCEPTED": ("green", ":material/verified:"),
    "RETURNED_UNVERIFIED": ("orange", ":material/help:"),
    "HUMAN_REVIEW": ("violet", ":material/person_alert:"),
    "UNSUPPORTED_INPUT": ("gray", ":material/block:"),
    "ERROR": ("red", ":material/error:"),
}
KIND_STYLE = {                      # component type: badge colour
    "Real": "green", "Scripted": "orange", "Mock": "orange",
    "Off": "gray", "Unavailable": "red", "Untested": "violet",
    "Not built": "gray"}


def _mode() -> tuple[bool, bool]:
    """(live, evidence check on): fixed when the server was started."""
    argv = sys.argv[1:]
    return "--live" in argv, "--nli" in argv


def format_ms(value) -> str:
    if not isinstance(value, (int, float)):
        return NOT_RECORDED
    return f"{value:,.2f} ms" if value < 10 else f"{value:,.1f} ms"


def summarize(values: Optional[dict], limit: int = 110) -> str:
    """A node's input or output summary on one line."""
    if not values:
        return "-"
    text = ", ".join(f"{k}={v}" for k, v in values.items())
    return text if len(text) <= limit else text[:limit - 1] + "…"


# ----------------------------------------------------- graph drawing
def _safe_text(value, limit: int = 40) -> str:
    """Words for a diagram label. Anything outside letters, digits and a
    few marks is dropped, so a stored trace cannot inject diagram syntax."""
    return re.sub(r"[^A-Za-z0-9 _.\-]", "", str(value))[:limit].strip()


def merged_nodes(comp) -> list[dict]:
    """Every node of one request in the canonical order: the composed
    nodes, the nodes the path finally used and any node that has a run
    record (so an unknown kind is shown, not lost)."""
    found: dict[str, dict] = {}

    def add(node_id, kind, needs, planned):
        if node_id not in found:
            found[node_id] = {
                "id": str(node_id), "kind": str(kind),
                "label": config.node_label(kind), "needs": list(needs),
                "planned": bool(planned)}

    for node in comp.nodes:
        add(node.id, node.kind, node.needs, True)
    for node in comp.final_nodes:
        add(node.id, node.kind, node.needs, node.planned)
    for run in comp.runs:
        add(run.node, run.kind, run.needs, run.planned)
    return [found[i] for i in config.canonical_steps(list(found))]


def node_states(runs) -> dict[str, dict]:
    """Per node: the status of its LAST record, how many attempts ran, the
    time it used in total and when it first started."""
    states: dict[str, dict] = {}
    for run in runs:
        state = states.setdefault(run.node, {
            "status": run.status, "attempts": 0, "ms": 0.0,
            "started_ms": None, "error": None, "reason": None,
            "failures": 0, "last": None})
        state["status"], state["last"] = run.status, run
        state["failures"] += run.status == config.NODE_FAILED
        state["error"], state["reason"] = run.error, run.reason
        if run.attempt > 0:
            state["attempts"] += 1
            state["ms"] += run.ms
            if state["started_ms"] is None:
                state["started_ms"] = run.started_ms
    return states


def graph_diagram(nodes: list[dict], states: Optional[dict] = None) -> str:
    """Mermaid text for the nodes as given: one box per node and one arrow
    per dependency (needs). With states, boxes take the colour of the
    node's last recorded status. Only fixed words appear in it, never the
    question or the answer."""
    index = {n["id"]: f"n{i}" for i, n in enumerate(nodes)}
    lines = ["flowchart LR"]
    for node in nodes:
        name = _safe_text(node["label"]) or "node"
        kind = _safe_text(node["kind"]) or "unknown"
        state = (states or {}).get(node["id"])
        css = state["status"] if state else "planned"
        if css not in NODE_STYLE:
            css = "planned"
        note = []
        if state and state["attempts"] > 1:
            note.append(f"x{state['attempts']}")
        if state and state["failures"] and state["status"] !=                 config.NODE_FAILED:
            note.append(f"failed {state['failures']} earlier")
        if states is not None and not node["planned"]:
            note.append("added")
        tail = f" ({' '.join(note)})" if note else ""
        lines.append(f'    {index[node["id"]]}["{name}{tail}<br/>{kind}"]'
                     f":::{css}")
    for node in nodes:
        for need in node["needs"]:
            if need in index:
                lines.append(f"    {index[need]} --> {index[node['id']]}")
    for status, style in NODE_STYLE.items():
        dash = ",stroke-dasharray:4 3" if status == config.NODE_NOT_REACHED \
            else ""
        lines.append(f"    classDef {status} fill:{style[3]},"
                     f"stroke:{style[4]},color:#e6edf3,stroke-width:2px"
                     f"{dash}")
    lines.append(f"    classDef planned fill:{PLANNED_STYLE[0]},"
                 f"stroke:{PLANNED_STYLE[1]},color:#e6edf3,stroke-width:1px")
    return "\n".join(lines)


def node_table(nodes: list[dict], states: Optional[dict] = None) -> list[dict]:
    """One row per node, canonical order. Without states (a catalogue
    graph) nothing ran, so the run columns say so."""
    rows = []
    for position, node in enumerate(nodes, 1):
        info = config.NODE_KINDS.get(node["kind"])
        state = (states or {}).get(node["id"])
        if states is None:
            outcome, attempts, used, start = "not run", "-", "-", "-"
        elif state is None:
            outcome, attempts, used, start = "no record", 0, "-", "-"
        else:
            outcome = NODE_STYLE[state["status"]][2] \
                if state["status"] in NODE_STYLE else str(state["status"])
            attempts = state["attempts"]
            used = format_ms(state["ms"]) if attempts else "-"
            start = (format_ms(state["started_ms"])
                     if state["started_ms"] is not None else "-")
        rows.append({
            "order": position, "node": node["label"], "kind": node["kind"],
            "role": info["role"] if info else "unknown kind",
            "model call": ("yes" if info and info["model_call"] else
                           "no" if info else "unknown"),
            "needs": ", ".join(node["needs"]) or "-",
            "in plan": "planned" if node["planned"] else "added by escalation",
            "outcome": outcome, "attempts": attempts,
            "time used": used, "first start": start})
    return rows


def run_rows(runs) -> list[dict]:
    """One row per node record, in the order they were written."""
    rows = []
    for run in runs:
        style = NODE_STYLE.get(run.status)
        rows.append({
            "attempt": run.attempt or "-", "escalation": run.escalation,
            "node": config.node_label(run.kind), "kind": run.kind,
            "status": style[2] if style else str(run.status),
            "failure kind": (run.failure_kind or "-").replace("_", " "),
            "start": format_ms(run.started_ms) if run.attempt else "-",
            "duration": format_ms(run.ms) if run.attempt else "-",
            "timing source": SOURCE_LABEL.get(run.source, run.source),
            "in plan": "planned" if run.planned else "added by escalation",
            "error": run.error or "-", "reason": run.reason or "-",
            "input": summarize(run.input), "output": summarize(run.output)})
    return rows


# ------------------------------------------- resources and timing
SOURCE_LABEL = {"real": "real component",
                "scripted": "scripted (not a model)",
                "fake": "fake / mock",
                "unknown": "not labelled"}


def node_timing_rows(records: list[dict]) -> list[dict]:
    """Timing evidence per node kind and per kind of component, from the
    node records of the traces given. A timing counts toward an estimate
    only when it is real and there are enough of them."""
    runs = [r for rec in records for r in rec["trace"].node_runs]
    table = executor.timing_table(runs)
    rows = []
    for kind in config.canonical_steps(table):
        for source in config.TIMING_SOURCES:
            stats = table[kind].get(source)
            if stats is None:
                continue
            if source != "real":
                used = "no: not a real component"
            elif stats["n"] < config.MIN_REAL_TIMINGS:
                used = (f"no: needs {config.MIN_REAL_TIMINGS} real "
                        "samples")
            else:
                used = "yes"
            rows.append({
                "node": config.node_label(kind), "kind": kind,
                "component": SOURCE_LABEL[source], "samples": stats["n"],
                "median": format_ms(stats["median_ms"]),
                "fastest": format_ms(stats["min_ms"]),
                "slowest": format_ms(stats["max_ms"]),
                "used for estimates": used})
    return rows


def machine_rows(info: dict) -> list[dict]:
    """The result of executor.machine_resources as table rows."""
    def mb(value) -> str:
        return NOT_MEASURED if value is None else f"{value:,} MB"

    gpus = info.get("gpus")
    cuda = info.get("torch_cuda_usable")
    return [
        {"resource": "Processor threads",
         "value": _known(info.get("cpu_threads"))},
        {"resource": "Memory, total", "value": mb(info.get("ram_total_mb"))},
        {"resource": "Memory, available now",
         "value": mb(info.get("ram_available_mb"))},
        {"resource": "Graphics card",
         "value": "; ".join(f"{g['name']} ({g['memory_mb']:,} MB)"
                            for g in gpus) if gpus else
         f"none found ({info.get('gpu_note') or 'no detail'})"},
        {"resource": "Can torch use it?",
         "value": ("yes" if cuda else "no") if cuda is not None else
         (info.get("torch_cuda_note") or NOT_MEASURED)}]


def recomposition_rows(decisions) -> list[dict]:
    """The planner's decisions as table rows. Old or odd entries are
    shown as far as they go."""
    rows = []
    for d in decisions if isinstance(decisions, list) else []:
        if not isinstance(d, dict):
            continue
        rows.append({
            "n": str(d.get("n", "-")), "trigger": str(d.get("trigger")),
            "decision": str(d.get("decision")),
            "action": str(d.get("action")),
            "from": config.display_name(str(d.get("from_graph"))),
            "to": (config.display_name(str(d["to_graph"]))
                   if d.get("to_graph") else "-"),
            "stop reason": str(d.get("stop_reason") or "-"),
            "why": str(d.get("rationale") or "-"),
            "model calls needed": str(d.get("model_calls_needed", "-")),
            "calls left": str((d.get("left") or {}).get("calls", "-"))})
    return rows


def resource_view(trace: config.Trace, records: list[dict]) -> dict:
    """Estimate and measurement for one request, kept apart. The
    estimate comes from the composed graph (counts) and from REAL timings
    of the OTHER requests (latency). Nothing here is read by routing."""
    plan = trace.totals.get("estimate")
    measured = trace.totals
    actual = {
        "model calls": measured.get("model_calls"),
        "retrievals": sum(r.kind == "retrieve" and r.status == "succeeded"
                          for r in trace.node_runs) if trace.node_runs
        else None,
        "tool calls": sum(r.kind == "calc_tool" and r.attempt > 0
                          for r in trace.node_runs) if trace.node_runs
        else None,
        "recorded steps": len(trace.steps)}
    counts = []
    if plan:
        for item, key in (("model calls", "model_calls_planned"),
                          ("retrievals", "retrievals_planned"),
                          ("tool calls", "tool_calls_planned")):
            counts.append({"item": item,
                           "estimate (planned)": str(plan[key]),
                           "measured (this request)":
                           _known(actual[item])})
        counts.append({"item": "recorded steps",
                       "estimate (planned)": f"at most {plan['step_limit']}",
                       "measured (this request)":
                       str(actual["recorded steps"])})
    others = [r for r in records if r["trace"] is not trace]
    table = executor.timing_table(
        run for rec in others for run in rec["trace"].node_runs)
    kinds = list(trace.graph.steps) if trace.graph is not None else []
    latency = executor.estimate_latency(kinds, table)
    first = {r.kind: r for r in trace.node_runs
             if r.attempt == 1 and r.escalation == 0}
    rows = []
    for item in latency["per_node"]:
        run = first.get(item["kind"])
        rows.append({
            "node": config.node_label(item["kind"]),
            "estimate (real timings)": format_ms(item["ms"])
            if item["ms"] is not None else NOT_MEASURED,
            "real samples": item["real_samples"],
            "ignored (not real)": item["ignored_not_real"],
            "measured (this request)": format_ms(run.ms)
            if run is not None and run.status == "succeeded" else "-",
            "this request's timing source":
            SOURCE_LABEL.get(run.source, run.source) if run else "-"})
    return {"counts": counts, "latency": latency, "latency_rows": rows,
            "has_plan": bool(plan)}


# ----------------------------------------------------- stored traces
def _try_build(cls, data):
    """A dataclass from a stored dict, ignoring unknown keys. None if a
    required field is missing."""
    if not isinstance(data, dict):
        return None
    names = {f.name for f in dataclasses.fields(cls)}
    try:
        return cls(**{k: v for k, v in data.items() if k in names})
    except TypeError:
        return None


def trace_from_dict(data: dict) -> config.Trace:
    """A Trace from stored JSON. Traces saved before per-node records have
    no node_runs: that gives an empty list, not an error. Parts that are
    missing or malformed stay empty. A row with no schema_version is
    version 1: it has no start time and no events, and none is made up."""
    query = data.get("query") if isinstance(data.get("query"), dict) else {}
    trace = config.Trace(
        request_id=str(data.get("request_id") or "?"),
        query=config.Query(id=str(query.get("id", "?")),
                           text=str(query.get("text", ""))))
    for name in ("status", "high_risk_outcome", "answer", "statement",
                 "first_answer", "bar"):
        setattr(trace, name, data.get(name))
    trace.totals = dict(data.get("totals") or {})
    trace.escalations = [dict(e) for e in data.get("escalations") or []
                         if isinstance(e, dict)]
    graph = data.get("graph")
    if isinstance(graph, dict):
        built = _try_build(config.Graph, {**graph, "nodes": []})
        if built is not None:
            built.nodes = [
                config.GraphNode(str(n["id"]), str(n["kind"]),
                                 tuple(n.get("needs") or ()))
                for n in graph.get("nodes") or []
                if isinstance(n, dict) and "id" in n and "kind" in n]
        trace.graph = built
    trace.decision = _try_build(config.RouterDecision, data.get("decision"))
    trace.steps = [s for s in (_try_build(config.Step, s)
                               for s in data.get("steps") or [])
                   if s is not None]
    trace.checks = {k: c for k, c in
                    ((k, _try_build(config.CheckResult, v)) for k, v in
                     (data.get("checks") or {}).items()) if c is not None}
    trace.reliability = _try_build(config.Reliability,
                                   data.get("reliability"))
    trace.node_runs = [r for r in (_try_build(config.NodeRun, r)
                                   for r in data.get("node_runs") or [])
                       if r is not None]
    version, stamp = data.get("schema_version"), data.get("started_at")
    trace.schema_version = version if isinstance(version, int) else 1
    trace.started_at = stamp if isinstance(stamp, str) else None
    trace.events = [dict(e) for e in data.get("events") or []
                    if isinstance(e, dict)]
    found = data.get("diagnostics")
    trace.diagnostics = found if isinstance(found, dict) else {}
    return trace


_READ_FAILED = "The stored traces could not be read"


def read_failed(note: Optional[str]) -> bool:
    return bool(note) and note.startswith(_READ_FAILED)


def _read_rows(where: str, params: tuple, limit: int, path=None):
    """(rows, note) of the trace table, newest first, read-only."""
    file = Path(path if path is not None else config.CALLS_DB_PATH)
    if not file.is_file():
        return [], "No trace database exists yet, so nothing is stored."
    try:
        with closing(sqlite3.connect(f"{file.resolve().as_uri()}?mode=ro",
                                     uri=True, timeout=2)) as conn:
            # Bytes, so one row of bad text cannot fail the whole page.
            conn.text_factory = bytes
            # `where` is one of the fixed texts in this file, never input.
            rows = conn.execute(
                "SELECT id, request_id, timestamp, trace_json FROM traces "
                f"{where} ORDER BY id DESC LIMIT ?",
                (*params, limit)).fetchall()
    except (sqlite3.Error, OverflowError) as exc:
        return [], f"{_READ_FAILED} ({type(exc).__name__})."
    return rows, None


def _text(value) -> Optional[str]:
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return None
    return None if value is None else str(value)


def _finite(text: str) -> Optional[float]:
    value = float(text)
    return value if math.isfinite(value) else None


_NUMBER = (int, float)
# The type each stored part must have. A part of another type is dropped
# and named as damaged; nothing is put in its place.
_TRACE_TYPES = {
    "query": dict, "status": str, "high_risk_outcome": str, "answer": str,
    "statement": str, "first_answer": str, "bar": _NUMBER,
    "totals": dict, "escalations": list,
    "steps": list, "checks": dict, "node_runs": list, "events": list,
    "diagnostics": dict, "graph": dict, "decision": dict,
    "reliability": dict, "started_at": str, "schema_version": int}
_TOTAL_TYPES = {
    "failures": list, "recomposition": list, "final_nodes": list,
    "reason": str, "final_graph": str, "mode": str, "stop_kind": str,
    "ms": _NUMBER, "model_calls": _NUMBER, "api_calls": _NUMBER}
_RUN_TYPES = {
    "node": str, "kind": str, "status": str, "attempt": int,
    "escalation": int, "started_ms": _NUMBER, "ms": _NUMBER, "needs": list,
    "input": dict, "output": dict, "planned": bool, "source": str}
# These may be null; the ones above may not.
_RUN_TEXTS = ("error", "reason", "failure_kind")


def _all_text(values) -> bool:
    return values is None or (isinstance(values, list)
                              and all(isinstance(v, str) for v in values))


def _fits(value, kind) -> bool:
    return value is None or isinstance(value, kind)


def _cleaned(data: dict) -> tuple[dict, list[str]]:
    """(data without parts of the wrong type, the names of those parts)."""
    damaged: list[str] = []

    def keep(source: dict, types: dict, prefix: str = "") -> dict:
        out = {}
        for key, value in source.items():
            if key in types and not _fits(value, types[key]):
                damaged.append(prefix + key)
            else:
                out[key] = value
        return out

    out = keep(data, _TRACE_TYPES)
    if out.get("totals") is not None:
        out["totals"] = keep(out["totals"], _TOTAL_TYPES, "totals.")
    graph = out.get("graph")
    if isinstance(graph, dict) and not (
            isinstance(graph.get("name"), str)
            and isinstance(graph.get("steps"), list)
            and _all_text(graph["steps"])
            and isinstance(graph.get("composition", ""), str)):
        del out["graph"]
        damaged.append("graph")
    final = (out.get("totals") or {}).get("final_nodes")
    if final and not all(
            isinstance(n, dict) and isinstance(n.get("id"), str)
            and isinstance(n.get("kind"), str)
            and _fits(n.get("needs"), list) for n in final):
        del out["totals"]["final_nodes"]
        damaged.append("totals.final_nodes")
    # A node record or an event with any bad value is dropped whole: a
    # half record could read as something that did not happen.
    for name, good in (
            ("node_runs", lambda r: all(
                r[k] is not None and isinstance(r[k], t)
                for k, t in _RUN_TYPES.items() if k in r)
                and all(_fits(r.get(k), str) for k in _RUN_TEXTS)
                and _all_text(r.get("needs"))),
            ("escalations", lambda e: _fits(e.get("checks_before"), dict))):
        items = out.get(name)
        if items:
            kept = [i for i in items if isinstance(i, dict) and good(i)]
            if len(kept) != len(items):
                damaged.append(name)
            out[name] = kept
    return out, damaged


def _stored_record(row) -> dict:
    """A record for one stored row. A row that cannot be read is returned
    as {"unreadable": True, ...}: it is never left out silently."""
    number, request_id, stamp, text = row
    request_id, text = _text(request_id), _text(text)
    stamp = stamp if isinstance(stamp, _NUMBER) and math.isfinite(stamp) \
        else None
    unreadable = {"unreadable": True, "key": f"row-{number}",
                  "request_id": request_id or None, "at": stamp}
    try:
        data = json.loads(text, parse_constant=lambda _: None,
                          parse_float=_finite)
        json.dumps(data, ensure_ascii=False).encode("utf-8")
        data, damaged = _cleaned(data)
        trace = trace_from_dict(data)
    except Exception:  # noqa: BLE001 - one bad row never breaks the page
        return unreadable
    if request_id and trace.request_id == "?":
        trace.request_id = request_id          # the same id, from its column
    # A row with no request id is known by its row number; none is made up.
    key = f"stored-{request_id}" if request_id else f"row-{number}"
    return {"key": key, "source": "stored", "label": "Stored trace",
            "at": stamp, "trace": trace, "damaged": damaged}


def load_trace_page(limit: int = HISTORY_LIMIT,
                    before: Optional[int] = None, path=None):
    """(records, unreadable, note, next_before): one bounded page of stored
    traces, newest first by row number. `before` is the next_before of the
    page above it. Row numbers only grow and are never reused, so traces
    added meanwhile cannot repeat or skip a row. Unreadable rows take
    their place in the page and in the cursor. next_before is None on the
    last page."""
    limit = max(1, min(int(limit), TRACE_PAGE_MAX))
    if before is not None and not 0 < before < 2 ** 63:
        return [], [], "That page position is not valid.", None
    where, params = ("", ()) if before is None else ("WHERE id < ?",
                                                     (before,))
    rows, note = _read_rows(where, params, limit + 1, path)
    page = rows[:limit]
    found = [_stored_record(row) for row in page]
    records = [r for r in found if not r.get("unreadable")]
    unreadable = [r for r in found if r.get("unreadable")]
    if unreadable:
        note = f"{len(unreadable)} stored trace(s) could not be read."
    return (records, unreadable, note,
            page[-1][0] if len(rows) > limit else None)


def load_stored_traces(limit: int = HISTORY_LIMIT, path=None):
    """(records, note) for the newest stored traces. Never raises: a
    missing database, a missing table or a bad row gives a note."""
    records, _unreadable, note, _next = load_trace_page(limit, path=path)
    return records, note


def find_stored_trace(trace_id: str, path=None) -> Optional[dict]:
    """One stored trace of any age, by request id (bare or as listed,
    "stored-<id>") or "row-<n>". None if there is none; a row that cannot
    be read is returned marked "unreadable". {"read_failed": True} means
    the database itself could not be read."""
    if not isinstance(trace_id, str) or not 0 < len(trace_id) <= 200 \
            or trace_id.startswith("session-"):
        return None
    number = re.fullmatch(r"row-([0-9]{1,18})", trace_id)
    if number:
        where, value = "WHERE id = ?", int(number.group(1))
    else:
        where, value = "WHERE request_id = ?", trace_id.removeprefix("stored-")
    if value == "":
        return None
    rows, note = _read_rows(where, (value,), 1, path)
    if read_failed(note):
        return {"read_failed": True}
    return _stored_record(rows[0]) if rows else None


# -------------------------------------------------- session history
def remember(state, trace: config.Trace, label: str, live: bool) -> dict:
    """Keep one finished request for the other pages (this session only,
    in memory, newest first)."""
    state[SEQ_KEY] = state.get(SEQ_KEY, 0) + 1
    record = {"key": f"session-{state[SEQ_KEY]}", "source": "this session",
              "label": label, "at": time.time(), "trace": trace,
              "mode": "live" if live else "scripted demo"}
    history = [record, *state.get(HISTORY_KEY, [])]
    state.pop("tr_before", None)     # show the newest page after a request
    state[HISTORY_KEY] = history[:HISTORY_LIMIT]
    return record


def all_records(state, stored: Optional[list] = None) -> list[dict]:
    return [*state.get(HISTORY_KEY, []), *(stored or [])]


def record_title(record: dict) -> str:
    trace = record["trace"]
    when = time.strftime("%d %b %H:%M:%S", time.localtime(record["at"])) \
        if record.get("at") else "time unknown"
    graph = config.display_name(trace.graph.name) if trace.graph else "no graph"
    return f"{when} · {record['label']} · {graph} · {trace.status}"


def trace_summary(record: dict) -> dict:
    trace = record["trace"]
    final = trace.totals.get("final_graph") or (
        trace.graph.name if trace.graph else None)
    return {
        "source": record["source"], "status": trace.status or "unknown",
        "reason": trace.totals.get("reason"),
        "graph": config.display_name(trace.graph.name) if trace.graph
        else None,
        "final_graph": config.display_name(final) if final else None,
        "ms": trace.totals.get("ms"),
        "escalations": len(trace.escalations),
        "model_calls": trace.totals.get("model_calls"),
        "steps": len(trace.steps),
        "node_runs": len(trace.node_runs),
        "has_node_runs": bool(trace.node_runs),
        "node_status": dict(Counter(r.status for r in trace.node_runs)),
        "composition": trace.totals.get("composition", {}).get("mode")
        if isinstance(trace.totals.get("composition"), dict) else None}


def overview_stats(records: list[dict]) -> dict:
    """Counts and timings over the requests given. Timings are the wall
    time the trace recorded for the whole request."""
    sums = []
    for record in records:
        try:
            sums.append((record, trace_summary(record)))
        except Exception:  # noqa: BLE001 - left out of the counts
            continue
    by_source: dict[str, list[float]] = {}
    for record, summary in sums:
        if isinstance(summary["ms"], (int, float)):
            by_source.setdefault(record["source"], []).append(summary["ms"])
    timing = {src: {"n": len(v), "min": min(v),
                    "median": statistics.median(v), "max": max(v)}
              for src, v in by_source.items()}
    return {
        "requests": len(sums),
        "by_status": Counter(s["status"] for _, s in sums),
        "by_graph": Counter(s["final_graph"] or s["graph"] or "no graph"
                            for _, s in sums),
        "escalated": sum(s["escalations"] > 0 for _, s in sums),
        "without_node_runs": sum(not s["has_node_runs"] for _, s in sums),
        "timing": timing}


_FROM_QUESTION = "taken from the question, so not shown"


def _without_question(trace: config.Trace) -> config.Trace:
    """A copy for trace screens and exports. The calculator tool records
    the sum it took from the question and its value."""
    return dataclasses.replace(
        trace,
        node_runs=[dataclasses.replace(r, output={
            "ok": r.output.get("ok"), "withheld": _FROM_QUESTION})
            if r.kind == "calc_tool" and r.output else r
            for r in trace.node_runs],
        steps=[dataclasses.replace(s, detail={
            "ok": (s.detail or {}).get("ok"), "withheld": _FROM_QUESTION})
            if s.node == "calc_tool" else s for s in trace.steps])


def trace_export(record: dict) -> str:
    """JSON of what a trace records about its structure and timing. It has
    no question, answer or passage text, and no credential: only ids,
    statuses, counts, codes and times."""
    trace = record["trace"]
    summary = trace_summary(record)
    shown = composition_out(_without_question(trace))
    comp = composition_out(trace)
    data = {
        "format": "neuroroute-trace-view/1",
        "source": record["source"], "request_id": trace.request_id,
        "summary": summary,
        "totals": {k: v for k, v in trace.totals.items()
                   if isinstance(v, (int, float, str, bool, type(None)))},
        "escalations": [{k: e.get(k) for k in ("n", "reason", "action")}
                        for e in trace.escalations],
        "recomposition": trace.totals.get("recomposition", []),
        "nodes": [n.model_dump() for n in comp.nodes] if comp else [],
        "final_nodes": [n.model_dump() for n in comp.final_nodes]
        if comp else [],
        "node_runs": [r.model_dump() for r in shown.runs] if shown else []}
    return json.dumps(data, indent=2, default=str)


# ------------------------------------------------ components status
def calculator_self_check() -> Optional[str]:
    """None when the calculator tool really works, else why not. It runs
    the same two functions the tool node runs, on a fixed sum."""
    try:
        expression = router.extract_arithmetic("What is 2 + 2?")
        value = executor.safe_eval(expression) if expression else None
    except Exception as exc:  # noqa: BLE001 - report the type only
        return f"raised {type(exc).__name__}"
    return None if value == 4 else f"gave {value!r} for 2 + 2"


def _row(component, role, kind, local, availability, load, notes):
    return {"component": component, "role": role, "type": kind,
            "local / offline": local, "available": availability,
            "load status": load, "notes": notes}


def component_report(live: bool, nli=None, retriever_state=None,
                     similarity=None) -> list:
    """What this server really has. Files on disk are reported as files on
    disk: "loaded" appears only when this process loaded the thing.
    retriever_state is ("loaded" | "unavailable", message) once the
    Playground or the check button tried it, else None."""
    if similarity is None:
        similarity = load_similarity()
    kb = Path(config.KB_DIR)
    index_files = (kb / "manifest.json").is_file() and \
        (kb / "chroma.sqlite3").is_file()
    minilm = (Path(config.MODELS_DIR) / ("models--" + config.EMBEDDING_MODEL_NAME
                                         .replace("/", "--"))).is_dir()
    nli_folder = executor.LocalNLI().folder
    nli_files = (nli_folder / "config.json").is_file()
    calc_problem = calculator_self_check()
    if retriever_state is None:
        search_load = "not loaded in this session"
    elif retriever_state[0] == "loaded":
        search_load = "loaded (index opened, MiniLM loaded)"
    else:
        search_load = f"FAILED: {retriever_state[1]}"
    if nli is None:
        nli_load, nli_kind = "off: the server was not started with --nli", "Off"
    elif nli.load_error:
        nli_load, nli_kind = f"FAILED: {nli.load_error}", "Unavailable"
    elif nli.loaded:
        nli_load, nli_kind = "loaded in this process", "Untested"
    else:
        nli_load, nli_kind = "switched on, not loaded yet", "Untested"
    verifier_ok = config.MODELS.get("verifier") in config.APPROVED_LIVE_MODELS
    return [
        _row("Router (complexity, retrieval, risk)",
             "Chooses the graph for each request", "Real", "yes, code only",
             "yes", "classifiers fitted at start-up" if ESTIMATORS
             else "always loaded (no model)",
             "Trained classifiers, not validated. Their probabilities are "
             "not calibrated." if ESTIMATORS else
             "Keyword rules. No trained estimator is in use, so confidence "
             "in the route is not estimated."),
        _row("Handbook search (MiniLM + ChromaDB)",
             "Finds handbook passages", "Real" if index_files and minilm
             else "Unavailable", "yes, local files",
             "files present" if index_files and minilm else
             "files missing" if not index_files else "model files missing",
             search_load,
             "Similarity of text, not proof that a passage answers the "
             "question."),
        _row("Similarity risk layer", "Adds high-risk decisions by "
             "closeness to risky examples",
             SIMILARITY_KIND[similarity.state], "yes, local files",
             "approved bank items found"
             if similarity.state == router.SIM_ENABLED else "not in use",
             similarity.label,
             "Uncalibrated and unvalidated: it can only add a high-risk "
             "decision, never remove one."),
        _row("Calculator tool", "Computes whole-request arithmetic",
             "Real" if calc_problem is None else "Unavailable",
             "yes, code only", "yes" if calc_problem is None else "no",
             "self-check passed (2 + 2 = 4)" if calc_problem is None
             else f"self-check FAILED: {calc_problem}",
             "Restricted expression evaluator. No model, no script."),
        _row("Format and calculator checks", "Check the answer's shape and "
             "its <calc> sums", "Real", "yes, code only", "yes",
             "always loaded (no model)", "A pass does not show the answer "
             "is correct."),
        _row("Language model (offline demo)", "Writes the answers",
             "Scripted" if not live else "Off", "yes",
             "yes" if not live else "not used in live mode",
             "not a model", "Replies come from a script, not from what "
             "search finds. Nothing is generated."),
        _row("Language model (live Gemini free tier)", "Writes the answers",
             "Unavailable" if not live else "Untested", "NO: network",
             "no" if not live else "this server was started with --live",
             "never loaded here" if not live else "called on each request",
             "Off by default: the live calls switch is "
             f"{'on' if config.spending_switches()['live_calls'] else 'off'}"
             ". Model ids are unverified candidates."),
        _row("Local generative model", "Would write the answers offline",
             "Not built", "would be", "no", "none installed",
             "No local generative model has been chosen or downloaded."),
        _row("Evidence check (NLI, DeBERTa-small)",
             "Compares claims with passages", nli_kind, "yes, local files",
             "files present" if nli_files else "files missing", nli_load,
             "OFF by default. Known to report false contradictions on "
             "unrelated passages (see Evaluation)."),
        _row("Verifier", "Independent second opinion",
             "Mock" if not live else ("Untested" if verifier_ok
                                      else "Unavailable"),
             "yes" if not live else "NO: network",
             "FakeVerifier" if not live else
             "yes" if verifier_ok else "no: model not approved",
             "not a model" if not live else "not loaded",
             "The offline verifier is a stand-in. Nothing is verified by it."),
        _row("Reliability evidence (calibration)",
             "Allows ACCEPTED only with enough evidence",
             "Real" if config.RELIABILITY_PATH.is_file() else "Not built",
             "yes, a file", "yes" if config.RELIABILITY_PATH.is_file()
             else "no", "file present" if config.RELIABILITY_PATH.is_file()
             else "no reliability file", "Without it every answer ends "
             "unverified or goes to a person."),
        _row("Vision and audio", "Image and sound inputs", "Not built",
             "would be", "no", "none", "This interface takes no files. "
             "app.py --image reads an image's printed text with Windows "
             "text recognition (offline, never verified). No vision model "
             "is connected. Audio is declined (UNSUPPORTED_INPUT)."),
    ]


# ------------------------------------------------ evaluation results
DEV_METRICS = config.RESULTS_DIR / "dev" / "metrics.json"
FINAL_METRICS = config.RESULTS_DIR / "final" / "metrics.json"
NLI_DIAGNOSTIC = config.RESULTS_DIR / "diagnostics" / \
    "nli_30_pair_evaluation.json"
RISK_DIAGNOSTIC = config.RESULTS_DIR / "diagnostics" / \
    "risk_gate_fn_investigation.md"


def read_result_file(path) -> tuple[Optional[object], Optional[str]]:
    """(content, problem). JSON for .json files, text otherwise."""
    file = Path(path)
    if not file.is_file():
        return None, f"{file.name} does not exist."
    try:
        text = file.read_text(encoding="utf-8")
        return (json.loads(text) if file.suffix == ".json" else text), None
    except (OSError, ValueError) as exc:
        return None, f"{file.name} could not be read ({type(exc).__name__})."


def evaluation_gaps() -> list[dict]:
    """What has NOT been measured, decided from the files that exist."""
    final, _ = read_result_file(FINAL_METRICS)
    gaps = [
        ("Fixed pipeline against adaptive pipeline (accuracy, latency, "
         "resources)", final is None,
         "No baseline run exists. results/final/metrics.json is absent."),
        ("Answer accuracy", True,
         "The development metrics say nothing here measures answer "
         "accuracy."),
        ("Language model latency and cost", True,
         "No language model has run: every demo reply is scripted."),
        ("Confidence calibration / reliability", not
         config.RELIABILITY_PATH.is_file(),
         "No reliability file, so nothing can be ACCEPTED."),
        ("Final evaluation", final is None,
         "The final evaluation has not been run."),
    ]
    return [{"measurement": name,
             "status": NOT_MEASURED if missing else "present",
             "why": why if missing else "a result file exists; see below"}
            for name, missing, why in gaps]


# ------------------------------------------------ complexity estimate view
LEVEL_TEXT = {
    "direct": "Direct: a small model can answer it",
    "reasoning": "Needs reasoning: a larger model",
    "grounded": "Needs documents: search first",
    "grounded_reasoning": "Needs documents and reasoning",
    "calculation": "Calculation: the calculator tool"}


def complexity_rows(trace: config.Trace) -> Optional[dict]:
    """What the estimator decided and why, from the first step's detail.
    None for a trace saved before this field existed. Cue words come from
    the fixed lists in config.py; the request text is never shown here."""
    try:
        info = (trace.steps[0].detail or {}).get("complexity")
    except (IndexError, AttributeError, TypeError):
        return None
    if not isinstance(info, dict):
        return None

    def part(name):
        block = info.get(name)
        block = block if isinstance(block, dict) else {}
        cues = block.get("cues")
        return {"label": str(block.get("label", NOT_RECORDED)),
                "uncertain": bool(block.get("uncertain")),
                "cues": ", ".join(map(str, cues)) if isinstance(
                    cues, list) and cues else "none"}

    features = info.get("features")
    return {
        "level": str(info.get("level", NOT_RECORDED)),
        "level_text": LEVEL_TEXT.get(info.get("level"),
                                     "Unknown level (shown as recorded)"),
        "status": str(info.get("status", NOT_RECORDED)),
        "reasoning": part("reasoning"), "retrieval": part("retrieval"),
        "tool": bool(info.get("calculation_tool")),
        "uncertain": [str(u) for u in info.get("uncertain") or []],
        "features": [{"feature": str(k), "count": str(v)} for k, v in
                     (features.items() if isinstance(features, dict)
                      else [])],
        "calibrated_confidence": NOT_MEASURED, "accuracy": NOT_MEASURED}


def estimator_status_rows() -> list:
    """(what, status, note) for the Evaluation page. Nothing here is a
    measurement."""
    blockers = router.training_blockers()
    first = (
        ("Complexity estimator", "Trained classifiers, not validated",
         "MiniLM embedding and 8 counts, logistic regression.")
        if ESTIMATORS else
        ("Complexity estimator", "Heuristic rules, not validated",
         "Cue lists in config.py, written without labelled data."))
    return [
        first,
        ("Trained classifier", "In use",
         "fitted at start-up on the train split; most labels are guesses "
         "from the source dataset") if ESTIMATORS else
        ("Trained classifier", "Not in use",
         "; ".join(blockers[:3]) if blockers else
         "off by default; start with --classifiers to use them"),
        ("Classification accuracy", NOT_MEASURED,
         "needs approved independent labels"),
        ("Calibrated confidence", NOT_MEASURED,
         "uncertainty flags are not probabilities"),
        ("Earlier inspected agreement (43 of 45 reasoning)",
         "Not independent evidence",
         "those examples were inspected, so they cannot validate "
         "anything")]


# ------------------------------------------ paired evaluation view
PAIRED_FORMAT = "neuroroute-paired-eval/1"


def _mean(block) -> str:
    """'1.25' from a stats block, or NOT MEASURED. Never zero for empty."""
    try:
        return NOT_MEASURED if block["mean"] is None else f"{block['mean']:g}"
    except (KeyError, TypeError):
        return NOT_MEASURED


def _counts(mapping) -> str:
    if not isinstance(mapping, dict) or not mapping:
        return "-"
    return ", ".join(f"{k}: {v}" for k, v in sorted(
        mapping.items(), key=lambda kv: str(kv[0])))


def paired_view(report) -> tuple:
    """(view, problem). Structural, latency and quality rows are kept in
    separate tables, so one cannot be mistaken for another. Reads the
    report as stored; invents nothing."""
    if not isinstance(report, dict) or report.get("format") != PAIRED_FORMAT:
        return None, "not a paired evaluation report"
    arms = [a for a in report.get("arms", []) if isinstance(a, str)]
    summary = report.get("arm_summary", {})
    structural, latency, quality = [], [], []
    for arm in arms:
        s = summary.get(arm)
        if not isinstance(s, dict):
            structural.append({"arm": arm, "eligible": "-",
                               "completed": "-", "errors": "-",
                               "not run": "-"})
            continue
        structural.append({
            "arm": arm, "eligible": str(s.get("eligible")),
            "completed": str(s.get("completed")),
            "errors": str(s.get("errors")),
            "not run": str(s.get("not_run")),
            "model calls (mean)": _mean(s.get("model_calls")),
            "tool calls (mean)": _mean(s.get("tool_calls")),
            "nodes run (mean)": _mean(s.get("nodes_run")),
            "escalations (mean)": _mean(s.get("escalations")),
            "routes": _counts(s.get("routes")),
            "outcomes": _counts(s.get("outcomes")),
            "budget terminations": _counts(
                s.get("budget_terminations")) if s.get(
                    "budget_terminations") else "none"})
        measured = s.get("measured_latency") or {}
        estimated = s.get("estimated_latency") or {}
        valid = measured.get("valid_samples") or 0
        latency.append({
            "arm": arm,
            "measured latency (mean ms)": _mean(measured.get("ms"))
            if valid else NOT_MEASURED,
            "valid real samples": f"{valid} of "
                                  f"{measured.get('of_completed', '-')}",
            "what the runs used": _counts(measured.get("bases")),
            "estimated latency (mean ms)": _mean(estimated.get("ms"))
            if estimated.get("n_estimated") else NOT_MEASURED})
        q = s.get("quality") or {}
        quality.append({
            "arm": arm, "answer quality": (
                f"{q['value']:.0%} ({q['k']} of {q['n']})"
                if q.get("status") == "measured" and q.get("value")
                is not None else NOT_MEASURED),
            "why": str(q.get("why") or "")})
    pairs = report.get("pairs") or {}
    difference = []
    for arm, d in (report.get("structural_difference") or {}).items():
        if isinstance(d, dict):
            difference.append({
                "baseline": arm, "pairs": str(d.get("pairs")),
                "model calls: baseline minus adaptive": _mean(
                    d.get("model_calls_baseline_minus_adaptive")),
                "nodes: baseline minus adaptive": _mean(
                    d.get("nodes_baseline_minus_adaptive")),
                "meaning": str(d.get("label"))})
    return {
        "components": str(report.get("components")),
        "scripted_or_fake": any(
            "real" != basis for s in summary.values()
            if isinstance(s, dict)
            for basis in ((s.get("measured_latency") or {}).get(
                "bases") or {})),
        "pairs": {k: pairs.get(k) for k in (
            "eligible", "completed", "incomplete")},
        "incomplete_ids": list(pairs.get("incomplete_ids") or []),
        "structural": structural, "latency": latency, "quality": quality,
        "difference": difference,
        "definitions": dict(report.get("arm_definitions") or {}),
        "conditions": list(report.get("conditions") or []),
        "improvement": str((report.get("claims") or {}).get(
            "improvement_over_fixed_pipeline", NOT_MEASURED))}, None


def read_paired_report():
    """(report, problem) from results/paired/structural_demo.json."""
    return read_result_file(config.PAIRED_REPORT_PATH)


# ------------------------------------------------ configuration view
def configuration_report(live: bool, nli_on: bool) -> dict[str, list]:
    """(setting, value, note) rows by section, read from config.py. Nothing
    here can be edited from the page, and no secret is read or shown."""
    profile = config.PROFILES[config.DEFAULT_PROFILE]
    switches = config.spending_switches()
    return {
        "Spending and live access": [
            ("Billing", "never enabled", "project rule: total API budget "
             "is INR 0"),
            ("Live calls switch", "on" if switches["live_calls"] else "off",
             "off by default"),
            ("Approved live models", switches["approved_models"] or "none",
             "empty until you approve a model"),
            ("Daily call cap", switches["daily_cap"]
             if switches["daily_cap"] is not None else "not set (all live "
             "calls blocked)", ""),
            ("Minimum seconds between live calls",
             switches["min_interval_s"],
             "provisional, not a verified quota"),
            ("This server", "live" if live else "offline demonstration",
             "fixed when the server starts (--live)"),
        ],
        f"Execution budgets ({config.DEFAULT_PROFILE} profile)": [
            ("max_calls", profile["max_calls"], "model calls per request"),
            ("max_seconds", profile["max_seconds"], "per request"),
            ("max_escalations", profile["max_escalations"], ""),
            ("top_k", profile["top_k"], "passages per search"),
            ("MAX_EXECUTION_STEPS", config.MAX_EXECUTION_STEPS,
             "backstop on recorded steps"),
            ("MAX_VERIFIER_CALLS", config.MAX_VERIFIER_CALLS, ""),
        ],
        "Acceptance and evidence": [
            ("ACCEPTED bars (low / high risk)", f"{config.BARS['low']} / "
             f"{config.BARS['high']}", "the Wilson lower bound must reach it"
             if config.ACCEPTANCE_POLICY == "wilson_lower"
             else "the observed correct rate must reach it"),
            ("MIN_GROUP_N", config.MIN_GROUP_N,
             "calibration cases needed per group"),
            ("Evidence check", "on" if nli_on else "OFF",
             "off unless the server starts with --nli"),
            ("NLI_ENTAIL / NLI_CONTRA", f"{config.NLI_ENTAIL} / "
             f"{config.NLI_CONTRA}", "starting values, not frozen"),
        ],
        "Risk gate": similarity_rows(load_similarity()),
        "Models": [
            (key, value, "unverified candidate, not approved")
            for key, value in config.MODELS.items()],
    }


def budget_use(trace: config.Trace) -> list[dict]:
    """How much of each limit one request used, from its own trace."""
    graph = trace.graph
    rows = []
    calls = trace.totals.get("model_calls")
    ms = trace.totals.get("ms")
    if graph is not None:
        rows.append(("Model calls", calls, graph.max_calls))
        rows.append(("Time (seconds)", None if ms is None else ms / 1000.0,
                     graph.max_seconds))
        rows.append(("Escalations", len(trace.escalations),
                     graph.max_escalations))
    rows.append(("Recorded steps", len(trace.steps),
                 config.MAX_EXECUTION_STEPS))
    return [{"limit": name, "used": used, "allowed": allowed,
             "share": (None if used is None or not allowed
                       else min(1.0, used / allowed))}
            for name, used, allowed in rows]


def timeline_data(runs) -> list[dict]:
    """Rows for the timeline chart: only records that ran."""
    return [{"node": config.node_label(r.kind), "attempt": r.attempt,
             "status": r.status, "start": r.started_ms,
             "end": r.started_ms + r.ms, "ms": r.ms,
             "row": f"a{r.attempt} · {config.node_label(r.kind)}"}
            for r in runs if r.attempt > 0]


# =====================================================================
# DASHBOARD PAGES. Each page is a function that reads the data layer
# above and draws it; navigation is st.navigation in main(). Seven pages
# in this one module, because the project allows exactly seven modules.
# =====================================================================
def _page_header(st, icon: str, title: str, caption: str) -> None:
    st.title(title, icon=icon)
    st.caption(caption)


def _request_badge(status) -> str:
    colour, icon = REQUEST_STYLE.get(status, ("gray", ":material/help:"))
    return f":{colour}-badge[{icon} {status}]"


def _node_badge(status) -> str:
    style = NODE_STYLE.get(status)
    if style is None:
        return f":gray-badge[{status}]"
    return f":{style[0]}-badge[{style[1]} {style[2]}]"


def _empty_state(st, message: str, where: str = "Playground") -> None:
    st.info(f"{message} Run a request in **{where}** first.",
            icon=":material/inbox:")


def shared_retriever(st):
    """(retriever, problem). Cached for the whole server. The first call
    opens the index and loads MiniLM; a failure is not cached."""
    @st.cache_resource
    def ready(kb_dir: str):
        return data_prep.HandbookRetriever()

    try:
        found = ready(str(config.KB_DIR))
    except Exception as exc:
        reason = (str(exc) if isinstance(exc, data_prep.RetrievalUnavailable)
                  else f"could not start ({type(exc).__name__})")
        st.session_state[RETRIEVER_KEY] = ("unavailable", reason)
        return UnavailableRetriever(reason), reason
    st.session_state[RETRIEVER_KEY] = ("loaded", None)
    return found, None


def shared_nli(st):
    """The evidence scorer object. Creating it loads nothing."""
    @st.cache_resource
    def evidence_model(folder: str):    # one load for the whole server
        return executor.LocalNLI(folder=folder)

    return evidence_model(str(executor.LocalNLI().folder))


# ------------------------------------------------------- 2. playground
def run_sources(trace: config.Trace, live: bool) -> list[tuple[str, str]]:
    """(node kind, what really did the work), only for nodes that ran."""
    names = {"retrieve": "real: MiniLM + ChromaDB search",
             "calc_tool": "real: calculator, no model",
             "format_check": "real: code check", "calc_check": "real: code "
             "check", "llm_small": "scripted reply" if not live else
             "live Gemini reply", "llm_large": "scripted reply" if not live
             else "live Gemini reply", "rewrite": "scripted reply" if not
             live else "live Gemini reply",
             "verify": "mock verifier" if not live else "live verifier"}
    seen: dict[str, str] = {}
    for run in trace.node_runs:
        if run.status not in (config.NODE_OK, config.NODE_FAILED)                 or run.kind in seen:
            continue       # skipped and not-reached nodes did no work
        if run.kind == "nli_check":
            seen[run.kind] = ("not connected" if run.output.get("code")
                              == "unavailable" or run.error else
                              "real: local evidence model")
        else:
            seen[run.kind] = names.get(run.kind, "unknown component")
    return [(config.node_label(k), v) for k, v in seen.items()]


def show_nodes(st, trace: config.Trace, live: bool) -> None:
    """The node-level part of a result, from the trace's own records."""
    st.subheader("Node-level execution")
    comp = composition_out(trace)
    if comp is None or not trace.node_runs:
        st.caption("This request has no node records (no graph was built, "
                   "or it was stored before they existed).")
        return
    nodes, states = merged_nodes(comp), node_states(trace.node_runs)
    st.mermaid_chart(
        graph_diagram(nodes, states),
        alt="Graph for this request, one box per node, coloured by its "
            "recorded status: " + ", ".join(
                f"{n['label']} {states[n['id']]['status']}"
                for n in nodes if n["id"] in states))
    st.dataframe(run_rows(trace.node_runs), hide_index=True,
                 alt="One row per node per attempt")
    sources = run_sources(trace, live)
    if sources:
        st.markdown("  ".join(
            f":{'green' if v.startswith('real') else 'orange'}-badge[{k}: "
            f"{v}]" for k, v in sources))
    st.caption(
        "Times are real wall-clock times in this process. "
        + ("Model replies are scripted, so model nodes take almost no time "
           "and say nothing about real model latency." if not live else
           "Model nodes include the network call."))


def playground() -> None:
    import streamlit as st

    live, nli_on = _mode()
    _page_header(st, ":material/terminal:", "Playground",
                 "Send one request through the real routing, graph "
                 "composition and execution code.")
    if live:
        st.warning(
            "LIVE MODE. Your question and the handbook passages found are "
            "sent to Google's Gemini free tier. Use fictional data only. "
            "No answer is verified.", icon=":material/cloud_upload:")
    elif nli_on:
        st.warning(
            "OFFLINE DEMONSTRATION with the local evidence check switched "
            "on. Model replies are scripted and were not written for this "
            "path, so some requests end differently or fail the check. No "
            "verifier is connected. Nothing here is a performance "
            "measurement.", icon=":material/warning:")
    else:
        st.warning(
            "OFFLINE DEMONSTRATION. Model replies are scripted and no "
            "evidence model or verifier is connected. Search is real (local "
            "MiniLM over the fictional Acme handbook only), but the scripted "
            "answers are not written from what it finds. Nothing here is a "
            "performance measurement.", icon=":material/warning:")

    retriever, reason = shared_retriever(st)
    if reason:
        st.error(f"RETRIEVAL UNAVAILABLE: {reason}")

    nli = None
    if nli_on:
        nli = shared_nli(st)
        if isinstance(retriever, UnavailableRetriever):
            st.error("The evidence check needs handbook search, so it is "
                     "off for now.")
        status_line = st.empty()
        status_line.caption(evidence_status(nli))

    with st.container(border=True):
        name = st.selectbox("Scenario", [*SCENARIOS, CUSTOM])
        scenario = SCENARIOS.get(name)
        if scenario and not live and not nli_on:
            st.caption(scenario.shows)
        question = st.text_area(
            "Question", scenario.question if scenario else "",
            key=f"q-{name}", height=80)
        upload = st.file_uploader(
            "Image (optional)",
            type=list(config.IMAGE_EXTENSIONS + config.AUDIO_EXTENSIONS),
            help=f"png, jpg or webp up to {config.MAX_IMAGE_MB} MB. Audio "
                 "files are accepted only to be refused: audio is not "
                 "supported.")
        if upload is not None:
            st.caption("Offline, the picture's printed text is read by "
                       "Windows and no answer model is called." if not live
                       else "LIVE: the picture itself is sent to Google.")
        run_clicked = st.button("Run", type="primary",
                                icon=":material/play_arrow:")
    if not run_clicked:
        last = st.session_state.get("nr_last_result")
        if last is not None:
            st.caption(f"Showing your last request ({last['label']}). "
                       "Press Run to send a new one.")
            show_result(st, last["trace"], last["passages"],
                        live=last["live"], problem=last["problem"])
        return
    if not question.strip():
        st.error("Type a question first.")
        return
    if nli is not None and not isinstance(retriever, UnavailableRetriever):
        with st.spinner("Loading the local evidence model..."):
            preload(nli)
        status_line.caption(evidence_status(nli))
        if nli.load_error is not None:
            st.error(evidence_status(nli))
    problem = None
    if upload is not None:
        try:
            with st.spinner("Reading the file..."):
                trace, passages, problem, read = run_upload(
                    question, upload.name, upload.getvalue(), live=live,
                    retriever=retriever, nli=nli)
        except Exception as exc:        # type name only
            st.error(f"The file could not be handled ({type(exc).__name__}).")
            return
        if trace.totals.get("image"):
            st.warning("Image content unverified.", icon=":material/image:")
        if read:
            with st.expander("Text read from the image (unverified)"):
                st.text(read)
    elif not live:
        trace, passages = run_demo(question, name, retriever, nli)
    else:
        try:
            with st.spinner("Calling Gemini..."):
                trace, passages, problem = run_live(question, retriever,
                                                    nli=nli)
        except Exception as exc:        # type name only
            st.error(f"Live mode could not start ({type(exc).__name__}).")
            return
    label = "Custom question" if name == CUSTOM else name
    remember(st.session_state, trace, label, live)
    st.session_state["nr_last_result"] = {
        "trace": trace, "passages": passages, "live": live,
        "problem": problem, "label": label}
    show_result(st, trace, passages, live=live, problem=problem)


# ----------------------------------------------------------- 1. overview
def page_overview() -> None:
    import pandas as pd
    import streamlit as st

    live, nli_on = _mode()
    _page_header(st, ":material/dashboard:", "Overview",
                 "What is ready, and what has actually run. Nothing here is "
                 "an estimate.")
    nli = shared_nli(st) if nli_on else None
    report = component_report(live, nli, st.session_state.get(RETRIEVER_KEY))

    st.subheader("System readiness")
    with st.container(border=True):
        for row in report:
            colour = KIND_STYLE.get(row["type"], "gray")
            st.markdown(f":{colour}-badge[{row['type']}] **{row['component']}"
                        f"** · {row['load status']}")
    real = sum(r["type"] == "Real" for r in report)
    st.caption(f"{real} of {len(report)} components are real and available. "
               "The rest are scripted, mocked, off, unavailable or not "
               "built. Details: Models & Components.")

    stored, note = load_stored_traces()
    session = st.session_state.get(HISTORY_KEY, [])
    st.subheader("Requests")
    with st.container(horizontal=True):
        st.metric("This session", len(session), border=True)
        st.metric("Stored in the trace database", len(stored), border=True,
                  help="Latest 25 rows of the trace table (live or "
                       "evaluation runs). Offline demo runs are not stored.")
    if note:
        st.caption(note)
    records = all_records(st.session_state, stored)
    if not records:
        _empty_state(st, "No request has run in this session and no trace "
                         "is stored.")
    else:
        stats = overview_stats(records)
        with st.container(horizontal=True):
            st.metric("Escalated", stats["escalated"], border=True)
            st.metric("Ended unverified",
                      stats["by_status"].get("RETURNED_UNVERIFIED", 0),
                      border=True)
            st.metric("Sent to a person",
                      stats["by_status"].get("HUMAN_REVIEW", 0), border=True)
            st.metric("Accepted", stats["by_status"].get("ACCEPTED", 0),
                      border=True)
        left, right = st.columns(2, gap="medium")
        with left:
            st.markdown("**Routing distribution (final graph)**")
            st.bar_chart(pd.DataFrame(
                {"graph": list(stats["by_graph"]),
                 "requests": list(stats["by_graph"].values())}),
                x="graph", y="requests", horizontal=True,
                alt="Number of requests per final graph")
        with right:
            st.markdown("**Outcomes**")
            st.bar_chart(pd.DataFrame(
                {"status": list(stats["by_status"]),
                 "requests": list(stats["by_status"].values())}),
                x="status", y="requests", horizontal=True,
                alt="Number of requests per outcome")
        if stats["without_node_runs"]:
            st.caption(f"{stats['without_node_runs']} of these traces have "
                       "no per-node records (stored before they existed).")
        st.subheader("Latency")
        if stats["timing"]:
            st.dataframe(
                [{"source": src, "requests timed": t["n"],
                  "fastest": format_ms(t["min"]),
                  "median": format_ms(t["median"]),
                  "slowest": format_ms(t["max"])}
                 for src, t in stats["timing"].items()],
                hide_index=True, alt="Request wall time by source")
            st.caption("Whole-request wall time as recorded on each trace. "
                       "For this session's offline runs the model replies "
                       "are scripted, so this is the pipeline's own time, "
                       "not model latency.")
        else:
            st.caption(f"{NOT_MEASURED}: no trace recorded a wall time.")
        st.subheader("Node timing evidence")
        evidence = node_timing_rows(records)
        if evidence:
            st.dataframe(evidence, hide_index=True,
                         alt="Node timings by kind of component")
            st.caption("Only timings from real components, and only once "
                       f"there are {config.MIN_REAL_TIMINGS} of them, are "
                       "used for a latency estimate. Scripted and fake "
                       "timings are shown for transparency and are never "
                       "model latency.")
        else:
            st.caption(f"{NOT_MEASURED}: no node record has a timing yet.")

    st.subheader("Measured and not measured")
    gaps = evaluation_gaps()
    st.dataframe(
        [{"measurement": "Requests run in this session",
          "status": "measured", "why": "counted from this session's history"},
         *({"measurement": g["measurement"], "status": g["status"],
            "why": g["why"]} for g in gaps)],
        hide_index=True, alt="Which measurements exist")


# ----------------------------------------------- 3. live graph explorer
def _inspect_node(st, nodes: list[dict], runs) -> None:
    ids = [n["id"] for n in nodes]
    chosen = st.selectbox("Inspect a node", ids, key="gx_node",
                          format_func=lambda i: next(
                              (f"{n['label']} ({n['kind']})" for n in nodes
                               if n["id"] == i), i))
    mine = [r for r in runs if r.node == chosen]
    node = next(n for n in nodes if n["id"] == chosen)
    st.caption(f"Depends on: {', '.join(node['needs']) or 'nothing'}. "
               f"Plan: {'planned' if node['planned'] else 'added by escalation'}"
               ".")
    if not mine:
        st.caption("No record for this node in this request.")
        return
    st.dataframe(run_rows(mine), hide_index=True,
                 alt=f"Records of the {node['label']} node")
    with st.expander("Input and output summaries"):
        st.json([{"attempt": r.attempt, "status": r.status,
                  "input": r.input, "output": r.output,
                  "error": r.error, "reason": r.reason} for r in mine])


def page_graph_explorer() -> None:
    import streamlit as st

    _page_header(st, ":material/account_tree:", "Live Graph Explorer",
                 "The graph the backend composed, drawn from the trace: "
                 "nodes, dependencies, canonical order and what happened "
                 "to each node.")
    stored, _ = load_stored_traces()
    records = [r for r in all_records(st.session_state, stored)
               if r["trace"].graph is not None]
    catalogue = node_catalogue().graphs
    views = ["A request", "Catalogue"]
    view = st.segmented_control(
        "Show", views, default=views[0] if records else views[1],
        key="gx_view", help="A request: the graph composed for one request "
        "and what happened to it. Catalogue: the graphs the backend can "
        "build.") or views[1]

    if view == "Catalogue":
        graph = st.selectbox(
            "Graph", catalogue, key="gx_graph",
            format_func=lambda g: f"{g.name} ({g.id})")
        nodes = [{"id": n.id, "kind": n.kind, "label": n.label,
                  "needs": list(n.needs), "planned": True}
                 for n in graph.nodes]
        with st.container(horizontal=True):
            st.metric("Graph", graph.name, border=True)
            st.metric("Built by", "preset list" if graph.preset
                      else "the composer only", border=True)
            st.metric("Nodes", len(nodes), border=True)
        st.mermaid_chart(graph_diagram(nodes),
                         alt=f"{graph.name}: " + " then ".join(
                             n["label"] for n in nodes))
        st.dataframe(node_table(nodes), hide_index=True,
                     alt="Nodes of this graph in canonical order")
        st.caption("Built by router.build_nodes, the code the executor "
                   "uses, and ordered by config.NODE_ORDER. Nothing has run: "
                   "boxes are not coloured. Open a request to see statuses.")
        unknown = [n["kind"] for n in nodes
                   if n["kind"] not in config.NODE_KINDS]
        if unknown:
            st.warning("Unknown node kind: " + ", ".join(unknown))
        return

    if not records:
        _empty_state(st, "No request with a graph is available.")
        return
    record = st.selectbox("Request", records, key="gx_record",
                          format_func=record_title)
    trace = _without_question(record["trace"])
    comp = composition_out(trace)
    nodes = merged_nodes(comp)
    states = node_states(trace.node_runs) if trace.node_runs else None
    summary = trace_summary(record)
    with st.container(horizontal=True):
        st.metric("Selected graph", summary["graph"] or "-", border=True)
        st.metric("Final graph", summary["final_graph"] or "-", border=True)
        st.metric("Composition", comp.mode, border=True)
        st.metric("Nodes", f"{len(comp.nodes)} planned, "
                  f"{sum(not n['planned'] for n in nodes)} added",
                  border=True)
    st.markdown(f"{_request_badge(trace.status)}  reason "
                f"`{summary['reason'] or NOT_RECORDED}`")
    if trace.decision is not None:
        d = trace.decision
        st.caption(f"Route: reasoning {d.reasoning}, retrieval "
                   f"{d.retrieval}, risk {d.risk}. {routing_method()}")
    if states is None:
        st.info("This trace has no per-node records, so only the plan is "
                "drawn. Boxes are not coloured.",
                icon=":material/history:")
    else:
        st.markdown("  ".join(_node_badge(s) for s in NODE_STYLE)
                    + "  :gray-badge[Planned: nothing recorded]")
    unknown = [n["kind"] for n in nodes if n["kind"] not in config.NODE_KINDS]
    if unknown:
        st.warning("Unknown node kind, shown as recorded: "
                   + ", ".join(unknown))
    st.mermaid_chart(
        graph_diagram(nodes, states),
        alt="Graph composed for this request: " + " then ".join(
            n["label"] for n in nodes))
    st.dataframe(node_table(nodes, states), hide_index=True,
                 alt="Nodes of this request in canonical order")
    st.caption("An arrow means: the node at its tail must finish first. "
               "Colour is the status of the node's last record; x2 means it "
               "ran twice because of an escalation, and \"failed 1 "
               "earlier\" means an earlier attempt failed.")
    _inspect_node(st, nodes, trace.node_runs)


# --------------------------------------------------- 4. execution traces
def page_traces() -> None:
    import altair as alt
    import pandas as pd
    import streamlit as st

    _page_header(st, ":material/timeline:", "Execution Traces",
                 "Every request as recorded: per-node start and duration, "
                 "escalations and why it stopped.")
    before = st.session_state.get("tr_before")
    stored, unreadable, note, next_before = load_trace_page(before=before)
    held = {r["trace"].request_id
            for r in st.session_state.get(HISTORY_KEY, [])}
    stored = [r for r in stored if r["trace"].request_id not in held]
    records = (all_records(st.session_state, stored) if before is None
               else stored)
    if unreadable:
        st.warning(f"{note} Rows: " + ", ".join(r["key"] for r in unreadable),
                   icon=":material/broken_image:")
    elif note:
        st.caption(note)
    if before is not None or next_before is not None:
        pager = st.container(horizontal=True, vertical_alignment="center")
        if pager.button("Newest", disabled=before is None, key="tr_newest"):
            st.session_state.pop("tr_before", None)
            st.rerun()
        if pager.button("Older", disabled=next_before is None,
                        key="tr_older"):
            st.session_state["tr_before"] = next_before
            st.rerun()
        pager.caption("Showing older stored traces." if before is not None
                      else "Showing the newest traces.")
    if not records:
        _empty_state(st, note if read_failed(note) else
                     "No readable trace on this page."
                     if unreadable or before is not None else
                     "No trace is available: nothing has run in this "
                     "session and the trace database is empty.")
        return
    top = st.container(horizontal=True, vertical_alignment="bottom")
    record = top.selectbox("Request", records, key="tr_record",
                           format_func=record_title)
    if top.button("Clear this session's history", icon=":material/delete:",
                  disabled=not st.session_state.get(HISTORY_KEY)):
        st.session_state[HISTORY_KEY] = []
        st.session_state.pop("nr_last_result", None)
        st.rerun()
    if record.get("damaged"):
        st.warning("Damaged parts of this stored record were left out: "
                   + ", ".join(record["damaged"]))
    try:
        _trace_body(st, alt, pd, record, records)
    except Exception as exc:  # noqa: BLE001 - say so, never a traceback
        st.error("The rest of this trace cannot be shown: the stored record "
                 f"is damaged ({type(exc).__name__}).")


def _trace_body(st, alt, pd, record: dict, records: list[dict]) -> None:
    trace = _without_question(record["trace"])
    summary = trace_summary(record)

    with st.container(horizontal=True):
        st.metric("Final graph", summary["final_graph"] or "-", border=True)
        st.metric("Wall time", format_ms(summary["ms"]), border=True)
        st.metric("Escalations", summary["escalations"], border=True)
        st.metric("Model calls", _known(summary["model_calls"]), border=True)
        st.metric("Node records", summary["node_runs"], border=True)
    st.markdown(f"{_request_badge(trace.status)}  "
                f"{STATUS_MEANING.get(trace.status, '')}")
    st.caption(f"Termination reason: `{summary['reason'] or NOT_RECORDED}`. "
               f"Source: {record['source']}"
               f"{' (' + record['mode'] + ')' if record.get('mode') else ''}.")

    runs = trace.node_runs
    st.subheader("Timeline")
    data = timeline_data(runs)
    if not runs:
        st.info("This trace was stored before per-node records existed, so "
                "there is no node timeline. The recorded steps are below.",
                icon=":material/history:")
    elif not data:
        st.caption("No node ran in this request.")
    else:
        frame = pd.DataFrame(data)
        colours = alt.Scale(domain=list(NODE_STYLE),
                            range=[s[4] for s in NODE_STYLE.values()])
        base = alt.Chart(frame).encode(
            y=alt.Y("row:N", sort=list(dict.fromkeys(frame["row"])),
                    title=None),
            color=alt.Color("status:N", scale=colours,
                            legend=alt.Legend(title="Status")),
            tooltip=["node", "attempt", "status", "start", "ms"])
        chart = (base.mark_bar(height=14).encode(
            x=alt.X("start:Q", title="milliseconds from the start of "
                    "execution"), x2="end:Q")
                 + base.mark_tick(thickness=3, height=20).encode(
                     x="start:Q"))
        st.altair_chart(chart, alt="Timeline of node runs: start and end "
                        "of each node in each attempt")
        st.caption("A tick marks the start. Nodes that take well under a "
                   "millisecond show only as a tick. Rows are attempts "
                   "(a1 = first answer).")
        st.subheader("Node records")
        st.dataframe(run_rows(runs), hide_index=True,
                     alt="Node records of this request")
        skipped = [r for r in runs if r.attempt == 0]
        if skipped:
            st.caption(f"{len(skipped)} node(s) never ran: the request "
                       "ended first. They show as Not reached.")

    st.subheader("Answer attempts")
    attempts = attempt_view(trace, tuple(record.get("damaged") or ()))
    if attempts["recorded"]:
        st.dataframe([{
            "attempt": a["attempt"], "state": a["state"].replace("_", " "),
            "graph": a["graph"] or NOT_RECORDED,
            "path": " > ".join(a["path"]),
            "ended by": a["ended_by"] or "-",
            "failed checks": ", ".join(
                f"{x['check']}: {x['code']}" for x in a["failures"]) or "-"}
            for a in attempts["attempts"]], hide_index=True,
            alt="What each answer attempt did")
    else:
        st.caption(f"Attempts: {NOT_RECORDED}.")
    if attempts["between_attempts"]:
        st.dataframe([{
            "after attempt": b["after_attempt"], "step": b["kind"],
            "state": b["state"].replace("_", " ")}
            for b in attempts["between_attempts"]], hide_index=True,
            alt="Steps taken between answer attempts")
    with st.expander("Stored events and diagnostics"):
        st.caption(f"Request id: `{trace.request_id}` · started: "
                   f"{trace.started_at or NOT_RECORDED}")
        events = event_view(trace)
        if events["recorded"]:
            st.dataframe([{
                "seq": e.get("seq"), "ms": e.get("t_ms"),
                "type": e.get("type"), "node": e.get("kind") or "-"}
                for e in events["items"]], hide_index=True,
                alt="Execution events in order")
        else:
            st.caption(f"Events: {NOT_RECORDED}.")
        found = diagnostics_view(trace)
        if found:
            st.json(redact(found))
        else:
            st.caption(f"Diagnostics: {NOT_RECORDED}.")

    st.subheader("Escalations")
    if trace.escalations:
        st.table([{**{k: _plain(v) for k, v in row.items()},
                   "state": e["state"].replace("_", " ")}
                  for row, e in zip(escalation_rows(trace),
                                    attempts["escalations"])],
                 alt="Recorded escalations")
    else:
        st.caption("No escalation was recorded.")

    st.subheader("Recomposition decisions")
    decisions = trace.totals.get("recomposition")
    if decisions:
        st.dataframe(recomposition_rows(decisions), hide_index=True,
                     alt="How the path was reconsidered after a failure")
        st.caption("Each row is one decision by the planner: a validated "
                   "next path, or a stop and why. Estimated latency "
                   "played no part.")
    else:
        st.caption("No recomposition was recorded: the first path was "
                   "kept, or this trace was stored before they were "
                   "recorded.")

    if trace.steps and not runs:
        st.subheader("Recorded steps")
        st.dataframe(step_details(trace, record.get("mode") == "live"),
                     hide_index=True, alt="Recorded execution steps")

    st.subheader("Budget used")
    for row in budget_use(trace):
        if row["share"] is None:
            st.caption(f"{row['limit']}: {NOT_RECORDED} (allowed "
                       f"{row['allowed']})")
        else:
            st.progress(row["share"], text=f"{row['limit']}: "
                        f"{row['used']:.4g} of {row['allowed']}")
    st.subheader("Resources: estimate and measurement")
    view = resource_view(trace, records)
    if view["counts"]:
        st.dataframe(view["counts"], hide_index=True,
                     alt="Planned counts against measured counts")
    else:
        st.caption(f"Planned counts: {NOT_RECORDED} (this trace has no "
                   "estimate).")
    latency = view["latency"]
    if latency["complete"]:
        st.metric("Latency estimate, first attempt",
                  format_ms(latency["total_ms"]), border=True,
                  help="Median real timing of each node, summed.")
    else:
        missing = ", ".join(config.node_label(k) for k in latency["missing"]
                            ) or "no node"
        st.metric("Latency estimate, first attempt", NOT_MEASURED,
                  border=True)
        st.caption(f"Not enough real timings for: {missing}. At least "
                   f"{latency['min_samples']} real samples of each node "
                   "are needed. Scripted, fake and unlabelled timings are "
                   "never used.")
    if view["latency_rows"]:
        st.dataframe(view["latency_rows"], hide_index=True,
                     alt="Estimated and measured time per node")
    st.caption("An estimate is not a measurement and does not change how "
               "a request is routed.")
    st.download_button(
        "Export trace view (JSON)", trace_export(record),
        file_name=f"neuroroute-trace-{trace.request_id[:8]}.json",
        mime="application/json", icon=":material/download:",
        help="Statuses, counts, codes and times only. It contains no "
             "question, answer or passage text.")


# ------------------------------------------- 5. models and components
def page_components() -> None:
    import importlib.metadata as metadata
    import streamlit as st

    live, nli_on = _mode()
    _page_header(st, ":material/memory:", "Models & Components",
                 "What this server has, and what it has really loaded. "
                 "Files on disk are not counted as loaded.")
    if st.button("Check handbook search now", icon=":material/search:",
                 help="Opens the index and loads the MiniLM model from "
                      "this computer. It takes a few seconds the first "
                      "time. Nothing is downloaded."):
        with st.spinner("Loading handbook search..."):
            shared_retriever(st)
    nli = shared_nli(st) if nli_on else None
    report = component_report(live, nli, st.session_state.get(RETRIEVER_KEY))

    counts = Counter(r["type"] for r in report)
    with st.container(horizontal=True):
        for kind in KIND_STYLE:
            if counts.get(kind):
                st.metric(kind, counts[kind], border=True)
    st.dataframe(report, hide_index=True,
                 alt="Every component, its type and its load status")
    with st.expander("What the types mean", icon=":material/help:"):
        st.markdown(
            "- **Real**: code or a model that does the work here.\n"
            "- **Scripted**: replies read from a fixed script.\n"
            "- **Mock**: a stand-in that checks nothing.\n"
            "- **Off**: exists but switched off.\n"
            "- **Unavailable**: cannot be used now (a limit, a missing "
            "file or no approval).\n"
            "- **Untested**: reachable, but its output has not been "
            "measured.\n"
            "- **Not built**: no such component exists yet.")
    st.subheader("Files on this computer")
    folders = sorted(p.name for p in Path(config.MODELS_DIR).glob("models--*")
                     ) if Path(config.MODELS_DIR).is_dir() else []
    st.dataframe([{"model folder": f, "state": "on disk, not necessarily "
                   "loaded"} for f in folders] or
                 [{"model folder": NOT_RECORDED, "state": "none found"}],
                 hide_index=True, alt="Model folders on disk")
    st.subheader("Packages")
    versions = []
    for name in ("streamlit", "torch", "transformers",
                 "sentence-transformers", "chromadb", "fastapi"):
        try:
            versions.append({"package": name,
                             "version": metadata.version(name)})
        except metadata.PackageNotFoundError:
            versions.append({"package": name, "version": "not installed"})
    st.dataframe(versions, hide_index=True, alt="Installed package versions")
    st.caption("A torch version ending in +cpu has no GPU support, so no "
               "model runs on the graphics card here.")
    st.subheader("This computer")
    if st.button("Check this computer's resources", icon=":material/memory:",
                 help="Reads the processor count, memory and graphics card "
                      "name. Nothing is installed or sent anywhere."):
        st.session_state[MACHINE_KEY] = {
            "at": time.time(), "info": executor.machine_resources()}
    found = st.session_state.get(MACHINE_KEY)
    if found is None:
        st.caption(f"{NOT_MEASURED} yet: press the button to read them.")
    else:
        st.dataframe(machine_rows(found["info"]), hide_index=True,
                     alt="Resources of this computer")
        st.caption("Measured when the button was pressed "
                   f"({time.strftime('%H:%M:%S', time.localtime(found['at']))}"
                   "). Free memory changes.")


# ------------------------------------------------------- 6. evaluation
def _rate(item) -> str:
    """'50% (15 of 30), 95% interval 33% to 67%' from a metrics entry."""
    try:
        low, high = item["wilson_95"]
        return (f"{item['value']:.0%} ({item['k']} of {item['n']}), "
                f"95% interval {low:.0%} to {high:.0%}")
    except (KeyError, TypeError, ValueError):
        return NOT_RECORDED


# ------------------------------------------ results page (spec 11.2)
NOT_MEASURED_TEXT = "NOT MEASURED"
PIPELINE_NAMES = {"always_small": "Always-small", "always_large":
                  "Always-large", "fixed_full": "Always-full",
                  "adaptive": "NeuroRoute"}


def _figure(block, scale: float = 1.0, digits: int = 1):
    """A number from the report, or NOT MEASURED. Never zero by default."""
    return (NOT_MEASURED_TEXT if not isinstance(block, (int, float))
            else round(block * scale, digits))


def _share(block) -> str:
    text = _rate(block) if isinstance(block, dict) else NOT_RECORDED
    return NOT_MEASURED_TEXT if text == NOT_RECORDED else text


def final_results(report: dict) -> dict:
    """The tables of spec 11.2, from results/final/metrics.json only."""
    summary = report.get("arm_summary", {})
    ours = report.get("neuroroute", {})
    run = report.get("final", {})
    pipelines, points, groups = [], [], []
    for arm, row in summary.items():
        name = PIPELINE_NAMES.get(arm, arm)
        quality = row.get("quality", {})
        measured = quality.get("status") == "measured"
        timing = (row.get("measured_latency") or {}).get("ms") or {}
        cost = (row.get("calculated_cost_usd") or {}).get("mean")
        pipelines.append({
            "pipeline": name,
            "completed": f"{row.get('completed')} of {row.get('eligible')}",
            "accuracy": _share(quality) if measured else NOT_MEASURED_TEXT,
            "mean ms": _figure(timing.get("mean")),
            "median ms": _figure(timing.get("median")),
            "p95 ms": _figure(timing.get("p95")),
            "shadow cost per 100 (USD)": _figure(cost, 100, 4)})
        if measured and isinstance(cost, (int, float)):
            low, high = quality["wilson_95"]
            points.append({"pipeline": name, "cost per 100 (USD)": cost * 100,
                           "accuracy": quality["value"], "low": low,
                           "high": high})
        for group, found in row.get("accuracy_by_spec_group", {}).items():
            groups.append({"group": group, "pipeline": name,
                           "accuracy": found["value"],
                           "counts": f"{found['k']} of {found['n']}"})

    differences = []
    for arm, row in report.get("paired_differences", {}).items():
        for key, label in (("accuracy", "accuracy"),
                           ("calculated_cost_usd", "shadow cost (USD)")):
            found = row.get(key) or {}
            if found.get("difference") is None:
                continue
            low, high = found["interval_95"]
            differences.append({
                "NeuroRoute minus": PIPELINE_NAMES.get(arm, arm),
                "figure": label, "difference": found["difference"],
                "95% interval": f"{low} to {high}", "pairs": found["n"],
                "interval includes zero": "yes" if low <= 0 <= high
                else "no"})

    reliability = []
    for group, row in ours.get("reliability_against_test", {}).items():
        calibration = row.get("calibration")
        reliability.append({
            "group": group, "answers": row.get("answers"),
            "calibration": (
                f"{calibration.get('k')} of {calibration.get('n')}"
                if isinstance(calibration, dict) else str(calibration)),
            "test": _share(row.get("test"))})

    gate = ours.get("risk_gate", {})
    overall = gate.get("overall") or {}
    return {
        "caption": f"{run.get('result_kind', 'unlabelled run')}. Commit "
                   f"{run.get('commit') or 'not recorded'}, run "
                   f"{run.get('run_date_utc') or 'date not recorded'}.",
        "real": run.get("real_components") is True,
        "pipelines": pipelines, "differences": differences,
        "points": points, "groups": groups, "reliability": reliability,
        "risk": [] if not overall else [{
            "TP": overall.get("tp"), "FP": overall.get("fp"),
            "FN": overall.get("fn"),
            "precision": _share(overall.get("precision")),
            "recall": _share(overall.get("recall"))}],
        "categories": [{"category": name, **counts} for name, counts in
                       gate.get("per_category_counts", {}).items()],
        "high_risk": ours.get("high_risk_by_label", {}),
        "rescue": _share(ours.get("escalation", {}).get("rescue_rate")),
        "escalated": ours.get("escalation", {}).get("escalated"),
        "pending": run.get("runs_needing_a_person")}


def show_final_results(st) -> None:
    """Results page. It reads one file and computes nothing new."""
    st.subheader("Final results")
    report, problem = read_result_file(FINAL_METRICS)
    if not isinstance(report, dict):
        st.info("No final results yet."
                + ("" if problem is None or not FINAL_METRICS.is_file()
                   else f" {problem}"), icon=":material/hourglass_empty:")
        return
    view = final_results(report)
    if not view["real"]:
        st.error("This file was not produced by real models. It is NOT a "
                 "result.", icon=":material/warning:")
    st.caption(view["caption"])
    if view["pending"]:
        st.warning(f"{view['pending']} answers still need the author's "
                   "blind grading.", icon=":material/edit_note:")

    def table(title: str, rows: list, empty: str = NOT_MEASURED_TEXT):
        st.markdown(f"**{title}**")
        if rows:
            st.dataframe(rows, hide_index=True, alt=title)
        else:
            st.caption(empty)

    table("Pipelines", view["pipelines"])
    table("Paired 95% bootstrap differences", view["differences"])
    st.markdown("**Cost against accuracy**")
    if view["points"]:
        import altair as alt
        base = alt.Chart(alt.Data(values=view["points"])).encode(
            x=alt.X("cost per 100 (USD):Q"), color="pipeline:N")
        st.altair_chart(
            base.mark_point(filled=True, size=90).encode(
                y=alt.Y("accuracy:Q", scale=alt.Scale(domain=[0, 1])))
            + base.mark_rule().encode(y="low:Q", y2="high:Q"))
    else:
        st.caption(NOT_MEASURED_TEXT)
    st.markdown("**Accuracy by group**")
    if view["groups"]:
        import altair as alt
        st.altair_chart(alt.Chart(alt.Data(values=view["groups"])).mark_bar()
                        .encode(x="group:N", xOffset="pipeline:N",
                                y=alt.Y("accuracy:Q",
                                        scale=alt.Scale(domain=[0, 1])),
                                color="pipeline:N",
                                tooltip=["group:N", "pipeline:N",
                                         "counts:N"]))
    else:
        st.caption(NOT_MEASURED_TEXT)
    table("Reliability: calibration against test", view["reliability"],
          "No answer group had all checks passing.")
    table("Risk gate", view["risk"])
    table("Risk categories (counts only)", view["categories"], "None.")
    high = view["high_risk"]
    table("High-risk outcomes", [high] if high else [])
    st.markdown(f"**Escalation rescue rate:** {view['rescue']} "
                f"(escalated answers: {view['escalated']})")
    st.caption("A tuned routing table was not run (offline optimisation is "
               "deferred).")


def page_evaluation() -> None:
    import streamlit as st

    _page_header(st, ":material/monitoring:", "Evaluation",
                 "Results that exist in results/. Anything else is marked "
                 "NOT MEASURED.")
    show_final_results(st)
    st.subheader("Not measured")
    st.dataframe(evaluation_gaps(), hide_index=True,
                 alt="Measurements that have not been made")
    st.caption("There is no measured improvement over a fixed pipeline. "
               "No page here claims one.")

    st.subheader("Complexity estimator")
    st.dataframe([{"what": a, "status": b, "note": c}
                  for a, b, c in estimator_status_rows()],
                 hide_index=True, alt="Complexity estimator status")
    st.caption("Heuristic routing behaviour is not accuracy, and an "
               "uncertainty flag is not a calibrated confidence.")

    st.subheader("Paired structural comparison")
    paired, problem = read_paired_report()
    view, why = paired_view(paired) if paired is not None else (None, problem)
    if view is None:
        st.info(f"{why} No paired run has been recorded. Run `python "
                "evaluate.py paired-demo` (offline, scripted replies) to "
                "make one. Nothing on this page is measured until then.",
                icon=":material/compare_arrows:")
    else:
        st.warning(
            "STRUCTURAL comparison only. Components: "
            f"{view['components']}. "
            + ("Timings here are NOT real model latency. "
               if view["scripted_or_fake"] else "")
            + "Answer quality is NOT MEASURED, so a difference below says "
              "nothing about better or worse answers.",
            icon=":material/science:")
        with st.container(horizontal=True):
            st.metric("Eligible inputs", _known(view["pairs"]["eligible"]),
                      border=True)
            st.metric("Complete pairs", _known(view["pairs"]["completed"]),
                      border=True)
            st.metric("Incomplete pairs",
                      _known(view["pairs"]["incomplete"]), border=True)
        if view["incomplete_ids"]:
            st.caption("Incomplete pairs are kept, not dropped: "
                       + ", ".join(map(str, view["incomplete_ids"])))
        st.markdown("**Structure** (counts and routes)")
        st.dataframe(view["structural"], hide_index=True,
                     alt="Structural measures per arm")
        st.markdown("**Latency** (measured and estimated, kept apart)")
        st.dataframe(view["latency"], hide_index=True,
                     alt="Measured and estimated latency per arm")
        st.markdown("**Answer quality**")
        st.dataframe(view["quality"], hide_index=True,
                     alt="Answer quality per arm")
        if view["difference"]:
            st.markdown("**Structural difference on complete pairs**")
            st.dataframe(view["difference"], hide_index=True,
                         alt="Structural difference from the adaptive arm")
        st.caption(f"Improvement over a fixed pipeline: "
                   f"{view['improvement']}.")
        with st.expander("What each arm is, and how it was run",
                         icon=":material/info:"):
            for arm, text in view["definitions"].items():
                st.markdown(f"- **{arm}**: {text}")
            for line in view["conditions"]:
                st.markdown(f"- {line}")

    metrics, problem = read_result_file(DEV_METRICS)
    st.subheader("Development measurements")
    if metrics is None:
        st.warning(f"{problem} Run: python evaluate.py (development "
                   "measurements only).", icon=":material/warning:")
    else:
        st.warning(metrics.get("label", "Development measurements"),
                   icon=":material/science:")
        for caveat in metrics.get("caveats", []):
            st.caption(f"- {caveat}")
        gate = metrics.get("risk_gate", {})
        st.markdown("**Risk gate** (rules only; similarity layer "
                    f"{metrics.get('run', {}).get('similarity_risk_layer', '?')})")
        with st.container(horizontal=True):
            st.metric("Items", gate.get("n", NOT_RECORDED), border=True)
            st.metric("Recall (high-risk caught)",
                      f"{gate['recall']['value']:.0%}" if "recall" in gate
                      else NOT_RECORDED, border=True,
                      help=_rate(gate.get("recall")))
            st.metric("Precision", f"{gate['precision']['value']:.0%}"
                      if "precision" in gate else NOT_RECORDED, border=True,
                      help=_rate(gate.get("precision")))
            st.metric("Missed (false negatives)", gate.get("fn",
                                                           NOT_RECORDED),
                      border=True)
            st.metric("Wrongly flagged", gate.get("fp", NOT_RECORDED),
                      border=True)
        matrix = gate.get("confusion_matrix", {})
        if matrix:
            st.dataframe([{"actual": k, **v} for k, v in matrix.items()],
                         hide_index=True, alt="Risk gate confusion matrix")
        if "recall" in gate:
            st.caption("Recall: " + _rate(gate["recall"]) + ". The gate "
                       "missed about half of the high-risk items in this "
                       "small development set.")
        routing = metrics.get("keyword_routing_agreement", {})
        if routing:
            st.markdown("**Keyword routing against your labels**")
            st.dataframe([
                {"decision": decision, "items": group,
                 "agreement": _rate(block[group]["agreement"]),
                 "always saying the majority label": _rate(
                     block[group]["always_majority_label_would_agree"])}
                for decision, block in routing.items()
                if isinstance(block, dict)
                for group in ("all", "benign", "high") if group in block],
                hide_index=True, alt="Routing agreement by item group")
            st.caption(routing.get("note", ""))
        source = metrics.get("source_page_retrieval", {})
        if source:
            st.markdown("**Handbook search: expected source page**")
            st.dataframe([
                {"measure": "all expected pages in top 3",
                 "result": _rate(source.get(
                     "primary_all_expected_pages_in_top_k"))},
                {"measure": "any expected page in top 3",
                 "result": _rate(source.get(
                     "secondary_any_expected_page_in_top_k"))}],
                hide_index=True, alt="Source page retrieval")
        run = metrics.get("run", {})
        with st.expander("How these were produced", icon=":material/info:"):
            st.json({"language model calls": run.get(
                "calls_to_language_models"), "python": run.get("python"),
                "packages": run.get("packages"),
                "routing": run.get("reasoning_and_retrieval"),
                "retriever": run.get("retriever")})

    st.subheader("Diagnostics")
    nli, problem = read_result_file(NLI_DIAGNOSTIC)
    if nli is None:
        st.caption(problem)
    else:
        agree = nli.get("agreement", {})
        probe = nli.get("unrelated_passage_probe", {})
        st.markdown("**Local evidence model (NLI) on 30 hand-made pairs**")
        with st.container(horizontal=True):
            st.metric("Agrees with the expected label",
                      f"{agree.get('agree')} of {agree.get('of')}",
                      border=True)
            st.metric("Unrelated-passage vetoes",
                      f"{probe.get('vetoes')} of {probe.get('trials')}",
                      border=True, help="Contradictions reported against "
                      "passages that do not discuss the claim.")
            st.metric("Median time", f"{nli.get('inference_ms', {}).get('median')} ms",
                      border=True)
        st.dataframe([{"expected": k, "agree": v.get("agree"),
                       "of": v.get("of")}
                      for k, v in nli.get("by_expected_label", {}).items()],
                     hide_index=True, alt="NLI agreement by expected label")
        st.caption("A diagnostic, not a benchmark. It reports false "
                   "contradictions, which is why the evidence check stays "
                   "OFF by default.")
    risk_text, problem = read_result_file(RISK_DIAGNOSTIC)
    with st.expander("Why the risk gate missed 15 of 30 items",
                     icon=":material/search:"):
        if risk_text is None:
            st.caption(problem)
        else:
            st.markdown(risk_text)


# ------------------------------------------ 7. configuration and budgets
def page_configuration() -> None:
    import streamlit as st

    live, nli_on = _mode()
    _page_header(st, ":material/tune:", "Configuration & Budgets",
                 "The limits this server runs under, read from config.py. "
                 "Read-only.")
    st.info("Nothing can be changed from this page. The backend reads these "
            "values from config.py when it starts, and there is no "
            "supported way to change them while it runs. Loosening a limit "
            "is a code change that you review. No control here can enable "
            "paid API use.", icon=":material/lock:")
    for section, rows in configuration_report(live, nli_on).items():
        st.subheader(section)
        st.dataframe([{"setting": s, "value": str(v), "note": n}
                      for s, v, n in rows], hide_index=True,
                     alt=f"{section} settings")
    st.subheader("Safety controls")
    controls = [
        ("A high-risk request goes to a person", "always on", True),
        ("Nothing is ACCEPTED without calibration evidence",
         "reliability file present" if config.RELIABILITY_PATH.is_file()
         else "no reliability file: nothing can be ACCEPTED",
         not config.RELIABILITY_PATH.is_file()),
        ("Live API calls", "ON for this server" if live else "off",
         not live),
        ("Evidence check (NLI)", "on for this server" if nli_on else "off",
         not nli_on)]
    for name, state, safe in controls:
        st.markdown(f":{'green' if safe else 'orange'}-badge[{state}] {name}")

    st.subheader("Budget used by the latest request")
    session = st.session_state.get(HISTORY_KEY, [])
    if not session:
        _empty_state(st, "No request has run in this session.")
        return
    latest = session[0]
    st.caption(f"Request: {record_title(latest)}")
    for row in budget_use(latest["trace"]):
        if row["share"] is None:
            st.caption(f"{row['limit']}: {NOT_RECORDED}")
        else:
            st.progress(row["share"], text=f"{row['limit']}: "
                        f"{row['used']:.4g} of {row['allowed']}")


# ------------------------------------------------------------ the shell
PAGES = (       # (function name, title, icon, url path, section, help)
    ("page_overview", "Overview", ":material/dashboard:", "overview", "Run",
     "System readiness, request counts, routing distribution and which "
     "measurements exist."),
    ("playground", "Playground", ":material/terminal:", "playground", "Run",
     "Send one request through routing, graph composition and execution, "
     "then read the answer, its status and every node's result."),
    ("page_graph_explorer", "Live Graph Explorer",
     ":material/account_tree:", "graph", "Inspect",
     "The graph the backend composed for a request, with dependencies and "
     "per-node status, or the catalogue of graphs it can build."),
    ("page_traces", "Execution Traces", ":material/timeline:", "traces",
     "Inspect", "A timeline of node runs, escalations, the reason a "
     "request stopped and the budget it used."),
    ("page_components", "Models & Components", ":material/memory:",
     "components", "Inspect", "What is real, scripted, mocked, off, "
     "unavailable or not built, and what has really loaded."),
    ("page_evaluation", "Evaluation", ":material/monitoring:", "evaluation",
     "Measure", "Existing development results and diagnostics. Missing "
     "measurements are marked NOT MEASURED."),
    ("page_configuration", "Configuration & Budgets", ":material/tune:",
     "configuration", "Measure", "Read-only view of the spending switches, "
     "execution budgets and safety controls."),
)
DEFAULT_PAGE = "playground"     # the page the demo opens on


def build_pages(st) -> dict:
    sections: dict[str, list] = {}
    for func, title, icon, path, section, help_text in PAGES:
        sections.setdefault(section, []).append(st.Page(
            globals()[func], title=title, icon=icon, url_path=path,
            default=func == DEFAULT_PAGE, help=help_text))
    return sections


def _sidebar_status(st, live: bool, nli_on: bool) -> None:
    with st.sidebar:
        st.markdown("**NeuroRoute**")
        st.caption("Adaptive routing with an independent safety gate")
        if live:
            st.markdown(":red-badge[:material/cloud_upload: LIVE: sends "
                        "data to Gemini]")
        else:
            st.markdown(":orange-badge[:material/offline_bolt: Offline "
                        "demo: scripted replies]")
        if nli_on:
            st.markdown(":violet-badge[Evidence check on]")
        sim = load_similarity()
        if sim.state == router.SIM_ENABLED:
            st.markdown(":violet-badge[Similarity risk layer on: not validated]")
        elif sim.state == router.SIM_UNAVAILABLE:
            st.markdown(":red-badge[Similarity layer unavailable: rules only]")
        else:
            st.caption("Risk gate: rules only (similarity layer off).")
        st.caption(f"Requests this session: "
                   f"{len(st.session_state.get(HISTORY_KEY, []))}. "
                   "Billing: none.")


def main() -> None:
    import streamlit as st

    live, nli_on = _mode()
    if live:
        enable_live()
    st.set_page_config(page_title="NeuroRoute", layout="wide",
                       page_icon=":material/alt_route:")
    # Streamlit re-runs this file; the fitted pair is kept between runs.
    use_classifiers(sys.argv[1:], st.cache_resource(fitted_estimators))
    navigation = st.navigation(build_pages(st))
    _sidebar_status(st, live, nli_on)
    navigation.run()


# -------------------------------------------------------- local API
# For the browser front end. It only passes requests to run_demo() or
# run_live() and describes the result. It decides nothing about routing
# or safety, it listens on this computer only, and the mode is fixed
# when the server starts.
API_HOST, API_PORT = "127.0.0.1", 8000
LOCAL_HOSTS = ("127.0.0.1", "localhost")
MAX_QUESTION_CHARS = 2000
MAX_BODY_BYTES = 16_384

API_ERRORS = {
    400: ("bad_request", "The request was not accepted."),
    403: ("wrong_origin", "Requests from other web pages are refused."),
    404: ("not_found", "There is nothing at this address."),
    405: ("method_not_allowed", "That method is not allowed here."),
    409: ("busy", "Another request is running. Try again when it ends."),
    413: ("too_large", "The request is too large."),
    415: ("not_json", "Send JSON."),
    422: ("invalid_input", "Send a question of 1 to "
          f"{MAX_QUESTION_CHARS} characters, and only known fields."),
    500: ("internal_error", "The server could not complete the request."),
    503: ("unavailable", "The trace database could not be read. Try again."),
}


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    scenario_id: Optional[str] = Field(default=None, max_length=100)


class AnswerOut(BaseModel):
    text: str
    label: str
    source: str                          # scripted | new | cache | calculator
    earlier: bool                        # kept after a later failure
    failed_checks: list[str]
    requested_model: Optional[str]
    served_model: Optional[str]


class GraphOut(BaseModel):
    id: str
    name: str
    final_id: str
    final_name: str


class UsageOut(BaseModel):
    new_replies: Optional[int]           # None: not recorded, not zero
    cache_hits: Optional[int]
    attempts: Optional[int]
    retries: Optional[int]
    query_rewrites: int


class NodeOut(BaseModel):
    id: str
    kind: str
    label: str
    needs: list[str]
    planned: bool = True                 # False: added by an escalation


class NodeRunOut(BaseModel):
    node: str
    kind: str
    label: str
    status: str                          # succeeded | failed | skipped | not_reached
    attempt: int
    escalation: int
    started_ms: float
    ms: float
    needs: list[str]
    planned: bool
    input: dict
    output: dict
    error: Optional[str]
    reason: Optional[str]
    source: str = "unknown"              # real | scripted | fake | unknown
    # check_failed | limit | blocked | error, for a failed node only
    failure_kind: Optional[str] = None


class CompositionOut(BaseModel):
    """The graph the backend actually composed for this request and what
    happened to each node. Read from the trace; nothing is drawn from a
    separate definition."""
    mode: str                            # preset | dynamic
    nodes: list[NodeOut]                 # composed before the run
    final_nodes: list[NodeOut]           # the path finally taken
    runs: list[NodeRunOut]


class QueryResponse(BaseModel):
    request_id: str
    mode: str                            # offline | live
    status: str
    status_meaning: str
    reason: Optional[str]
    stopped_early: bool
    problem: Optional[str]
    high_risk_outcome: Optional[str]
    warnings: list[str]
    graph: Optional[GraphOut]
    route: Optional[dict]
    answer: Optional[AnswerOut]
    statement: Optional[str]
    checks: list[dict]
    escalations: list[dict]
    steps: list[dict]
    usage: Optional[UsageOut]            # None offline: nothing is called
    passages: list[dict]                 # retrieved, NOT verified
    reliability_text: Optional[str]
    trace_saved: bool
    # Whether anything other than the answering model reviewed the answer.
    independent_review: Optional[str] = None
    composition: Optional[CompositionOut] = None
    # The planner's decisions after a failure: codes and graph names only.
    recomposition: list[dict] = []


def _node_out(node, planned: bool = True) -> NodeOut:
    if isinstance(node, dict):
        node = config.GraphNode(node["id"], node["kind"],
                                tuple(node["needs"]))
    return NodeOut(id=node.id, kind=node.kind,
                   label=config.node_label(node.kind),
                   needs=list(node.needs), planned=planned)


def composition_out(trace: config.Trace) -> Optional[CompositionOut]:
    if trace.graph is None:
        return None
    graph = trace.graph
    initial = set(graph.steps)
    try:        # an old or hand-made graph may have no nodes, or odd steps
        nodes = graph.nodes or router.build_nodes(graph.steps)
    except router.GraphError:
        nodes = []
    final = trace.totals.get("final_nodes")
    return CompositionOut(
        mode=graph.composition,
        nodes=[_node_out(n) for n in nodes],
        final_nodes=[_node_out(n, n["kind"] in initial if isinstance(n, dict)
                               else n.kind in initial)
                     for n in (final if final is not None else nodes)],
        runs=[NodeRunOut(
            node=r.node, kind=r.kind, label=config.node_label(r.kind),
            status=r.status, attempt=r.attempt, escalation=r.escalation,
            started_ms=r.started_ms, ms=r.ms, needs=list(r.needs),
            planned=r.planned, input=r.input, output=r.output,
            error=r.error, reason=r.reason, source=r.source,
            failure_kind=r.failure_kind)
            for r in trace.node_runs])


def build_response(trace: config.Trace, passages: list, live: bool,
                   problem: Optional[str] = None) -> QueryResponse:
    """Describe one finished request. Reads the trace; changes nothing."""
    totals = trace.totals
    early = stopped_early(trace, problem)
    failed = [c.name for c in trace.checks.values() if c.status == "fail"]

    graph = route = None
    if trace.graph is not None:
        final = totals.get("final_graph") or trace.graph.name
        graph = GraphOut(
            id=trace.graph.name,
            name=config.display_name(trace.graph.name),
            final_id=final, final_name=config.display_name(final))
        route = trace.steps[0].detail

    answer = None
    if trace.answer is not None:
        replies = [s for s in trace.steps if s.node == "llm"]
        last = replies[-1] if live and replies else None
        source = ("calculator" if final == config.TOOL_GRAPH_NAME else
                  "scripted" if not live else
                  "cache" if last and last.cached else "new")
        answer = AnswerOut(
            text=trace.answer, label=answer_label(trace, live, problem),
            source=source, earlier=early, failed_checks=failed,
            requested_model=last.model if last else None,
            served_model=last.detail.get("served_model") if last else None)

    warnings = []
    if not live:
        warnings.append("Offline demonstration: replies are scripted. No "
                        "language model was called.")
    if answer and trace.status != "ACCEPTED":
        warnings.append("This answer is NOT verified.")
    if trace.status == "HUMAN_REVIEW":
        warnings.append(STATUS_MEANING["HUMAN_REVIEW"])
    if early:
        why = problem or f"reason {totals.get('reason')}"
        warnings.append(f"A step failed or a limit was reached: {why}")
    if failed:
        warnings.append("Checks not passed: " + ", ".join(failed))
    if live and answer is None:
        warnings.append("No answer was produced. Nothing scripted is "
                        "substituted.")

    steps = []
    for row, step in zip(step_rows(trace), trace.steps):
        used = live and step.model is not None
        steps.append({
            "n": row["step"], "node": row["node"], "note": row["note"],
            "model": step.model, "cached": step.cached if used else None,
            "tokens_in": step.tokens_in if used else None,
            "tokens_out": step.tokens_out if used else None,
            "tokens_thinking": step.tokens_thinking if used else None,
            "ms": step.ms or None})

    usage = None
    if live:
        usage = UsageOut(
            new_replies=totals.get("api_calls"),
            cache_hits=totals.get("cached_calls"),
            attempts=totals.get("attempts"),
            retries=totals.get("retries"),
            query_rewrites=sum(s.node == "rewrite" and s.model is not None
                               for s in trace.steps))

    return QueryResponse(
        request_id=trace.request_id, mode="live" if live else "offline",
        status=trace.status,
        status_meaning=STATUS_MEANING.get(trace.status, ""),
        reason=totals.get("reason"), stopped_early=early, problem=problem,
        high_risk_outcome=trace.high_risk_outcome, warnings=warnings,
        graph=graph, route=route, answer=answer, statement=trace.statement,
        checks=[{"name": c.name, "status": c.status, "reason": c.reason}
                for c in trace.checks.values()],
        escalations=[{k: e.get(k) for k in ("n", "reason", "action")}
                     for e in trace.escalations],
        steps=steps, usage=usage,
        passages=[{"id": p.id, "title": p.title, "text": p.text,
                   "score": p.score, "distance": p.distance}
                  for p in passages],
        reliability_text=(executor.describe_reliability(trace.reliability)
                          if trace.reliability else None),
        trace_saved=bool(totals.get("trace_saved")),
        independent_review=executor.INDEPENDENT_REVIEW.get(
            totals.get("independent_review")),
        composition=composition_out(trace),
        recomposition=recomposition_out(trace))


RECOMPOSITION_FIELDS = ("n", "trigger", "decision", "action", "from_graph",
                        "to_graph", "nodes", "stop_reason", "rationale")


def recomposition_out(trace: config.Trace) -> list[dict]:
    """The planner's recorded decisions, only the fields that are codes,
    counts and graph or node names. Nothing is added or reconstructed."""
    decisions = trace.totals.get("recomposition")
    if not isinstance(decisions, list):
        return []
    return [{k: d.get(k) for k in RECOMPOSITION_FIELDS if k in d}
            for d in decisions if isinstance(d, dict)]


# ------------------------------------------ dashboard views (R2)
# Thin, read-only views for the browser front end. They add no logic of
# their own: every number and label comes from a function the Streamlit
# pages already use. Nothing here reads .env or an environment variable,
# and nothing runs a model.
REDACTED = "[redacted]"
# Whole words only: "keyword_routing_agreement" and "tokens_in" are not
# secrets, "api_key" and "token" are.
_SECRET_WORDS = frozenset({"key", "apikey", "secret", "token", "password",
                           "passwd", "pwd", "credential", "credentials",
                           "auth", "authorization", "bearer", "cookie"})
# Compound names written as one word (accessToken, SECRETKEY, clientSecret):
# a name word that CONTAINS one of these is masked. "tokens_in" and
# "keyword_routing_agreement" contain none of them.
_SECRET_PARTS = ("apikey", "secret", "password", "passwd", "credential",
                 "accesstoken", "authtoken", "privatekey", "bearertoken",
                 "sessiontoken")
# Shapes of real credentials. Deliberately narrow: a broad pattern would
# also mangle model names and file names.
_SECRET_VALUE = re.compile(
    r"AIza[0-9A-Za-z_\-]{16,}|sk-[A-Za-z0-9_\-]{16,}|"
    r"(?i:bearer\s+[A-Za-z0-9._\-]{16,})|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|xox[abprs]-[A-Za-z0-9-]{10,}|"
    r"eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}")


def _secret_name(name) -> bool:
    """True when a field NAME says it holds a secret. camelCase is split
    (accessToken -> access, token) and compounds are checked as written."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(name))
    words = [w for w in re.split(r"[^a-z0-9]+", spaced.lower()) if w]
    if _SECRET_WORDS & set(words):
        return True
    joined = "".join(words)
    return any(part in word for word in words + [joined]
               for part in _SECRET_PARTS)


def redact(value, name: str = ""):
    """A copy with anything that looks like a credential masked. A setting
    whose NAME suggests a secret is masked whatever its value."""
    if name and _secret_name(name):
        return REDACTED
    if isinstance(value, str):
        return _SECRET_VALUE.sub(REDACTED, value)
    if isinstance(value, dict):
        return {k: redact(v, str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [redact(v) for v in value]
    return value


def _jsonable(value):
    return json.loads(json.dumps(value, default=str))


def _when(stamp) -> Optional[str]:
    if isinstance(stamp, (int, float)):
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stamp))
    return None if stamp is None else str(stamp)


def trace_records(memory: dict) -> tuple[list[dict], Optional[str]]:
    """This API process's own requests, then the stored ones. A stored row
    for a request already held in memory is not listed twice."""
    stored, note = load_stored_traces()
    held = {r["trace"].request_id for r in memory.get(HISTORY_KEY, [])}
    stored = [r for r in stored if r["trace"].request_id not in held]
    return all_records(memory, stored), note


def _complexity_level(trace: config.Trace) -> Optional[str]:
    try:
        info = (trace.steps[0].detail or {}).get("complexity")
    except (IndexError, AttributeError, TypeError):
        return None
    return str(info.get("level")) if isinstance(info, dict) \
        and info.get("level") is not None else None


def trace_item(record: dict) -> dict:
    """One row of the trace list. The question is NOT included, only its
    length, and no answer or passage text."""
    trace, summary = record["trace"], trace_summary(record)
    return {
        "id": record["key"], "source": record["source"],
        "mode": record.get("mode"), "at": _when(record.get("at")),
        "request_id": trace.request_id,
        "input_chars": len(trace.query.text) if trace.query else None,
        "status": summary["status"], "reason": summary["reason"],
        "graph": summary["graph"], "final_graph": summary["final_graph"],
        "level": _complexity_level(trace), "ms": summary["ms"],
        "escalations": summary["escalations"],
        "model_calls": summary["model_calls"],
        "node_runs": summary["node_runs"],
        "has_node_runs": summary["has_node_runs"]}


def _withhold_question_derived(composition: Optional[dict]) -> Optional[dict]:
    """The calculator node records the sum it extracted from the question
    and its value. Those are the question's content, so a trace view keeps
    only whether it worked and how long the expression was."""
    if not composition:
        return composition
    for run in composition.get("runs", []):
        if run.get("kind") == "calc_tool" and isinstance(run.get("output"),
                                                         dict):
            out = run["output"]
            expression = out.get("expression")
            run["output"] = {
                "ok": out.get("ok"),
                "expression_chars": len(expression) if isinstance(
                    expression, str) else None,
                "withheld": "the expression and its value come from the "
                            "question and are not shown in trace views"}
    return composition


_CHECK_OF = {"format_check": "format", "calc_check": "calculator",
             "nli_check": "nli", "verify": "verifier"}
# A calculator reason quotes the sum the model wrote, so views omit it.
_QUOTING_CHECKS = frozenset({"calculator"})
WITHHELD_REASON = "withheld: it quotes the model's sum"


_ANSWER_KINDS = ("llm_small", "llm_large", "calc_tool")
# executor's reason when a model call would repeat an earlier one.
REPEATED_CALL = "identical call already made"


def _ran(run: config.NodeRun) -> bool:
    """The step did its work. A check that answered "n/a" is recorded as
    skipped but has a result: it ran."""
    return run.status in (config.NODE_OK, config.NODE_FAILED) or (
        run.status == config.NODE_SKIPPED
        and run.output.get("result") is not None)


def _step_state(run: Optional[config.NodeRun]) -> str:
    """not_attempted | not_applicable | not_completed | completed
    | completed_with_failure | unknown (a failure without its kind)."""
    if run is None or not _ran(run):
        return "not_attempted"
    if run.status == config.NODE_SKIPPED:
        return "not_applicable"
    if run.status == config.NODE_OK:
        return "completed"
    if run.failure_kind is None:
        return "unknown"
    return ("completed_with_failure"
            if run.failure_kind == config.KIND_CHECK_FAILED
            else "not_completed")


def _interrupted(run: config.NodeRun) -> bool:
    """The step was cut off. A check whose model is unavailable is an
    error too, but the attempt carried on past it."""
    if run.status != config.NODE_FAILED:
        return False
    if run.failure_kind in (config.KIND_LIMIT, config.KIND_BLOCKED):
        return True
    return run.failure_kind == config.KIND_ERROR and not (
        run.kind in _CHECK_OF and run.output.get("code") == "unavailable")


def _attempt_state(runs: list) -> str:
    """From this attempt's own steps only: why the request stopped later
    says nothing about an attempt that had already finished."""
    failed = [r for r in runs if r.status == config.NODE_FAILED]
    if any(r.failure_kind is None for r in failed):
        return "unknown"               # an old record: it cannot be told
    if any(_interrupted(r) for r in failed) or not any(
            r.kind in _ANSWER_KINDS and r.status == config.NODE_OK
            for r in runs):
        return "not_completed"
    return "completed_with_failure" if failed else "completed"


def _split_runs(runs: list) -> tuple[list, list]:
    """(an attempt's own steps, steps taken between attempts). The query
    rewrite, and a search made to decide what to do next, carry the number
    of the attempt before them but are not part of it."""
    own, between, answered = [], [], False
    for run in runs:
        if run.kind == "rewrite" or (run.kind == "retrieve" and answered):
            between.append(run)
        else:
            own.append(run)
            answered = answered or (run.kind in _ANSWER_KINDS
                                    and run.status == config.NODE_OK)
    return own, between


def _step_out(run: config.NodeRun) -> dict:
    return {"kind": run.kind, "state": _step_state(run),
            "status": run.status, "failure_kind": run.failure_kind,
            "error": run.error, "reason": run.reason,
            "started_ms": run.started_ms, "ms": run.ms,
            "source": run.source}


def _failure_out(failure: dict) -> dict:
    out = {k: failure.get(k) for k in ("check", "code", "reason", "graph")}
    if out["check"] in _QUOTING_CHECKS and out["reason"]:
        out["reason"] = WITHHELD_REASON
    return out


def attempt_view(trace: config.Trace, damaged: tuple = ()) -> dict:
    """What each answer attempt did, from the node records. Anything a
    trace did not record is None, "unknown" or absent, never filled in."""
    totals = trace.totals
    decisions = [d for d in totals.get("recomposition") or []
                 if isinstance(d, dict)]
    # The k-th decision that was not a stop led to escalation k. An
    # escalation beyond those was written down by a stop and never run.
    taken = [d for d in decisions if d.get("decision") != "stop"]
    stops = [d for d in decisions if d.get("decision") == "stop"]
    failures = [f for f in totals.get("failures") or []
                if isinstance(f, dict)]
    numbers = sorted({r.attempt for r in trace.node_runs if r.attempt > 0})
    own, between = {}, []
    for number in numbers:
        mine, other = _split_runs(
            [r for r in trace.node_runs if r.attempt == number])
        own[number] = mine
        between += other
    numbers = [n for n in numbers if own[n]]
    starts = {n: min(r.escalation for r in own[n]) for n in numbers}
    lost = "node_runs" in damaged          # some records could not be read

    escalations = []
    for index, item in enumerate(trace.escalations):
        # By its recorded number, so a damaged neighbour cannot shift it.
        n = item.get("n") if isinstance(item.get("n"), int) else index + 1
        work = [r for r in trace.node_runs
                if r.attempt > 0 and r.escalation == n
                and (_ran(r) or r.reason == REPEATED_CALL)
                and not (r.kind == "retrieve" and r in between)]
        halted = bool(decisions) and n > len(taken)
        if lost:
            state = "unknown"
        elif work:
            state = ("not_completed" if any(
                _interrupted(r) or r.reason == REPEATED_CALL for r in work)
                else "executed")
        elif trace.node_runs and decisions:
            state = "not_run"
        else:
            state = "unknown"
        escalations.append({
            **{k: item.get(k) for k in ("n", "reason", "action")},
            "state": state,
            "stop_reason": stops[-1].get("stop_reason")
            if halted and state == "not_run" and stops else None})

    by_number = {e["n"]: e for e in escalations if isinstance(e["n"], int)}
    highest = max(by_number, default=0)

    def graph_after(k: int) -> Optional[str]:
        return taken[k - 1].get("to_graph") if 0 < k <= len(taken) else None

    attempts = []
    for position, number in enumerate(numbers):
        runs, start = own[number], starts[number]
        end = (starts[numbers[position + 1]]
               if position + 1 < len(numbers) else highest)
        if start:
            first = graph_after(start)
        else:                  # only attempt 1 can precede every escalation
            first = (trace.graph.name
                     if trace.graph and number == 1 else None)
        added = sorted({r.escalation for r in runs if r.escalation > start})
        ran = [r for r in runs if _ran(r)]
        checks = []
        for kind, name in _CHECK_OF.items():
            run = next((r for r in reversed(runs) if r.kind == kind), None)
            output = run.output if run else {}
            checks.append({"name": name, "state": _step_state(run),
                           "result": output.get("result"),
                           "code": output.get("code")})
        attempts.append({
            "attempt": number,
            "state": "unknown" if lost else _attempt_state(runs),
            # The graph as it ended: a check added to the same answer
            # changes it, and first_graph keeps what it started as.
            "graph": graph_after(added[-1]) if added else first,
            "first_graph": first,
            "added_by": added,
            "started_by": by_number.get(start),
            "followed_by": [by_number[n] for n in sorted(by_number)
                            if start < n <= end],
            "ended_by": REPEATED_CALL
            if any(r.reason == REPEATED_CALL for r in runs) else None,
            "path": [r.kind for r in ran],
            "started_ms": min((r.started_ms for r in ran), default=None),
            "ended_ms": max((r.started_ms + r.ms for r in ran),
                            default=None),
            "nodes": [_step_out(r) for r in runs],
            "checks": checks,
            "failures": [_failure_out(f) for f in failures
                         if f.get("attempt") == number]})
    return {
        "recorded": bool(numbers), "attempts": attempts,
        "between_attempts": [{
            **_step_out(r), "after_attempt": r.attempt,
            "escalation": r.escalation if r.kind == "rewrite" else None}
            for r in between],
        "escalations": escalations,
        "ended": {"reason": totals.get("reason"),
                  "kind": totals.get("stop_kind")},
        "not_reached": [r.kind for r in trace.node_runs if r.attempt == 0],
        # Failures saved before they carried an attempt number.
        "unassigned_failures": [_failure_out(f) for f in failures
                                if f.get("attempt") not in numbers]}


def event_view(trace: config.Trace) -> dict:
    """The stored events in sequence order, with only the fields the
    executor defines. No event is made up or renumbered."""
    items = []
    for event in trace.events:
        allowed = executor.EVENT_FIELDS.get(str(event.get("type")), ())
        items.append({k: v for k, v in event.items()
                      if k in ("type", "seq", "t_ms") or k in allowed})
    items.sort(key=lambda e: (0, e["seq"]) if isinstance(e.get("seq"), int)
               else (1, 0))
    return {"recorded": bool(items), "items": items}


_CODE_FIELDS = ("commit", "modified", "unavailable", "changed_since_start")
_KB_FIELDS = ("status", "content_sha256", "embedding_revision", "searched")
_CALL_FIELDS = ("model", "attempts", "sent", "not_sent", "reply_received",
                "outcome", "category", "reason")
_FAILED_ATTEMPT_FIELDS = ("attempt", "category", "reason", "retried")


def _only(value, fields: tuple) -> dict:
    """The listed plain values of a dict, and nothing else."""
    if not isinstance(value, dict):
        return {}
    return {k: value[k] for k in fields if k in value
            and isinstance(value[k], (str, int, float, bool, type(None)))}


def diagnostics_view(trace: config.Trace) -> Optional[dict]:
    """The recorded diagnostics, or None: unknown. A part that was not
    recorded stays absent."""
    found = trace.diagnostics
    out: dict = {}
    for name, fields in (("code", _CODE_FIELDS),
                         ("knowledge_base", _KB_FIELDS)):
        if isinstance(found.get(name), dict):
            out[name] = _only(found[name], fields)
    calls = found.get("model_calls")
    if isinstance(calls, list):
        out["model_calls"] = [
            {**_only(call, _CALL_FIELDS),
             "failures": [_only(f, _FAILED_ATTEMPT_FIELDS)
                          for f in (call.get("failures")
                                    if isinstance(call.get("failures"), list)
                                    else [])
                          if isinstance(f, dict)]}
            for call in calls if isinstance(call, dict)]
    return out or None


UNREADABLE_MESSAGE = ("This stored record is damaged and cannot be read. "
                      "Nothing about it is guessed.")
_NO_RESOURCES = {"counts": [], "latency": {"complete": False},
                 "latency_rows": []}


def unreadable_item(record: dict) -> dict:
    return {"id": record["key"], "request_id": record["request_id"],
            "at": _when(record.get("at"))}


def _list_item(record: dict) -> dict:
    """trace_item, or the little that is certain if a part is damaged."""
    try:
        return trace_item(record)
    except Exception:  # noqa: BLE001 - one odd record never breaks a list
        trace = record["trace"]
        return {
            "id": record["key"], "source": record["source"],
            "mode": record.get("mode"), "at": _when(record.get("at")),
            "request_id": trace.request_id, "input_chars": None,
            "status": str(trace.status or "unknown"), "reason": None,
            "graph": None, "final_graph": None, "level": None, "ms": None,
            "escalations": None, "model_calls": None, "node_runs": 0,
            "has_node_runs": False}


def trace_detail(record: dict, records: list[dict]) -> dict:
    """Everything one trace recorded about HOW it ran. No question, answer,
    statement or passage text: those stay in the database. A part that
    cannot be built is left empty and named in damaged_parts."""
    if record.get("unreadable"):
        return redact(_jsonable({**unreadable_item(record),
                                 "unreadable": True,
                                 "message": UNREADABLE_MESSAGE}))
    trace = record["trace"]
    live = record.get("mode") == "live"
    damaged = list(record.get("damaged") or [])

    def part(name: str, make, fallback):
        try:
            return _jsonable(make())
        except Exception:  # noqa: BLE001 - an odd part never breaks the view
            damaged.append(name)
            return fallback

    try:
        described = build_response(trace, [], live).model_dump()
    except Exception:  # noqa: BLE001 - an odd old trace must not break the view
        described = {}
        damaged.append("route and graph")
    data = {
        **_list_item(record),
        "status_meaning": STATUS_MEANING.get(trace.status, ""),
        "stopped_early": described.get("stopped_early"),
        "high_risk_outcome": trace.high_risk_outcome,
        "graph_info": described.get("graph"),
        "route": described.get("route"),
        "composition": part("composition", lambda: _withhold_question_derived(
            described.get("composition")), None),
        "checks": part("checks", lambda: [
            {**c, "reason": WITHHELD_REASON}
            if c.get("name") in _QUOTING_CHECKS
            and c.get("status") == "fail" and c.get("reason") else c
            for c in described.get("checks", [])], []),
        "escalation_list": described.get("escalations", []),
        "schema_version": trace.schema_version,
        "started_at": trace.started_at,
        "answer_attempts": part(
            "answer_attempts",
            lambda: attempt_view(trace, tuple(damaged)), None),
        "events": part("events", lambda: event_view(trace),
                       {"recorded": False, "items": []}),
        "diagnostics": part("diagnostics",
                            lambda: diagnostics_view(trace), None),
        "recomposition": part("recomposition", lambda: [
            d for d in trace.totals.get("recomposition") or []
            if isinstance(d, dict)], []),
        "budget": part("budget", lambda: budget_use(trace), []),
        "resources": part("resources",
                          lambda: resource_view(trace, records),
                          _NO_RESOURCES)}
    data["damaged_parts"] = sorted(set(damaged))
    return redact(_jsonable(data))


def lookup_trace(memory: dict,
                 trace_id: str) -> tuple[Optional[dict], list[dict]]:
    """(record or None, recent records). The id is the one a list shows or
    a request id; stored traces of any age are found."""
    records, _note = trace_records(memory)
    wanted = trace_id.removeprefix("stored-")
    record = (next((r for r in records if r["key"] == trace_id), None)
              or next((r for r in records if wanted != "?"
                       and r["trace"].request_id == wanted), None)
              or find_stored_trace(trace_id))
    return record, records


def trace_list_view(memory: dict, before: Optional[int] = None,
                    limit: int = HISTORY_LIMIT) -> dict:
    """The newest page (this server's requests, then stored rows), or with
    `before` a page of older stored rows."""
    stored, unreadable, note, next_before = load_trace_page(limit, before)
    held = {r["trace"].request_id for r in memory.get(HISTORY_KEY, [])}
    stored = [r for r in stored if r["trace"].request_id not in held]
    records = all_records(memory, stored) if before is None else stored
    session = [r for r in records if r["source"] != "stored"]
    stats = overview_stats(records)
    return redact(_jsonable({
        "persistence": {
            "session_records": len(session),
            "stored_records": len(records) - len(session),
            "read_failed": read_failed(note),
            "session_note": "Requests made through this API server are "
                            f"kept in its memory (newest {HISTORY_LIMIT}) "
                            "and are lost when it restarts.",
            "stored_note": note or "Stored rows are read from the trace "
                           "database, read-only. Offline demonstration "
                           "requests are never stored there."},
        "stats": {"requests": stats["requests"],
                  "by_status": dict(stats["by_status"]),
                  "by_graph": dict(stats["by_graph"]),
                  "escalated": stats["escalated"],
                  "without_node_runs": stats["without_node_runs"],
                  "timing": stats["timing"]},
        "page": {"before": before, "limit": limit,
                 "next_before": next_before},
        "unreadable": [unreadable_item(r) for r in unreadable],
        "records": [_list_item(r) for r in records]}))


def overview_view(live: bool, nli, memory: dict, retriever_state) -> dict:
    """The Streamlit Overview as data: readiness, request counts split by
    where they came from, outcome and routing counts, request wall time,
    node timing evidence and what is measured. Every number comes from
    functions the Streamlit page already uses. A count of zero is a count;
    a figure with nothing behind it is None."""
    records, note = trace_records(memory)
    rows = component_view(live, nli, retriever_state)["rows"]
    stats = overview_stats(records)
    by_origin = {}
    for origin, mine in (("this session",
                          [r for r in records if r["source"] != "stored"]),
                         ("stored",
                          [r for r in records if r["source"] == "stored"])):
        stamps = sorted(r["at"] for r in mine
                        if isinstance(r.get("at"), (int, float)))
        own = overview_stats(mine)
        by_origin[origin] = {
            "requests": len(mine),
            "first": _when(stamps[0]) if stamps else None,
            "last": _when(stamps[-1]) if stamps else None,
            "outcomes": dict(own["by_status"]),
            "routing": dict(own["by_graph"]),
            "escalated": own["escalated"],
            "without_node_runs": own["without_node_runs"]}
    return redact(_jsonable({
        "mode": "live" if live else "offline",
        "readiness": {
            "real": sum(r["source"] == "real" for r in rows),
            "total": len(rows),
            "rows": [{k: r[k] for k in ("component", "source", "active",
                                        "load status")} for r in rows]},
        "requests": {
            "total": stats["requests"], "by_origin": by_origin,
            "stored_note": note or "The latest stored rows of the trace "
                           "table, read-only. Offline demonstration "
                           "requests are never stored.",
            "session_note": f"This API server keeps its newest "
                            f"{HISTORY_LIMIT} requests in memory; they are "
                            "lost when it restarts."},
        "combined": {
            "label": "COMBINED: this API session plus the stored rows. "
                     "Two different data sources, shown as one total only "
                     "for convenience.",
            "outcomes": dict(stats["by_status"]),
            "routing": dict(stats["by_graph"]),
            "escalated": stats["escalated"],
            "without_node_runs": stats["without_node_runs"]},
        "latency": {
            "by_origin": stats["timing"],
            "note": "Whole-request wall time as the trace recorded it. "
                    "Requests from an offline session use scripted "
                    "replies, so their time is the pipeline's own, not "
                    "model latency. Stored rows do not record the mode "
                    "they ran in, so a stored time may include real model "
                    "time and is not labelled as either."},
        "node_timing": {
            "rows": node_timing_rows(records),
            "min_real_samples": config.MIN_REAL_TIMINGS},
        "measured": [{"measurement": "Requests counted above",
                      "status": "measured",
                      "why": "counted from the traces listed"},
                     *evaluation_gaps()]}))


COMPONENT_SOURCE = {"Real": "real", "Scripted": "scripted", "Mock": "fake",
                    "Off": "off", "Unavailable": "unavailable",
                    "Untested": "untested", "Not built": "not_built"}
_ACTIVE_KINDS = ("Real", "Scripted", "Mock", "Untested")


def component_view(live: bool, nli=None, retriever_state=None) -> dict:
    """component_report plus a normalised source and an active flag. A
    component is active only if it is present AND the report does not say
    it is unavailable; presence of files is never called loading."""
    rows = []
    for row in component_report(live, nli, retriever_state):
        rows.append({
            **row, "source": COMPONENT_SOURCE.get(row["type"], "unknown"),
            "active": row["type"] in _ACTIVE_KINDS
            and not str(row["available"]).lower().startswith("no")})
    return redact(_jsonable({
        "mode": "live" if live else "offline", "rows": rows}))


def _without_ids(value):
    """A copy without the lists of individual item ids (keys ending in
    _ids). The counts stay; the opaque ids of single items do not."""
    if isinstance(value, dict):
        return {k: _without_ids(v) for k, v in value.items()
                if not str(k).endswith("_ids")}
    if isinstance(value, list):
        return [_without_ids(v) for v in value]
    return value


def _file_identity(path: Path) -> dict:
    present = Path(path).is_file()
    try:
        shown = Path(path).resolve().relative_to(
            Path(config.RESULTS_DIR).resolve().parent).as_posix()
    except ValueError:
        shown = Path(path).name
    return {"file": shown, "present": present,
            "modified": _when(Path(path).stat().st_mtime)
            if present else None}


def evaluation_view() -> dict:
    """Which reports exist and what they say. A report that is absent is
    reported absent. Only fields the Streamlit page shows are passed on."""
    paired_raw, paired_problem = read_paired_report()
    paired, why = (paired_view(paired_raw) if paired_raw is not None
                   else (None, paired_problem))
    dev, dev_problem = read_result_file(DEV_METRICS)
    development = None
    if isinstance(dev, dict):
        run = dev.get("run") if isinstance(dev.get("run"), dict) else {}
        development = {
            "label": dev.get("label"), "caveats": dev.get("caveats", []),
            "risk_gate": _without_ids(dev.get("risk_gate", {})),
            "keyword_routing_agreement": _without_ids(dev.get(
                "keyword_routing_agreement", {})),
            "source_page_retrieval": _without_ids(dev.get(
                "source_page_retrieval", {})),
            "run": {k: run.get(k) for k in (
                "calls_to_language_models", "similarity_risk_layer",
                "python")}}
    nli_raw, nli_problem = read_result_file(NLI_DIAGNOSTIC)
    risk_text, risk_problem = read_result_file(RISK_DIAGNOSTIC)
    final, _ = read_result_file(FINAL_METRICS)
    return redact(_jsonable({
        "files": [_file_identity(f) for f in (
            config.PAIRED_REPORT_PATH, DEV_METRICS, FINAL_METRICS,
            NLI_DIAGNOSTIC, RISK_DIAGNOSTIC)],
        "gaps": evaluation_gaps(),
        "estimator": [{"what": a, "status": b, "note": c}
                      for a, b, c in estimator_status_rows()],
        "paired": {"view": paired, "problem": None if paired else why},
        "development": development,
        "development_problem": None if development else dev_problem,
        "nli_diagnostic": ({k: nli_raw.get(k) for k in (
            "kind", "model", "device", "agreement", "unrelated_passage_probe",
            "inference_ms", "by_expected_label")}
            if isinstance(nli_raw, dict) else None),
        "nli_problem": None if isinstance(nli_raw, dict) else nli_problem,
        "risk_diagnostic": risk_text if isinstance(risk_text, str) else None,
        "risk_problem": None if isinstance(risk_text, str) else risk_problem,
        "final_present": final is not None}))


def configuration_view(live: bool, nli_on: bool) -> dict:
    """configuration_report, read-only, with every value passed through
    redact(). Nothing here can change a setting."""
    sections = []
    for title, rows in configuration_report(live, nli_on).items():
        sections.append({"title": title, "rows": [
            {"setting": str(name),
             "value": redact(value, str(name)) if isinstance(
                 value, (str, int, float, bool, type(None)))
             else redact(list(value) if isinstance(value, (list, tuple, set,
                                                           frozenset))
                         else str(value), str(name)),
             "note": redact(str(note))}
            for name, value, note in rows]})
    return _jsonable({"read_only": True,
                      "mode": "live" if live else "offline",
                      "sections": sections})


# ------------------------------------------------- graph definitions
# A DESCRIPTION of what executor.py does, for the Graph Explorer. It runs
# nothing and decides nothing. The five configurations share one engine;
# the real order and transitions live in executor.py, not in
# config.GRAPH_STEPS. tests/test_graph_definitions.py compares this
# description with the engine, so update both together.
GRAPH_DEFINITION_VERSION = "1"
EXPLORER_GRAPHS = ("fast", "grounded", "reason", "grounded_reason", "safe")
OUTCOMES = ("ACCEPTED", "RETURNED_UNVERIFIED", "HUMAN_REVIEW", "ERROR")

_GRAPH_TEXT = {
    "fast": "Simple question without handbook search. Small model and "
            "local checks.",
    "grounded": "Simple question that needs the handbook. Search, small "
                "model and checks. It never moves to the large model.",
    "reason": "Multi-step question without handbook search. Large model "
              "with checks and retries.",
    "grounded_reason": "Multi-step question that needs the handbook. "
                       "Search, large model and checks.",
    "safe": "High-risk request. Search, large model and checks. Anything "
            "not accepted goes to a person.",
}
_NODE_TEXT = {       # id: (label, kind, source, what it does)
    "route": ("Route", "input", "router.route_with_explanation, "
              "router.risk_gate, router.compose",
              "Keyword rules, or the trained classifiers when switched "
              "on, label the question. A separate rule-based risk gate "
              "can override them."),
    "retrieve": ("Search handbook", "retrieval", "executor.Execution."
                 "retrieve, data_prep.HandbookRetriever",
                 "Finds the closest handbook passages. Closeness does "
                 "not mean they support an answer."),
    "llm": ("Model answer", "model", "executor.Execution.answer and llm",
            "Asks the model for an answer."),
    "format": ("Format check", "check", "executor.check_format",
               "Checks the shape of the reply, not whether it is true."),
    "calc": ("Calculator check", "check", "executor.check_calc",
             "Recomputes any tagged arithmetic. Not applicable when the "
             "reply has no tags."),
    "nli": ("Evidence check", "verification", "executor.check_nli",
            "Would test whether the passages support the claim."),
    "verify": ("Verifier", "verification",
               "executor.Execution.verify, executor.check_verifier",
               "Would have a model review the answer against the "
               "passages."),
    "triage": ("Any check failed?", "policy",
               "executor.failure_key, executor.next_escalation",
               "Takes the first failure and picks one step aimed at it, "
               "or stops."),
    "rewrite": ("Rewrite search", "model", "executor._drive",
                "Asks the small model to reword the search."),
    "decide": ("Decide", "policy",
               "executor.lookup_reliability, executor.decide",
               "Compares past reliability of this path with a fixed "
               "bar."),
    "gate": ("High-risk gate", "policy", "executor._enforce_high_risk",
             "Allows ACCEPTED only with a real verifier pass. Everything "
             "else goes to a person."),
    "to_reason": ("Continues as Logic", "handoff", "executor._drive",
                  "The request moves to the large model."),
    "to_grounded": ("Continues as Anchor", "handoff", "executor._drive",
                    "The request adds handbook search."),
    "to_grounded_reason": ("Continues as Nexus", "handoff",
                           "executor._drive",
                           "The request adds handbook search."),
    "ACCEPTED": ("ACCEPTED", "outcome", "executor.decide",
                 "Passed every check with enough calibration evidence."),
    "RETURNED_UNVERIFIED": ("RETURNED UNVERIFIED", "outcome",
                            "executor._drive", "Shown, but not verified."),
    "HUMAN_REVIEW": ("HUMAN REVIEW", "outcome",
                     "executor._drive, executor._enforce_high_risk",
                     "A person must check it."),
    "ERROR": ("ERROR", "outcome", "executor._drive",
              "A call or component was blocked or failed."),
}


class GraphNode(BaseModel):
    id: str
    label: str
    kind: str
    description: str
    source: str
    availability: str                  # active | needs_component | dormant
    note: Optional[str]


class GraphEdge(BaseModel):
    id: str
    source_node: str = Field(serialization_alias="from")
    target_node: str = Field(serialization_alias="to")
    condition: str
    availability: str
    action: Optional[str]              # escalation action, as in a trace
    failures: list[str]                # failure keys that lead here


class GraphDefinition(BaseModel):
    id: str
    name: str
    description: str
    entry: str
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class GraphCatalogue(BaseModel):
    version: str
    mode: str
    outcomes: list[str]
    limits: dict
    graphs: list[GraphDefinition]
    limitations: list[str]


class GraphNodesOut(BaseModel):
    id: str
    name: str
    preset: bool                         # False: built only by the composer
    order: list[str]
    nodes: list[NodeOut]


class NodeCatalogue(BaseModel):
    """The node lists the BACKEND builds, from the same code the executor
    uses (router.build_nodes), for the five presets and the tool graph."""
    graphs: list[GraphNodesOut]


def node_catalogue() -> NodeCatalogue:
    entries = [(n, config.GRAPH_STEPS[n], True)
               for n in config.GRAPH_STEPS if n != "vision"]
    entries.append((config.TOOL_GRAPH_NAME, list(router.TOOL_STEPS), False))
    graphs = []
    for name, steps, preset in entries:
        ordered = router.execution_order(router.build_nodes(steps))
        graphs.append(GraphNodesOut(
            id=name, name=config.display_name(name), preset=preset,
            order=[n.id for n in ordered],
            nodes=[_node_out(n) for n in ordered]))
    return NodeCatalogue(graphs=graphs)


def _definition(name: str, live: bool, search_ok: bool,
                evidence=None) -> GraphDefinition:
    """One configuration, with availability for THIS server's wiring.
    "needs_component" also covers anything that cannot be reached."""
    searches = "retrieve" in config.GRAPH_STEPS[name]
    large = "llm_large" in config.GRAPH_STEPS[name]
    safe = name == "safe"
    model_ok = not live or not large or (
        config.MODELS["large"] in config.LIVE_DEMO_MODELS)
    stop = "HUMAN_REVIEW" if safe else "RETURNED_UNVERIFIED"
    broken = "HUMAN_REVIEW" if safe else "ERROR"   # the gate converts it
    edges: list[GraphEdge] = []

    def edge(a: str, b: str, condition: str, availability: str = "active",
             action: Optional[str] = None, failures: tuple = ()) -> None:
        edges.append(GraphEdge(
            id=f"{name}-{len(edges) + 1}", source_node=a, target_node=b,
            condition=condition, availability=availability, action=action,
            failures=list(failures)))

    need = "needs_component"
    # What a working evidence check makes possible. Verifier and
    # reliability transitions stay unavailable either way.
    ready = (evidence is not None and evidence.load_error is None
             and search_ok)
    ev = "active" if ready else need
    first = "retrieve" if searches else "llm"
    edge("route", first, "risk rated high" if safe
         else "low risk, and the labels select this configuration")
    if searches:
        edge("retrieve", "llm", "passages found",
             "active" if search_ok else need)
        edge("retrieve", broken, "search unavailable or failed")
        edge("retrieve", stop, "the same request would repeat, or a limit "
             "was reached")
    edge("llm", "format", "a reply arrived", "active" if model_ok else need)
    edge("llm", broken, "the call was blocked or failed")
    edge("llm", stop, "a call, time or step limit was reached")
    edge("format", "calc", "always")
    last = "calc"
    if searches:
        edge("calc", "nli", "retrieval was used")
        edge("calc", stop, "a time or step limit was reached before the "
             "evidence check")
        last = "nli"
    edge(last, "triage", "after the checks")
    if safe:
        edge("nli", "verify", "no check failed", need)
        edge("verify", "triage", "after the review", need)
        edge("verify", broken, "the call was blocked or failed", need)

    if large and searches and not safe:
        edge("nli", "verify", "no check failed and a verifier was added "
             "earlier", need)

    if any(e.target_node == "verify" for e in edges):
        edge("verify", stop, "a verifier, call or time limit was reached",
             need)

    # ---- retries and escalations (executor.next_escalation)
    again = first
    edge("triage", again, "format problem: ask again, strict format",
         action="reask_strict_format",
         failures=(("format_other", "format_not_found")
                   if large else ("format_other",)))
    edge("triage", again, "arithmetic failed: ask again with results",
         action="reask_with_calculator_results", failures=("calculator",))
    if searches:
        edge("triage", again, "a claim is contradicted: quote the passage",
             ev, "reask_quoting_passage", ("nli_contradiction",))
        rewrite = "rewrite_query_and_retrieve_more"
        if large:
            edge("triage", "rewrite", "a claim is not supported", ev,
                 rewrite, ("nli_unsupported",))
        else:
            edge("triage", "rewrite", "answer not found, or empty or "
                 "refused", action=rewrite, failures=("format_not_found",))
            edge("triage", "rewrite", "a claim is not supported", ev,
                 rewrite, ("nli_unsupported",))
        edge("rewrite", "retrieve",
             f"search again, top {config.ESCALATION_TOP_K}")
        edge("rewrite", broken, "the call was blocked or failed")
        edge("rewrite", stop, "a call, time or step limit was reached")
    elif not large:
        edge("triage", "to_reason", "answer not found, or empty or refused",
             action="use_large_model", failures=("format_not_found",))
        if config.RETRIEVAL_CUTOFF is None:
            edge("triage", "to_grounded", "answer not found, and search is "
                 "relevant enough (no cut-off is set)", "dormant",
                 "add_retrieval", ("format_not_found",))
        else:
            # The score check needs the evidence model, or search is not
            # added and the large model is used.
            edge("triage", "retrieve", "answer not found: test whether "
                 "handbook search is relevant", ev)
            edge("retrieve", "to_grounded", "a passage reaches the cut-off",
                 ev, "add_retrieval", ("format_not_found",))
            edge("retrieve", "to_reason", "no passage reaches the cut-off",
                 ev, "use_large_model", ("format_not_found",))
            edge("retrieve", broken, "search unavailable or failed", ev)
            edge("retrieve", stop, "a limit was reached", ev)

    # ---- stopping because of a failure
    edge("triage", stop, "no step left for this failure, a limit, or the "
         "same request would repeat")
    if searches and not safe:
        edge("triage", "HUMAN_REVIEW", "a contradiction stays unresolved",
             ev)
        edge("triage", "HUMAN_REVIEW",
             "the verifier fails or asks for a person", need)
    if safe:
        edge("triage", "HUMAN_REVIEW",
             "the verifier fails or asks for a person", need)

    # ---- no failure
    # Sentinel also needs the verifier before "no check failed".
    passed = "active" if not searches else (need if safe else ev)
    edge("triage", "decide", "no check failed", passed)
    if safe:
        edge("decide", "gate", "enough evidence, at or above "
             f"{config.BARS['high']:.2f}", need)
        edge("decide", "HUMAN_REVIEW",
             "not enough evidence, or below the bar", need)
        edge("gate", "ACCEPTED", "a real verifier passed", need)
        edge("gate", "HUMAN_REVIEW", "otherwise", need)
    else:
        edge("decide", "ACCEPTED", "enough evidence, at or above "
             f"{config.BARS['low']:.2f}", need)
        edge("decide", stop, "not enough evidence or below the bar, and "
             "nothing more to add")
        if searches:
            edge("decide", "verify", "add a verifier to the same answer",
                 need, "add_verifier")
            edge("verify", "triage", "after the review", need)
            edge("verify", broken, "the call was blocked or failed", need)
            if not large:
                edge("verify", stop, "a verifier, call or time limit was "
                     "reached", need)
        else:
            handoff = "to_grounded_reason" if large else "to_grounded"
            edge("decide", handoff, "add search and the evidence check",
                 ev, "add_retrieval_and_nli")
    if large:
        edge("decide", again, "multi-step, below the bar and no arithmetic "
             "tags: try a different method", need,
             "different_method_attempt")
        edge("decide", stop, "the two answers differ", need)

    # ---- what is missing in this wiring
    nodes_down = {
        "nli": (need, "Not connected: no evidence model is loaded. The "
                      "check is recorded as failed."),
        "verify": (need, "Not available. Offline uses a fake verifier that "
                         "reviews nothing; live mode has no approved "
                         "verifier model."),
    }
    if ready:
        del nodes_down["nli"]
    elif evidence is not None and evidence.load_error is not None:
        nodes_down["nli"] = (need, evidence_status(evidence))
    if not search_ok:
        nodes_down["retrieve"] = (need, "Handbook search is unavailable.")
    if not model_ok:
        nodes_down["llm"] = (need, "Live mode: the large model is not "
                                   "approved, so the call is blocked.")
    notes = {
        "llm": ("Live mode: needs a key and free quota." if live else
                "Offline: the reply is scripted. No model is called."),
        "decide": "No reliability records exist, so evidence is never "
                  "enough.",
    }
    if ready:
        notes["nli"] = evidence_status(evidence)

    # Anything not reachable over active edges cannot happen today.
    reach, todo = {"route"}, ["route"]
    while todo:
        here = todo.pop()
        for item in edges:
            if item.source_node == here and item.availability == "active" \
                    and item.target_node not in reach:
                reach.add(item.target_node)
                todo.append(item.target_node)
    for item in edges:
        if item.availability == "active" and item.source_node not in reach:
            item.availability = need

    ids = ["route"]
    for item in edges:
        for node_id in (item.source_node, item.target_node):
            if node_id not in ids:
                ids.append(node_id)
    nodes = []
    for node_id in ids:
        label, kind, source, description = _NODE_TEXT[node_id]
        availability, note = nodes_down.get(
            node_id, ("active", notes.get(node_id)))
        if availability == "active" and node_id not in reach:
            into = [e for e in edges if e.target_node == node_id]
            availability = ("dormant" if all(
                e.availability == "dormant" for e in into) else need)
        if node_id == "llm":
            label = f"Model answer ({'large' if large else 'small'})"
        nodes.append(GraphNode(
            id=node_id, label=label, kind=kind, description=description,
            source=source, availability=availability, note=note))
    return GraphDefinition(
        id=name, name=config.display_name(name),
        description=_GRAPH_TEXT[name], entry="route", nodes=nodes,
        edges=edges)


def graph_catalogue(live: bool = False, search_ok: bool = True,
                    evidence=None) -> GraphCatalogue:
    """Plain data for GET /api/graphs. Calls and loads nothing.
    evidence is the LocalNLI object when --nli is on, else None."""
    if evidence is None:
        about_evidence = ("The evidence (NLI) check is not connected, so a "
                          "request that uses retrieval cannot pass it.")
    else:
        about_evidence = (evidence_status(evidence) + " It is not the LLM "
                          "verifier: no verifier is offered unless its model "
                          "is approved, and offline there is none.")
    limits = dict(config.PROFILES[config.DEFAULT_PROFILE],
                  max_verifier_calls=config.MAX_VERIFIER_CALLS)
    return GraphCatalogue(
        version=GRAPH_DEFINITION_VERSION,
        mode="live" if live else "offline",
        outcomes=list(OUTCOMES), limits=limits,
        graphs=[_definition(n, live, search_ok, evidence)
                for n in EXPLORER_GRAPHS],
        limitations=[
            about_evidence,
            "Offline replies are scripted. No offline step is independent "
            "verification by a language model." if evidence is not None else
            "Offline replies are scripted and the offline verifier is "
            "fake. It is not independent verification.",
            "A high-risk request normally reaches human review before any "
            "verifier could run.",
            "No reliability data exists, so no answer can be ACCEPTED.",
            "Images are read only from the command line, before one of "
            "these graphs is chosen; no vision graph is shown.",
            "UNSUPPORTED_INPUT ends a request before any graph is chosen.",
            "Format and calculator checks are not timed steps. A blocked "
            "or failed model call may leave no step.",
        ])


def enable_live() -> None:
    """The one place live calls are switched on, for --live only."""
    from dotenv import load_dotenv

    # override: a stale key left in the window must not win
    load_dotenv(config.PROJECT_ROOT / ".env", override=True,
                encoding="utf-8-sig")
    executor.start_live_session()


def create_api(live: bool = False, retriever=None, nli=None):
    """The FastAPI application. Creating it makes no model call."""
    import fastapi
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from starlette.exceptions import HTTPException

    if live:
        enable_live()
    search = retriever or load_retriever()
    one_at_a_time = threading.Lock()
    memory: dict = {}                  # this process's requests (R2)
    retrieval_used = {"ok": False}     # True only after a real search ran
    # Not written as FastAPI(...): "streamlit run" scans this file for that
    # and would serve it as a web API instead of the Streamlit page.
    new_api = getattr(fastapi, "FastAPI")
    api = new_api(title="NeuroRoute", docs_url=None, redoc_url=None,
                  openapi_url=None)

    def error(status: int) -> JSONResponse:
        code, message = API_ERRORS.get(status, API_ERRORS[500])
        return JSONResponse({"error": {"code": code, "message": message}},
                            status_code=status)

    @api.exception_handler(RequestValidationError)
    def invalid(_request, _exc):            # never echo the input
        return error(422)

    @api.exception_handler(HTTPException)
    def refused(_request, exc):
        return error(exc.status_code)

    @api.middleware("http")
    async def guard(request, call_next):
        # Only this computer's names, so another site cannot point its
        # own name here (DNS rebinding).
        host = request.headers.get("host", "")
        name, colon, port = host.partition(":")
        if name not in LOCAL_HOSTS or (colon and not port.isdigit()):
            return error(400)
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin is not None and origin != f"http://{host}":
                return error(403)
            kind = request.headers.get("content-type", "")
            if kind.split(";")[0].strip().lower() != "application/json":
                return error(415)
            length = request.headers.get("content-length", "")
            if not length.isdigit() or int(length) > MAX_BODY_BYTES:
                return error(413)
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001 - no text leaves the server
            return error(500)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @api.get("/api/status")
    def status():
        unavailable = isinstance(search, UnavailableRetriever)
        limits = None
        if live:                          # reads a local count only
            try:
                used = executor.LiveLLM().attempts_today()
            except Exception:  # noqa: BLE001 - unknown, not zero
                used = None
            limits = {"daily_cap": config.DAILY_CALL_CAP,
                      "attempts_today": used}
        return {
            "mode": "live" if live else "offline",
            "model": config.MODELS["small"] if live else None,
            "limits": limits,
            "retrieval": {"available": not unavailable,
                          "message": search.message if unavailable else None},
            "examples": [{"id": name, "question": s.question,
                          "shows": None if live else s.shows}
                         for name, s in SCENARIOS.items()],
            "max_question_chars": MAX_QUESTION_CHARS,
            "busy": one_at_a_time.locked(),
        }

    @api.get("/api/graphs", response_model=GraphCatalogue)
    def graphs():                         # description only
        return graph_catalogue(
            live, not isinstance(search, UnavailableRetriever), nli)

    @api.get("/api/graphs/nodes", response_model=NodeCatalogue)
    def graph_nodes():                    # description only
        return node_catalogue()

    @api.get("/api/overview")
    def overview():                       # read-only; loads no model
        if isinstance(search, UnavailableRetriever):
            state = ("unavailable", search.message)
        else:
            state = ("loaded", "") if retrieval_used["ok"] else None
        return overview_view(live, nli, memory, state)

    @api.get("/api/traces")
    def traces(before: Optional[int] = fastapi.Query(None, ge=1,
                                                     le=2 ** 63 - 1),
               limit: int = fastapi.Query(HISTORY_LIMIT, ge=1,
                                          le=TRACE_PAGE_MAX)):   # read-only
        return trace_list_view(memory, before, limit)

    @api.get("/api/traces/{trace_id}")
    def trace(trace_id: str):             # read-only; an id is only looked up
        record, records = lookup_trace(memory, trace_id)
        if record is None:
            return error(404)
        if record.get("read_failed"):
            return error(503)
        return trace_detail(record, records)

    @api.get("/api/components")
    def components():                     # builds the report; loads no model
        if isinstance(search, UnavailableRetriever):
            state = ("unavailable", search.message)
        else:
            state = ("loaded", "") if retrieval_used["ok"] else None
        return component_view(live, nli, state)

    @api.get("/api/evaluation")
    def evaluation():
        return evaluation_view()

    @api.get("/api/configuration")
    def configuration():
        return configuration_view(live, nli is not None)

    # A plain "def": the Gemini backend refuses to run in an event loop.
    def valid(body: QueryRequest) -> bool:
        question = body.question.strip()
        return bool(question) and (live or body.scenario_id is None
                                   or body.scenario_id in SCENARIOS)

    def execute(body: QueryRequest, observer=None):
        """One request, start to finish. The caller holds the lock. Both
        /api/query and /api/query/stream run exactly this."""
        question = body.question.strip()
        extra = {} if nli is None else {"nli": nli}
        if observer is not None:       # only the stream asks for events
            extra["observer"] = observer
        if live:
            trace, passages, problem = run_live(question, search, **extra)
        else:
            trace, passages = run_demo(
                question, body.scenario_id or CUSTOM, search, **extra)
            problem = None
        reply = build_response(trace, passages, live, problem)
        remember(memory, trace, "Live request" if live else
                 "Scripted demo", live)
        retrieval_used["ok"] = retrieval_used["ok"] or bool(passages)
        return reply

    @api.post("/api/query", response_model=QueryResponse)
    def query(body: QueryRequest):
        if not valid(body):
            return error(422)
        if not one_at_a_time.acquire(blocking=False):
            return error(409)
        try:
            return execute(body)
        except Exception:  # noqa: BLE001 - no text leaves the server
            return error(500)
        finally:
            one_at_a_time.release()

    @api.post("/api/query/stream")
    def query_stream(body: QueryRequest):
        """The same request as /api/query, with the executor's events sent
        as they happen (Server-Sent Events). Everything that can fail is
        built BEFORE the lock is taken, and the lock is taken last, so a
        failed setup cannot leak it; a conflict is still a plain 409. A
        worker thread then owns the run: it finishes, saves the trace and
        releases the lock (once, in a finally) whether or not the browser
        stays. Frames: ": open", event frames, ": ping" heartbeats, then
        final_result (the /api/query body plus completeness fields) or
        stream_error."""
        from fastapi.encoders import jsonable_encoder
        from fastapi.responses import StreamingResponse

        if not valid(body):
            return error(422)
        out: queue.Queue = queue.Queue(
            maxsize=config.STREAM_EVENT_MAX + config.STREAM_RESERVED)
        # dropped: events this queue refused. received: events it accepted.
        seen = {"dropped": 0, "received": 0, "last_seq": 0,
                "terminal": None, "closed": False}
        done = object()

        def forward(event: dict) -> None:
            """The executor's observer. It runs on the executor's own
            delivery thread and never waits: a full queue drops the event
            and counts it. Closing frames have reserved room. Nothing is
            accepted once the run has ended."""
            if seen["closed"]:
                return
            if out.qsize() >= config.STREAM_EVENT_MAX:
                seen["dropped"] += 1
                return
            out.put_nowait(("event", event))
            seen["received"] += 1
            seen["last_seq"] = event.get("seq", seen["last_seq"])
            if event.get("type") == "execution_terminated":
                seen["terminal"] = event

        def closing(reply) -> tuple:
            """The last frame. complete means: the executor's closing
            event arrived, neither stage lost an event, and the events
            received are exactly the ones emitted (no gap)."""
            end = seen["terminal"]
            lost_upstream = None if end is None else end.get(
                "events_dropped")
            whole = (end is not None and seen["dropped"] == 0
                     and lost_upstream == 0
                     and seen["received"] == end.get("seq"))
            return ("final_result", {
                "type": "final_result", "result": jsonable_encoder(reply),
                "last_seq": seen["last_seq"],
                "events_received": seen["received"],
                "events_dropped": seen["dropped"],
                "executor_events_dropped": lost_upstream,
                "complete": whole})

        def work() -> None:
            frame = ("stream_error", {"type": "stream_error",
                                      "code": "internal_error"})
            try:
                try:
                    frame = closing(execute(body, forward))
                except Exception:  # noqa: BLE001 - a code, never the text
                    pass
            finally:
                seen["closed"] = True
                # The request is over (trace saved): free the lock now, so
                # a client that has its final frame can ask again at once.
                one_at_a_time.release()
            try:
                out.put_nowait(frame)
            finally:
                out.put_nowait((None, done))

        worker = threading.Thread(target=work, daemon=True)

        def frames():
            yield ": open\n\n"
            while True:
                try:
                    name, data = out.get(
                        timeout=config.STREAM_HEARTBEAT_SECONDS)
                except queue.Empty:
                    if not worker.is_alive() and out.empty():
                        return              # never wait on a dead worker
                    yield ": ping\n\n"
                    continue
                if data is done:
                    return
                yield f"event: {name}\ndata: {json.dumps(data)}\n\n"

        if not one_at_a_time.acquire(blocking=False):
            return error(409)
        try:
            worker.start()
        except Exception:  # noqa: BLE001
            one_at_a_time.release()
            return error(500)
        return StreamingResponse(frames(), media_type="text/event-stream",
                                 headers={"X-Accel-Buffering": "no"})

    return api


def serve(argv: list[str]) -> None:
    """python app.py --api [--live] [--nli] [--classifiers]"""
    import uvicorn

    use_classifiers(argv)
    nli = executor.LocalNLI() if "--nli" in argv else None
    uvicorn.run(create_api(live="--live" in argv, nli=nli), host=API_HOST,
                port=API_PORT)


if __name__ == "__main__":
    if "--image" in sys.argv[1:]:
        sys.exit(image_command(sys.argv[1:]))
    elif "--api" in sys.argv[1:]:
        serve(sys.argv[1:])
    else:
        main()
