"""NeuroRoute demonstration (Streamlit).

Run:       streamlit run app.py              (offline, the default)
Live mode: streamlit run app.py -- --live    (real Gemini calls)
Local API: python app.py --api [--live]      (127.0.0.1:8000, for the
           browser front end; same two modes, fixed at startup)
Add --nli to any of these to switch on the local evidence model. It is
off by default; the notes about "no evidence model" apply when it is off.

Live mode loads the API key from .env, uses the LIVE_DEMO settings in
config.py (small model only, daily cap) and sends the question and the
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

import re
import sys
import threading
from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

import config
import data_prep
import executor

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
             retriever=None, nli=None) -> tuple[config.Trace, list]:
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
        verifier=None if evidence else executor.FakeVerifier())
    trace = executor.run(config.Query("demo", question), components)
    return trace, search.found


def run_live(question: str, retriever, llm=None, nli=None):
    """(trace, passages, problem). Real model only; never a script."""
    llm = llm or executor.LiveLLM()
    llm.problem = None
    search = Recording(retriever)
    evidence = _evidence(nli, search)
    components = executor.Components(llm=llm, retriever=search, nli=evidence)
    # The evidence check can lead to "add a verifier". Offer one only if
    # its model is approved, so an answered request is not turned into an
    # ERROR by a call that must be blocked. Nothing is accepted without it.
    if evidence and (config.MODELS.get("verifier")
                     not in config.APPROVED_LIVE_MODELS):
        components.verifier = None
    trace = executor.run(config.Query("live", question), components)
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
             "status": CHECK_BADGES.get(c.status, _plain(c.status)),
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


def main() -> None:
    import streamlit as st

    live = "--live" in sys.argv[1:]
    nli_on = "--nli" in sys.argv[1:]
    if live:
        enable_live()

    st.set_page_config(page_title="NeuroRoute demo", layout="wide",
                       page_icon=":material/alt_route:")
    st.title(":material/alt_route: NeuroRoute")
    st.caption("Adaptive routing with an independent safety gate, for "
               "enterprise knowledge assistants")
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

    @st.cache_resource
    def ready(kb_dir: str):         # a failure raises, so is not cached
        return data_prep.HandbookRetriever()

    try:
        retriever = ready(str(config.KB_DIR))
    except Exception as exc:
        reason = (str(exc) if isinstance(exc, data_prep.RetrievalUnavailable)
                  else f"could not start ({type(exc).__name__})")
        retriever = UnavailableRetriever(reason)
        st.error(f"RETRIEVAL UNAVAILABLE: {reason}")

    @st.cache_resource
    def evidence_model(folder: str):    # one load for the whole server
        return executor.LocalNLI(folder=folder)

    nli = None
    if nli_on:
        nli = evidence_model(str(executor.LocalNLI().folder))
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
        run_clicked = st.button("Run", type="primary",
                                icon=":material/play_arrow:")
    if not run_clicked:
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
    if not live:
        trace, passages = run_demo(question, name, retriever, nli)
        show_result(st, trace, passages)
        return
    try:
        with st.spinner("Calling Gemini..."):
            trace, passages, problem = run_live(question, retriever, nli=nli)
    except Exception as exc:        # type name only
        st.error(f"Live mode could not start ({type(exc).__name__}).")
        return
    show_result(st, trace, passages, live=True, problem=problem)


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
            f"Final graph: {config.display_name(final)}. {calls}. Reasoning "
            "and retrieval come from keyword fallback rules; no trained "
            "classifier exists yet. The risk gate uses rules only here.")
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
}


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    scenario_id: Optional[str] = Field(default=None, max_length=100)


class AnswerOut(BaseModel):
    text: str
    label: str
    source: str                          # scripted | new | cache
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
        source = ("scripted" if not live else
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
        trace_saved=bool(totals.get("trace_saved")))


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
              "Keyword rules label the question. A separate rule-based "
              "risk gate can override them."),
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
        edge("triage", "to_grounded", "answer not found, and search is "
             "relevant enough (no cut-off is set)",
             "dormant" if config.RETRIEVAL_CUTOFF is None else "active",
             "add_retrieval", ("format_not_found",))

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
            "A vision configuration is defined but cannot be reached, so "
            "it is not shown.",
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

    # A plain "def": the Gemini backend refuses to run in an event loop.
    @api.post("/api/query", response_model=QueryResponse)
    def query(body: QueryRequest):
        question = body.question.strip()
        if not question or (not live and body.scenario_id is not None
                            and body.scenario_id not in SCENARIOS):
            return error(422)
        if not one_at_a_time.acquire(blocking=False):
            return error(409)
        try:
            extra = {} if nli is None else {"nli": nli}
            if live:
                trace, passages, problem = run_live(question, search, **extra)
            else:
                trace, passages = run_demo(
                    question, body.scenario_id or CUSTOM, search, **extra)
                problem = None
            return build_response(trace, passages, live, problem)
        except Exception:  # noqa: BLE001 - no text leaves the server
            return error(500)
        finally:
            one_at_a_time.release()

    return api


def serve(argv: list[str]) -> None:
    """python app.py --api [--live] [--nli]"""
    import uvicorn

    nli = executor.LocalNLI() if "--nli" in argv else None
    uvicorn.run(create_api(live="--live" in argv, nli=nli), host=API_HOST,
                port=API_PORT)


if __name__ == "__main__":
    if "--api" in sys.argv[1:]:
        serve(sys.argv[1:])
    else:
        main()
