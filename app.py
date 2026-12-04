"""NeuroRoute demonstration (Streamlit).

Run:       streamlit run app.py              (offline, the default)
Live mode: streamlit run app.py -- --live    (real Gemini calls)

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

import sys
from dataclasses import dataclass
from typing import Optional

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


# ------------------------------------------------------ one request
def run_demo(question: str, scenario_name: str = CUSTOM,
             retriever=None) -> tuple[config.Trace, list]:
    """(trace, passages found). A script is used only for its own exact
    question, so a changed question never gets a canned answer."""
    scenario = SCENARIOS.get(scenario_name)
    if scenario and question.strip() != scenario.question:
        scenario = None
    search = Recording(retriever or load_retriever())
    components = executor.Components(
        llm=ScriptedModel(scenario), retriever=search, nli=None,
        verifier=executor.FakeVerifier())      # reviews nothing
    trace = executor.run(config.Query("demo", question), components)
    return trace, search.found


def run_live(question: str, retriever, llm=None):
    """(trace, passages, problem). Real model only; never a script."""
    llm = llm or executor.LiveLLM()
    llm.problem = None
    search = Recording(retriever)
    components = executor.Components(llm=llm, retriever=search, nli=None)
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
    if live:
        from dotenv import load_dotenv
        # override: a stale key left in the window must not win
        load_dotenv(config.PROJECT_ROOT / ".env", override=True,
                    encoding="utf-8-sig")
        executor.start_live_session()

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

    with st.container(border=True):
        name = st.selectbox("Scenario", [*SCENARIOS, CUSTOM])
        scenario = SCENARIOS.get(name)
        if scenario and not live:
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
    if not live:
        trace, passages = run_demo(question, name, retriever)
        show_result(st, trace, passages)
        return
    try:
        with st.spinner("Calling Gemini..."):
            trace, passages, problem = run_live(question, retriever)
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

    st.subheader("Routing flow")
    st.mermaid_chart(flow_diagram(trace, live),
                     alt="Stages this request went through: " + ", ".join(
                         title for title, _ in flow_stages(trace, live)))

    left, right = st.columns(2, gap="medium")
    with left:
        if trace.answer is not None:
            with st.container(border=True):
                st.subheader(answer_label(trace, live, problem))
                if live and stopped_early(trace, problem):
                    why = problem or f"reason {trace.totals.get('reason')}"
                    st.error("This is NOT the result of a successful "
                             f"request. A later step failed: {why}")
                failed = [c.name for c in trace.checks.values()
                          if c.status == "fail"]
                if live and failed:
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
                st.table([{"check": c.name, "status": c.status,
                           "why": c.reason or ""}
                          for c in trace.checks.values()])

    if trace.escalations:
        st.subheader("Escalations")
        st.table([{"n": e["n"], "failed": e["reason"],
                   "action": e["action"]} for e in trace.escalations])
    if trace.steps:
        st.subheader("Execution trace")
        st.table(step_rows(trace))
    if trace.graph is not None:
        with st.expander("Why this route", icon=":material/help:"):
            st.json(trace.steps[0].detail)
    if passages:
        with st.expander("Handbook passages found (MiniLM semantic search)",
                         icon=":material/description:"):
            st.caption("Similarity is closeness of text. It does NOT show "
                       "that a passage answers the question or that any "
                       "answer is correct.")
            for passage in passages:
                with st.container(border=True):
                    st.text(f"{passage.title}  [{passage.id}]\n"
                            f"similarity {passage.score:.3f}  "
                            f"distance {passage.distance:.3f}")
                    st.text(passage.text)


if __name__ == "__main__":
    main()
