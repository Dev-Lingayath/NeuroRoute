"""R4 phase 4: the browser side of POST /api/query/stream.

frontend/src/lib/stream.ts is run for real under Node (native TypeScript
stripping). Its inputs are either the REAL offline stream from the API
(scripted replies, fake verifier, local handbook search; fetched with
TestClient) or hand-made frames marked SYNTHETIC for shapes a healthy
backend never sends. No network, key file or Gemini request is used."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app
import config
from test_api import BASE, _loopback  # noqa: F401
from test_app import fake_index, fake_search, this_computer_only  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
FRONT = ROOT / "frontend/src"
ONE, TWO, THREE, FOUR = app.SCENARIOS
CANARY = "AIzaSyCANARYcanary0123456789abcdefXYZ"


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("a test tried to read the key file")))
    monkeypatch.setattr(config, "CALLS_DB_PATH", tmp_path / "none.db")


@pytest.fixture
def api():
    return TestClient(app.create_api(), base_url=BASE)


def real_stream(api, name):
    reply = api.post("/api/query/stream", json={
        "question": app.SCENARIOS[name].question, "scenario_id": name})
    assert reply.status_code == 200
    return reply.text


# ------------------------------------------------------------- Node bridge
SCRIPT = """
const st = await import(process.argv[2])
let text = ''
for await (const part of process.stdin) text += part
const { code, input } = JSON.parse(text)
const enc = new TextEncoder()
// A Response whose body arrives in the given chunks (strings or byte arrays).
const body = (chunks, init = {}, fail = false) => new Response(new ReadableStream({
  start(c) {
    for (const x of chunks) c.enqueue(typeof x === 'string' ? enc.encode(x) : Uint8Array.from(x))
    if (fail) c.error(new Error('network down')); else c.close()
  } }), { status: 200, headers: { 'content-type': 'text/event-stream' }, ...init })
const json = (status, value) => new Response(JSON.stringify(value), { status, headers: { 'content-type': 'application/json' } })
// Every way to cut a string into two chunks.
const splits = (s) => Array.from({ length: s.length + 1 }, (_, i) => [s.slice(0, i), s.slice(i)])
const feed = (parts) => { const p = st.createSseParser(); const out = []; for (const x of parts) out.push(...p.push(x)); const end = p.finish(); out.push(...end.frames); return { out, end: { dangling: end.dangling }, comments: p.comments } }
const calls = []
const fetcher = (impl) => (url, init) => { calls.push([url, init && init.method]); return impl() }
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor
const out = await new AsyncFunction('st', 'input', 'body', 'json', 'splits', 'feed', 'fetcher', 'calls', code)(st, input, body, json, splits, feed, fetcher, calls)
console.log(JSON.stringify(out === undefined ? null : out))
"""


@pytest.fixture
def node(tmp_path):
    exe = shutil.which("node")
    if exe is None:
        pytest.skip("Node.js is not installed")
    script = tmp_path / "bridge.mjs"
    script.write_text(SCRIPT, encoding="utf-8")

    def run(code, input=None):
        done = subprocess.run(
            [exe, str(script), (FRONT / "lib/stream.ts").as_uri()],
            input=json.dumps({"code": code, "input": input}), capture_output=True,
            text=True, encoding="utf-8", timeout=90)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run


def frame(event, data):
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def ev(seq, type_, **rest):
    return {"type": type_, "seq": seq, "t_ms": float(seq), **rest}


def synthetic_stream(*events, final=None, tail=""):
    text = ": open\n\n" + "".join(frame("event", e) for e in events)
    if final is not None:
        text += frame("final_result", final)
    return text + tail


def final_frame(status="RETURNED_UNVERIFIED", complete=True, **kw):
    return {"type": "final_result", "result": {"status": status, "answer": {"text": "x"}}, "last_seq": 0,
            "events_received": kw.pop("received", 0), "events_dropped": 0,
            "executor_events_dropped": 0, "complete": complete, **kw}


RUN = """
const text = input.text
const chunks = input.chunks ?? [text]
const o = await st.streamQuery('q', undefined, () => {}, { fetchImpl: fetcher(() => body(chunks, input.init, input.fail)) })
return { verdict: o.verdict, message: o.message, status: o.result && o.result.status, httpStatus: o.httpStatus,
  p: { events: o.progress.events, missing: o.progress.missing, malformed: o.progress.malformed,
       heartbeats: o.progress.heartbeats, unknown: o.progress.unknown, graph: o.progress.graph,
       terminated: o.progress.terminated, nodes: o.progress.nodes, escalations: o.progress.escalations,
       recompositions: o.progress.recompositions, streamError: o.progress.streamError,
       truncated: o.progress.truncated, outOfOrder: o.progress.outOfOrder, log: o.progress.log.map(l => l.type + ':' + l.seq),
       problems: st.historyProblems(o.progress), chips: st.chips(o.progress) }, calls: calls.length }
"""


def run_stream(node, text, **kw):
    return node(RUN, {"text": text, **kw})


# ============================================================ the parser
SAMPLE = ": open\n\nevent: event\ndata: {\"a\": 1}\n\n: ping\n\nevent: final_result\ndata: {\"b\": \"é✓\"}\n\n"


def test_the_parser_gives_the_same_frames_for_every_split_point(node):
    out = node("""
      const whole = feed([input]).out
      const same = splits(input).every(([a, b]) => JSON.stringify(feed([a, b]).out) === JSON.stringify(whole))
      const bytewise = JSON.stringify(feed([...input]).out) === JSON.stringify(whole)
      return { same, bytewise, whole }""", SAMPLE)
    assert out["same"] and out["bytewise"]
    assert out["whole"] == [{"event": "event", "data": '{"a": 1}'},
                            {"event": "final_result", "data": '{"b": "é✓"}'}]


def test_several_events_in_one_chunk_and_one_event_over_many(node):
    out = node("""
      const three = feed([input.join('')]).out.length
      const split = feed(input.join('').match(/.{1,7}/gs)).out.length
      return { three, split }""", [frame("event", {"n": i}) for i in range(3)])
    assert out == {"three": 3, "split": 3}


def test_heartbeats_are_counted_and_never_returned_as_frames(node):
    out = node("return feed(input)", [": ping\n\n", ": ping\r\n\r\n", "event: event\ndata: {}\n\n: ping\n\n"])
    assert out["comments"] == 3 and out["out"] == [{"event": "event", "data": "{}"}]


@pytest.mark.parametrize("eol", ["\r\n", "\r", "\n"])
def test_every_line_ending_works_even_split_between_cr_and_lf(node, eol):
    text = f"event: event{eol}data: {{\"n\": 1}}{eol}{eol}event: x{eol}data: 2{eol}{eol}"
    out = node("""
      const whole = feed([input]).out
      const every = splits(input).every(([a, b]) => JSON.stringify(feed([a, b]).out) === JSON.stringify(whole))
      return { whole, every }""", text)
    assert out["every"] and out["whole"] == [{"event": "event", "data": '{"n": 1}'},
                                             {"event": "x", "data": "2"}]


def test_multi_line_data_default_event_name_and_optional_space(node):
    out = node("return feed([input]).out", "data: one\ndata:two\n\nevent:named\ndata: y\n\n")
    assert out == [{"event": "message", "data": "one\ntwo"}, {"event": "named", "data": "y"}]


def test_multibyte_characters_split_across_network_chunks_survive(node):
    out = node("""
      const bytes = [...new TextEncoder().encode('event: event\\ndata: {"type": "something_new", "seq": 1, "t": "é✓"}\\n\\n')]
      const r = await st.streamQuery('q', undefined, () => {}, { fetchImpl: fetcher(() =>
        body(bytes.map((b) => [b]), {})) })
      return r.progress.malformed""")
    assert out == 0           # the character was decoded whole, so the JSON parsed


def test_an_unfinished_event_at_the_end_is_reported_not_delivered(node):
    out = node("""
      const p = st.createSseParser(); const frames = p.push(input); return { frames, end: { dangling: p.finish().dangling } }""",
               'event: event\ndata: {"a": 1}\n\nevent: event\ndata: {"b"')
    assert len(out["frames"]) == 1 and out["end"] == {"dangling": True}


# ============================================================ events, real stream
@pytest.mark.parametrize("name", [ONE, TWO, THREE, FOUR])
def test_the_real_stream_is_confirmed_for_every_scenario(api, node, name):
    text = real_stream(api, name)
    got = run_stream(node, text, chunks=re.findall(r".{1,13}", text, flags=re.S))   # arbitrary chunking
    assert got["verdict"] == "confirmed" and got["calls"] == 1
    p = got["p"]
    assert p["problems"] == [] and p["malformed"] == 0 and p["missing"] == 0
    assert p["terminated"]["status"] == got["status"]
    assert p["log"][0].startswith("graph_composed") and p["log"][-1].startswith("execution_terminated")
    plain = api.post("/api/query", json={"question": app.SCENARIOS[name].question, "scenario_id": name}).json()
    assert got["status"] == plain["status"]


def test_escalation_recomposition_and_second_attempt_are_shown(api, node):
    got = run_stream(node, real_stream(api, TWO))
    p = got["p"]
    assert p["graph"] and p["escalations"] and p["recompositions"]
    assert p["recompositions"][0]["trigger"] == "calculator" and p["recompositions"][0]["decision"] == "attempt"
    assert {n["attempt"] for n in p["nodes"]} == {1, 2}
    assert any(n["status"] == "failed" and n["node"] == "calc_check" for n in p["nodes"])
    order = [x.split(":")[0] for x in p["log"]]
    assert order.index("graph_recomposed") < order.index("escalation_requested")
    assert p["heartbeats"] == 0                                # a fast run sends no keep-alive
    assert all(not x.startswith(":") for x in p["log"])


def test_the_real_high_risk_stream_ends_in_human_review(api, node):
    got = run_stream(node, real_stream(api, FOUR))
    assert got["status"] == "HUMAN_REVIEW" and got["verdict"] == "confirmed"


def test_node_chips_use_only_what_arrived(api, node):
    p = run_stream(node, real_stream(api, ONE))["p"]
    assert {c["state"] for c in p["chips"]} <= {"succeeded", "skipped", "failed"}
    assert all(not c["added"] for c in p["chips"])


def test_every_event_type_is_handled_synthetic(node):
    events = [
        ev(1, "graph_composed", graph="reason", mode="dynamic", node_count=2, order=["llm_large", "format_check"],
           nodes=[{"id": "llm_large", "kind": "llm_large", "needs": []},
                  {"id": "format_check", "kind": "format_check", "needs": ["llm_large"]}]),
        ev(2, "node_started", node="llm_large", kind="llm_large", attempt=1),
        ev(3, "node_completed", node="llm_large", kind="llm_large", attempt=1, status="succeeded", duration_ms=12.5, source="scripted"),
        ev(4, "node_failed", node="format_check", kind="format_check", attempt=1, status="failed", duration_ms=1, source="real", error="format_not_found"),
        ev(5, "node_skipped", node="verify", kind="verify", attempt=1, status="skipped", source="fake", reason="an earlier check failed"),
        ev(6, "graph_recomposed", n=1, trigger="format_not_found", decision="attempt", action="use_large_model",
           from_graph="fast", to_graph="reason", nodes=["llm_large"], stop_reason=None),
        ev(7, "escalation_requested", n=1, reason="format_not_found", action="use_large_model", checks_before={"format": "fail"}),
        ev(8, "execution_terminated", status="RETURNED_UNVERIFIED", reason="no_reliability", final_graph="reason",
           model_calls=2, wall_ms=33.1, events_emitted=8, events_dropped=0),
    ]
    got = run_stream(node, synthetic_stream(*events, final=final_frame(received=8)))
    p = got["p"]
    assert got["verdict"] == "confirmed" and p["events"] == 8 and p["graph"] == "reason"
    states = {n["node"]: (n["status"], n["durationMs"], n["source"], n["error"], n["reason"]) for n in p["nodes"]}
    assert states["llm_large"] == ("succeeded", 12.5, "scripted", None, None)
    assert states["format_check"][0] == "failed" and states["format_check"][3] == "format_not_found"
    assert states["verify"][0] == "skipped" and states["verify"][4] == "an earlier check failed"
    assert p["escalations"][0]["action"] == "use_large_model"
    assert p["recompositions"][0]["to"] == "reason"
    assert p["terminated"]["status"] == "RETURNED_UNVERIFIED" and p["terminated"]["modelCalls"] == 2
    kinds = [c["id"] for c in p["chips"]]
    # verify was never in the plan, so it is shown as ADDED, not as planned
    assert kinds == ["llm_large", "format_check", "verify"]
    assert [c["added"] for c in p["chips"]] == [False, False, True]


def test_a_running_node_and_a_node_with_no_event_yet(node):
    events = [ev(1, "graph_composed", graph="g", mode="dynamic", node_count=2, order=["a", "b"],
                 nodes=[{"id": "a", "kind": "a", "needs": []}, {"id": "b", "kind": "b", "needs": ["a"]}]),
              ev(2, "node_started", node="a", kind="a", attempt=1)]
    got = run_stream(node, synthetic_stream(*events))        # the stream just stops here
    states = {c["id"]: c["state"] for c in got["p"]["chips"]}
    assert states == {"a": "running", "b": "waiting"}        # waiting = no event, nothing more
    assert got["verdict"] == "no_result"


def test_a_node_added_by_the_planner_is_marked_added(node):
    events = [ev(1, "graph_composed", graph="g", mode="dynamic", node_count=1, order=["a"],
                 nodes=[{"id": "a", "kind": "a", "needs": []}]),
              ev(2, "node_started", node="llm_large", kind="llm_large", attempt=2),
              ev(3, "node_completed", node="llm_large", kind="llm_large", attempt=2, status="succeeded", duration_ms=1, source="real")]
    chips = run_stream(node, synthetic_stream(*events))["p"]["chips"]
    assert [(c["id"], c["added"]) for c in chips] == [("a", False), ("llm_large", True)]


# ============================================================ errors and incompleteness
def test_stream_error_is_a_distinct_failure_with_no_result(node):
    text = synthetic_stream(ev(1, "graph_composed", graph="g", mode="dynamic", node_count=0, order=[], nodes=[]),
                            tail=frame("stream_error", {"type": "stream_error", "code": "internal_error"}))
    got = run_stream(node, text)
    assert got["verdict"] == "stream_error" and got["status"] is None and got["calls"] == 1
    assert "internal_error" in got["message"] and "not sent again" in got["message"].lower()


def test_missing_final_result_is_reported_and_nothing_is_requested_again(node):
    events = [ev(1, "graph_composed", graph="g", mode="dynamic", node_count=0, order=[], nodes=[])]
    got = run_stream(node, synthetic_stream(*events))
    assert got["verdict"] == "no_result" and got["status"] is None and got["calls"] == 1
    assert "without a confirmed result" in got["message"] and "not sent again" in got["message"].lower()
    assert "terminated" not in got["message"]
    assert any("execution_terminated" in x for x in got["p"]["problems"])


def test_a_connection_that_breaks_while_reading(node):
    got = run_stream(node, synthetic_stream(ev(1, "node_started", node="a", kind="a", attempt=1)), fail=True)
    assert got["verdict"] == "interrupted" and got["calls"] == 1 and got["status"] is None


def test_the_page_leaving_is_not_a_cancel(node):
    got = node("""
      const c = new AbortController()
      let n = 0
      const o = await st.streamQuery('q', undefined, () => { if (++n === 1) c.abort() },
        { signal: c.signal, fetchImpl: (u, i) => { calls.push(1); return Promise.resolve(new Response(new ReadableStream({
          pull(ctl) { return new Promise((res, rej) => { i.signal.addEventListener('abort', () => rej(new Error('aborted'))); ctl.enqueue(new TextEncoder().encode(': open\\n\\n')); }) } }),
          { status: 200, headers: { 'content-type': 'text/event-stream' } })) } })
      return { verdict: o.verdict, message: o.message, calls: calls.length }""")
    assert got["verdict"] == "left" and got["calls"] == 1
    assert "does not cancel" in got["message"] and "not sent again" in got["message"].lower()


def test_a_final_result_with_gaps_is_shown_but_flagged_incomplete(node):
    events = [ev(1, "graph_composed", graph="g", mode="dynamic", node_count=0, order=[], nodes=[]),
              ev(4, "execution_terminated", status="RETURNED_UNVERIFIED", reason="r", final_graph="g",
                 model_calls=1, wall_ms=1, events_emitted=4, events_dropped=2)]
    got = run_stream(node, synthetic_stream(*events, final=final_frame(complete=False, received=2,
                                                                       executor_events_dropped=2)))
    assert got["verdict"] == "result_incomplete" and got["status"] == "RETURNED_UNVERIFIED"
    assert got["p"]["missing"] == 2
    text = " ".join(got["p"]["problems"]) + got["message"]
    assert "never arrived" in text and "dropped 2" in text and "incomplete" in got["message"]


def test_dropped_events_in_the_stream_stage_are_flagged(node):
    events = [ev(1, "graph_composed", graph="g", mode="dynamic", node_count=0, order=[], nodes=[]),
              ev(2, "execution_terminated", status="X", reason="r", final_graph="g", model_calls=0, wall_ms=1,
                 events_emitted=2, events_dropped=0)]
    got = run_stream(node, synthetic_stream(*events, final=final_frame(complete=False, received=2, events_dropped=3)))
    assert got["verdict"] == "result_incomplete" and "stream dropped 3" in " ".join(got["p"]["problems"])


def test_the_server_counting_more_events_than_arrived_is_flagged(node):
    events = [ev(1, "graph_composed", graph="g", mode="dynamic", node_count=0, order=[], nodes=[]),
              ev(2, "execution_terminated", status="X", reason="r", final_graph="g", model_calls=0, wall_ms=1,
                 events_emitted=2, events_dropped=0)]
    got = run_stream(node, synthetic_stream(*events, final=final_frame(complete=True, received=5)))
    assert got["verdict"] == "result_incomplete"
    assert "counted 5 events sent but 2 were received" in " ".join(got["p"]["problems"])


def test_the_real_stream_with_no_room_for_events_is_flagged_incomplete(api, node, monkeypatch):
    monkeypatch.setattr(config, "STREAM_EVENT_MAX", 0)
    got = run_stream(node, real_stream(api, TWO))
    assert got["verdict"] == "result_incomplete" and got["status"] == "RETURNED_UNVERIFIED"
    assert got["p"]["events"] == 0
    assert any("execution_terminated" in x for x in got["p"]["problems"])


def test_malformed_frames_are_counted_and_never_crash(node):
    text = ("event: event\ndata: {not json\n\nevent: event\ndata: [1,2]\n\nevent: event\ndata: {\"type\": \"node_started\"}\n\n"
            "event: final_result\ndata: {\"result\": 5}\n\nevent: mystery\ndata: {}\n\n"
            + frame("event", ev(1, "graph_composed", graph="g", mode="dynamic", node_count=0, order=[], nodes=[])))
    got = run_stream(node, text)
    assert got["p"]["malformed"] == 4 and got["p"]["unknown"] == 1 and got["p"]["events"] == 1
    assert got["verdict"] == "no_result" and got["status"] is None       # a bad final_result is no result


def test_repeated_and_out_of_order_events_are_ignored_and_flagged(node):
    a = ev(1, "node_started", node="a", kind="a", attempt=1)
    got = run_stream(node, synthetic_stream(a, a, ev(3, "node_started", node="b", kind="b", attempt=1),
                                            ev(2, "node_started", node="c", kind="c", attempt=1)))
    p = got["p"]
    assert p["events"] == 2 and p["outOfOrder"] == 2 and p["missing"] == 1
    assert [n["node"] for n in p["nodes"]] == ["a", "b"]


def test_an_unknown_event_type_is_counted_not_drawn(node):
    got = run_stream(node, synthetic_stream(ev(1, "something_new", detail="x")))
    assert got["p"]["unknown"] == 1 and got["p"]["nodes"] == []


def test_heartbeats_between_events_are_counted_only(node):
    text = ": open\n\n: ping\n\n" + frame("event", ev(1, "node_started", node="a", kind="a", attempt=1)) + ": ping\n\n"
    got = run_stream(node, text)
    assert got["p"]["heartbeats"] == 2 and got["p"]["events"] == 1 and got["p"]["log"] == ["node_started:1"]


# ============================================================ HTTP failures
def http(node, status, body):
    return node("""
      const o = await st.streamQuery('q', undefined, () => {}, { fetchImpl: fetcher(() => json(input.status, input.body)) })
      return { verdict: o.verdict, message: o.message, httpStatus: o.httpStatus, result: o.result, calls: calls.length }""",
                {"status": status, "body": body})


def test_409_is_a_conflict_with_the_servers_own_words(node):
    code, message = app.API_ERRORS[409]
    got = http(node, 409, {"error": {"code": code, "message": message}})
    assert got == {"verdict": "conflict", "message": message, "httpStatus": 409, "result": None, "calls": 1}


def test_422_is_an_invalid_question(node):
    code, message = app.API_ERRORS[422]
    got = http(node, 422, {"error": {"code": code, "message": message}})
    assert got["verdict"] == "invalid" and got["message"] == message and got["calls"] == 1


def test_the_real_backend_errors_reach_the_client_shape(api):
    assert api.post("/api/query/stream", json={"question": ""}).json()["error"]["message"] == app.API_ERRORS[422][1]


def test_other_http_failures_and_non_streams_are_reported(node):
    assert http(node, 500, None)["verdict"] == "http_error"
    assert http(node, 404, {"error": {"message": "not here"}})["message"] == "not here"
    got = node("""
      const o = await st.streamQuery('q', undefined, () => {}, { fetchImpl: fetcher(() =>
        new Response('<html>', { status: 200, headers: { 'content-type': 'text/html' } })) })
      return { verdict: o.verdict, message: o.message, calls: calls.length }""")
    assert got["verdict"] == "http_error" and "older version" in got["message"] and got["calls"] == 1


def test_a_failed_connection_is_reported_once_and_never_retried(node):
    got = node("""
      const o = await st.streamQuery('q', undefined, () => {}, { fetchImpl: fetcher(() => Promise.reject(new TypeError('Failed to fetch'))) })
      return { verdict: o.verdict, message: o.message, calls: calls.length }""")
    assert got["verdict"] == "connection_failed" and got["calls"] == 1
    assert "may or may not have received" in got["message"] and "not sent again" in got["message"].lower()


def test_the_request_is_one_post_with_the_documented_body(node):
    got = node("""
      let seen
      await st.streamQuery('hello', 'The scenario', () => {}, { fetchImpl: (u, i) => { seen = { u, m: i.method, b: JSON.parse(i.body), h: i.headers }; return Promise.reject(new Error('x')) } })
      return seen""")
    assert got == {"u": "/api/query/stream", "m": "POST",
                   "b": {"question": "hello", "scenario_id": "The scenario"},
                   "h": {"Content-Type": "application/json"}}


# ============================================================ how the page uses it (static)
APP = (FRONT / "App.tsx").read_text(encoding="utf-8")
LIB = (FRONT / "lib/stream.ts").read_text(encoding="utf-8")


def test_a_second_submit_is_blocked_while_one_is_running():
    submit = APP[APP.index("async function submit"):APP.index("function onKey")]
    assert "inFlight.current" in submit.split("streamQuery")[0]
    assert submit.index("inFlight.current = true") < submit.index("await streamQuery")
    assert submit.rindex("inFlight.current = false") > submit.index("await streamQuery")
    assert "disabled={!status || running" in APP


def test_there_is_no_fallback_or_retry_after_streaming_begins():
    assert "postQuery" not in APP
    assert "'/api/query'" not in LIB and '"/api/query"' not in LIB
    assert LIB.count("call('/api/query/stream'") == 1
    assert not re.search(r"setTimeout|retry\(|for \(let attempt", LIB)


def test_leaving_the_page_only_stops_reading():
    assert "watching.current?.abort()" in APP and "signal: controller.signal" in APP


def test_streaming_state_is_never_saved_to_history():
    save = APP[APP.index("const next = saveConversation"):APP.index("setSaved(next.conversations)")]
    assert "turns.map(({ question, result, error }) => ({ question, result, error }))" in save
    assert "progress" not in save and "streamNote" not in save


def test_the_stream_client_reads_no_secrets_and_makes_no_other_request():
    assert not re.search(r"localStorage|sessionStorage|document\.cookie|import\.meta\.env|process\.env", LIB)
    assert LIB.count("fetch(") == 1


def test_the_answer_comes_only_from_final_result():
    assert "p.final.result" in LIB
    live = (FRONT / "components/LiveProgress.tsx").read_text(encoding="utf-8")
    assert "answer" not in live.lower().replace("the answer is not here", "")
    assert "AnswerCard" in APP and APP.count("<AnswerCard") == 1


def test_defaults_are_unchanged():
    assert config.SIMILARITY_ENABLED is False and len(config.RISK_CATEGORIES) == 6


def test_a_later_attempt_does_not_inherit_the_earlier_attempts_results(api, node):
    """During attempt 2 the checks have no event yet: they must read
    "waiting", with the earlier failure kept apart, not shown as current."""
    blank = chr(10) * 2
    frames = real_stream(api, TWO).split(blank)
    first = next(i for i, f in enumerate(frames) if '"attempt": 2' in f)
    resumed = blank.join(frames[:first + 1]) + blank        # stop right after attempt 2 begins
    got = run_stream(node, resumed)
    states = {c["id"]: (c["state"], c["earlier"]) for c in got["p"]["chips"]}
    assert states["llm_large"][0] == "running"
    assert states["format_check"] == ("waiting", "succeeded")
    assert states["calc_check"] == ("waiting", "failed")
