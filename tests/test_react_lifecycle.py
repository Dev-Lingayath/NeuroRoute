"""R3: the safety/verification rows, the execution timeline and the
browser-local conversation history.

The TypeScript helpers (frontend/src/lib/lifecycle.ts and history.ts) are
run for real under Node. Their inputs are real offline API responses
(scripted replies, a fake verifier, local handbook search) or hand-made
payloads marked SYNTHETIC for shapes a healthy backend never sends. No
network, key file or Gemini request is used.
"""
from __future__ import annotations

import json
import shutil
import subprocess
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
SUM_Q = "What is 17 * 23 + 4?"
RISKY = "Can I share the admin password with a visitor?"
HANDBOOK = "According to the handbook, how many days of annual leave do I get?"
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


def ask(api, question, scenario=None):
    body = {"question": question}
    if scenario:
        body["scenario_id"] = scenario
    reply = api.post("/api/query", json=body)
    assert reply.status_code == 200, reply.text
    return reply.json()


# ------------------------------------------------------------- Node bridge
SCRIPT = """
const lc = await import(process.argv[2])
const hist = await import(process.argv[3])
let text = ''
for await (const part of process.stdin) text += part
const { code, input } = JSON.parse(text)
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor
const out = await new AsyncFunction('lc', 'hist', 'input', code)(lc, hist, input)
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
            [exe, str(script), (FRONT / "lib/lifecycle.ts").as_uri(), (FRONT / "lib/history.ts").as_uri()],
            input=json.dumps({"code": code, "input": input}), capture_output=True,
            text=True, encoding="utf-8", timeout=60)
        assert done.returncode == 0, done.stderr
        return json.loads(done.stdout)

    return run


def rows(node, response):
    out = node("return lc.safetyRows(input)", response)
    return {r["id"]: r for r in out}


# ======================================================= backend: recomposition
def test_response_carries_recomposition_codes_only(api):
    reply = ask(api, HANDBOOK)
    decisions = reply["recomposition"]
    assert decisions and decisions[0]["trigger"] == "format_not_found"
    assert {d["decision"] for d in decisions} <= {"attempt", "stop"}
    assert HANDBOOK not in json.dumps(decisions)
    allowed = set(app.RECOMPOSITION_FIELDS)
    assert all(set(d) <= allowed for d in decisions)
    assert ask(api, SUM_Q)["recomposition"] == []        # first path kept: nothing to report


# ======================================================= safety rows: real responses
def test_high_risk_request_is_human_review_with_unavailable_evidence_and_skipped_verifier(api, node):
    got = rows(node, ask(api, RISKY, FOUR))
    assert got["risk"]["disposition"] == "human_review" and "security access" in got["risk"]["value"]
    assert got["final"]["disposition"] == "human_review"
    assert got["nli"]["disposition"] == "unavailable"          # never a pass
    assert got["verify"]["disposition"] == "skipped"
    assert got["confidence"]["disposition"] == "not_measured"
    assert "no safety guarantee" not in got["final"]["value"].lower()
    assert got["escalation"]["disposition"] == "info" and "reask strict format" in got["escalation"]["value"]


def test_missing_evidence_model_is_unavailable_not_passed_for_a_handbook_answer(api, node):
    got = rows(node, ask(api, HANDBOOK, THREE))
    assert got["evidence"]["disposition"] == "info" and "passage" in got["evidence"]["value"]
    assert got["nli"]["disposition"] == "unavailable"
    assert got["final"]["disposition"] == "not_measured"       # RETURNED_UNVERIFIED


def test_a_calculator_answer_skips_evidence_and_is_never_verified(api, node):
    got = rows(node, ask(api, SUM_Q))
    assert got["evidence"]["disposition"] == "skipped"
    assert got["nli"]["disposition"] == "skipped" and got["verify"]["disposition"] == "skipped"
    assert got["final"]["disposition"] == "not_measured"
    assert got["confidence"]["value"] == "NOT MEASURED"


# ======================================================= safety rows: synthetic edge cases
def synth(**changes):
    """SYNTHETIC minimal response; every field the helpers read."""
    base = {"request_id": "r", "mode": "offline", "status": "RETURNED_UNVERIFIED", "status_meaning": "m",
            "reason": None, "stopped_early": False, "problem": None, "high_risk_outcome": None, "warnings": [],
            "graph": None, "route": None, "answer": None, "statement": None, "checks": [], "escalations": [],
            "steps": [], "usage": None, "passages": [], "reliability_text": None, "trace_saved": False,
            "composition": None, "recomposition": []}
    base.update(changes)
    return base


def comp(runs, final=("retrieve", "llm_small", "format_check", "nli_check", "verify")):
    nodes = [{"id": k, "kind": k, "label": k, "needs": [], "planned": True} for k in final]
    return {"mode": "dynamic", "nodes": nodes, "final_nodes": nodes, "runs": runs}


def run(kind, status, source="real", attempt=1, started=1.0, ms=2.0, **extra):
    return {"node": kind, "kind": kind, "label": kind, "status": status, "source": source,
            "attempt": attempt, "started_ms": started, "ms": ms, **extra}


def test_nothing_recorded_reads_as_unavailable_or_skipped_never_passed(node):
    got = rows(node, synth())
    assert got["risk"]["disposition"] == "unavailable" and got["routing"]["disposition"] == "unavailable"
    assert got["nli"]["disposition"] == "skipped" and got["verify"]["disposition"] == "skipped"
    assert all(r["disposition"] != "passed" for r in got.values())


def test_evidence_failure_that_is_a_verdict_is_failed_not_unavailable(node):
    checks = [{"name": "nli", "status": "fail", "reason": "claim 1 contradicts passage handbook:02:1"}]
    got = rows(node, synth(checks=checks, composition=comp([run("nli_check", "failed")])))
    assert got["nli"]["disposition"] == "failed"
    ok = rows(node, synth(checks=[{"name": "nli", "status": "pass", "reason": "all claims supported"}]))
    assert ok["nli"]["disposition"] == "passed"


def test_a_fake_verifier_run_is_not_verification(node):
    got = rows(node, synth(composition=comp([run("verify", "succeeded", source="fake")]),
                           checks=[{"name": "verifier", "status": "pass", "reason": "scripted"}]))
    assert got["verify"]["disposition"] == "not_measured" and "not verification" in got["verify"]["value"]
    real = rows(node, synth(composition=comp([run("verify", "succeeded", source="real")]),
                            checks=[{"name": "verifier", "status": "pass", "reason": "supported"}]))
    assert real["verify"]["disposition"] == "passed"
    failed = rows(node, synth(composition=comp([run("verify", "failed")]),
                              checks=[{"name": "verifier", "status": "fail", "reason": "unsupported"}]))
    assert failed["verify"]["disposition"] == "failed"


def test_failed_search_is_unavailable_evidence(node):
    got = rows(node, synth(composition=comp([run("retrieve", "failed", error="index missing")])))
    assert got["evidence"]["disposition"] == "unavailable" and "index missing" in got["evidence"]["detail"]


@pytest.mark.parametrize("status,expected", [
    ("HUMAN_REVIEW", "human_review"), ("ACCEPTED", "passed"), ("RETURNED_UNVERIFIED", "not_measured"),
    ("ERROR", "failed"), ("UNSUPPORTED_INPUT", "failed"), ("UNREADABLE_IMAGE", "failed")])
def test_every_final_disposition(node, status, expected):
    assert rows(node, synth(status=status))["final"]["disposition"] == expected


def test_confidence_is_never_a_number(node):
    got = rows(node, synth(status="RETURNED_UNVERIFIED", reliability_text="Insufficient data: 0 calibration cases"))
    assert got["confidence"]["value"] == "NOT MEASURED"
    assert "Insufficient data" in got["confidence"]["detail"]
    assert not any(ch.isdigit() for ch in got["confidence"]["value"])


# ======================================================= timeline
def test_timeline_for_an_escalated_request_uses_only_recorded_events(api, node):
    reply = ask(api, HANDBOOK, THREE)
    events = node("return lc.timeline(input)", reply)
    kinds = [e["kind"] for e in events]
    assert kinds[0] == "plan" and kinds[-1] == "end"
    assert "escalation" in kinds and "recomposition" in kinds and "node" in kinds
    node_events = [e for e in events if e["kind"] == "node"]
    starts = [e["startMs"] for e in node_events]
    assert starts == sorted(starts) and all(isinstance(s, (int, float)) for s in starts)
    for e in events:
        if e["kind"] != "node":
            assert e["startMs"] is None and "no time recorded" in e["timeNote"]
    esc = kinds.index("escalation")
    attempts = [e["detail"] for e in node_events]
    assert any("attempt 1" in (d or "") for d in attempts[:esc]) and any("attempt 2" in (d or "") for d in attempts)
    first_second = next(i for i, e in enumerate(events) if e["kind"] == "node" and "attempt 2" in (e["detail"] or ""))
    assert esc < first_second                               # escalation sits between the attempts
    assert [e["title"] for e in events if e["kind"] == "node"] == [r["label"] for r in sorted(
        reply["composition"]["runs"], key=lambda r: r["started_ms"])]


def test_timeline_for_a_human_review_has_that_event_and_no_invented_time(api, node):
    events = node("return lc.timeline(input)", ask(api, RISKY, FOUR))
    kinds = [e["kind"] for e in events]
    assert "human_review" in kinds and kinds.index("human_review") < kinds.index("end")
    human = events[kinds.index("human_review")]
    assert human["startMs"] is None and human["durationMs"] is None


def test_timeline_with_missing_records_says_not_recorded(node):
    events = node("return lc.timeline(input)", synth(status="ERROR", reason="boom"))
    assert [e["kind"] for e in events] == ["plan", "end"]
    assert events[0]["detail"] == "Not recorded for this request"
    assert events[0]["startMs"] is None


def test_timeline_shows_a_planner_stop_as_its_own_event(node):
    stop = {"n": 2, "trigger": "x", "decision": "stop", "action": "stop", "from_graph": "g", "to_graph": None,
            "nodes": [], "stop_reason": "no_step_for_x", "rationale": "no safe step targets 'x'"}
    events = node("return lc.timeline(input)", synth(composition=comp([]), recomposition=[stop]))
    assert any(e["kind"] == "recomposition" and "no safe path" in e["title"] for e in events)


def test_timeline_handles_runs_without_times_or_attempts(node):
    bare = [{"node": "retrieve", "kind": "retrieve", "status": "succeeded"},
            {"node": "llm_small", "kind": "llm_small", "status": "failed", "error": "boom"}]
    events = node("return lc.timeline(input)", synth(composition=comp(bare)))
    nodes = [e for e in events if e["kind"] == "node"]
    assert len(nodes) == 2 and all(e["startMs"] is None and "no time recorded" in e["timeNote"] for e in nodes)


# ======================================================= history
STORE = """
class Mem { constructor(){ this.d = {}; this.fail = false }
  getItem(k){ return k in this.d ? this.d[k] : null }
  setItem(k,v){ if (this.fail) throw new Error('quota'); this.d[k] = v }
  removeItem(k){ delete this.d[k] } }
"""


def convo(i=1, question="What is the capital of France?", result=None):
    return {"id": f"c{i}", "savedAt": "2026-12-06T10:00:00Z",
            "turns": [{"question": question, **({"result": result} if result else {})}]}


def test_history_round_trips_and_reopens(api, node):
    result = ask(api, SUM_Q)
    out = node(STORE + """
      const s = new Mem(); let list = []
      const saved = hist.saveConversation(s, list, input.conv)
      const back = hist.loadHistory(s)
      return { problem: saved.problem, n: back.conversations.length, again: back.conversations[0].turns[0].result.status,
               title: hist.titleOf(back.conversations[0]), raw: s.d[hist.HISTORY_KEY].length > 0 }
    """, {"conv": convo(result=result, question=SUM_Q)})
    assert out["problem"] is None and out["n"] == 1 and out["again"] == "RETURNED_UNVERIFIED"
    assert out["title"] == SUM_Q and out["raw"]


def test_saving_the_same_conversation_replaces_it_and_orders_newest_first(node):
    out = node(STORE + """
      const s = new Mem(); let l = []
      l = hist.saveConversation(s, l, input.a).conversations
      l = hist.saveConversation(s, l, input.b).conversations
      l = hist.saveConversation(s, l, { ...input.a, turns: [...input.a.turns, { question: 'second' }] }).conversations
      return l.map(c => [c.id, c.turns.length])
    """, {"a": convo(1), "b": convo(2)})
    assert out == [["c1", 2], ["c2", 1]]


def test_clearing_history_removes_everything(node):
    out = node(STORE + """
      const s = new Mem()
      hist.saveConversation(s, [], input)
      const before = s.getItem(hist.HISTORY_KEY) !== null
      const problem = hist.clearHistory(s)
      return { before, problem, after: s.getItem(hist.HISTORY_KEY), reloaded: hist.loadHistory(s) }
    """, convo())
    assert out["before"] and out["problem"] is None and out["after"] is None
    assert out["reloaded"] == {"conversations": [], "problem": None}


@pytest.mark.parametrize("raw,fragment", [
    ("{not json", "unreadable"),
    (json.dumps({"v": 99, "conversations": []}), "unknown version"),
    (json.dumps({"v": 1}), "unknown version"),
    (json.dumps([1, 2, 3]), "unknown version"),
    ("null", "unknown version")])
def test_malformed_or_outdated_history_is_ignored_safely(node, raw, fragment):
    out = node(STORE + "const s = new Mem(); s.d[hist.HISTORY_KEY] = input; return hist.loadHistory(s)", raw)
    assert out["conversations"] == [] and fragment in out["problem"]


def test_one_damaged_entry_does_not_discard_the_rest(node):
    good = convo(1)
    bad = [{"id": "x"}, {"id": "y", "savedAt": "t", "turns": []},
           {"id": "z", "savedAt": "t", "turns": [{"question": 5}]},
           {"id": "w", "savedAt": "t", "turns": [{"question": "q", "result": {"status": "OK"}}]}]
    out = node(STORE + "const s = new Mem(); s.d[hist.HISTORY_KEY] = JSON.stringify({v:1, conversations: input}); return hist.loadHistory(s)",
               [good, *bad])
    assert [c["id"] for c in out["conversations"]] == ["c1"] and "4 saved conversation(s)" in out["problem"]


def test_storage_that_fails_or_is_missing_never_throws(node):
    out = node(STORE + """
      const s = new Mem(); s.fail = true
      const a = hist.saveConversation(s, [], input)
      const b = hist.saveConversation(null, [], input)
      const c = hist.loadHistory(null)
      const thrower = { getItem(){ throw new Error('blocked') }, setItem(){}, removeItem(){ throw new Error('blocked') } }
      return { a: [a.conversations.length, a.problem], b: [b.conversations.length, b.problem], c, d: hist.loadHistory(thrower), e: hist.clearHistory(thrower) }
    """, convo())
    assert out["a"][0] == 1 and "could not be saved" in out["a"][1]
    assert out["b"][0] == 1 and "does not allow" in out["b"][1]
    assert out["c"]["conversations"] == [] and "does not allow" in out["c"]["problem"]
    assert "could not be read" in out["d"]["problem"] and "could not be cleared" in out["e"]


def test_secrets_never_reach_storage(api, node):
    result = ask(api, "What is the capital of France?")
    result["answer"] = {"text": f"key {CANARY}", "label": "x", "source": "scripted", "earlier": False,
                        "failed_checks": [], "requested_model": None, "served_model": None}
    result["reason"] = f"Bearer {'a' * 24}"
    result["composition"]["runs"][0]["input"] = {"api_key": "zz-synthetic", "text": CANARY}
    result["composition"]["runs"][0]["output"] = {"expression": "17 * 23 + 4"}
    result["apiKey"] = "zz-synthetic"
    conv = convo(1, question=f"my key is {CANARY} what is 2+2", result=result)
    raw = node(STORE + "const s = new Mem(); hist.saveConversation(s, [], input); return s.d[hist.HISTORY_KEY]", conv)
    assert CANARY not in raw and "zz-synthetic" not in raw and "a" * 24 not in raw
    assert "17 * 23" not in raw                          # node outputs are dropped
    assert "[redacted]" in raw


def test_passage_text_and_node_inputs_are_not_stored(api, node):
    result = ask(api, HANDBOOK, THREE)
    assert result["passages"][0]["text"] and any(r.get("input") for r in result["composition"]["runs"])
    saved = node(STORE + """
      const s = new Mem(); const l = hist.saveConversation(s, [], input).conversations
      return hist.loadHistory(s).conversations[0].turns[0].result
    """, convo(result=result, question=HANDBOOK))
    assert all(p["text"] == "" and p["id"] for p in saved["passages"])
    assert all("input" not in r and "output" not in r for r in saved["composition"]["runs"])
    assert saved["composition"]["runs"] and saved["status"] == result["status"]


def test_history_is_capped(node):
    out = node(STORE + """
      const s = new Mem(); let l = []
      for (let i = 0; i < 30; i++) l = hist.saveConversation(s, l, { id: 'c' + i, savedAt: 't', turns: [{ question: 'q' + i }] }).conversations
      const many = { id: 'big', savedAt: 't', turns: Array.from({ length: 50 }, (_, i) => ({ question: 'q' + i })) }
      const b = hist.saveConversation(s, [], many).conversations[0].turns.length
      const huge = { id: 'huge', savedAt: 't', turns: [{ question: 'x'.repeat(500000) }] }
      const h = hist.saveConversation(s, l, huge)
      return { n: l.length, newest: l[0].id, b, hugeKept: h.conversations.length, size: s.d[hist.HISTORY_KEY].length }
    """)
    assert out["n"] == 20 and out["newest"] == "c29" and out["b"] == 20 and out["hugeKept"] == 1


# ======================================================= static checks on the React code
def read(name):
    return (FRONT / name).read_text(encoding="utf-8")


def test_history_module_talks_to_no_server():
    text = read("lib/history.ts")
    for forbidden in ("fetch(", "XMLHttpRequest", "sendBeacon", "WebSocket", "import(", "document.cookie"):
        assert forbidden not in text, forbidden
    assert "localStorage" in text and "sessionStorage" not in text


def test_app_explains_history_is_local_and_offers_clear_and_reopen():
    text = read("App.tsx")
    for needed in ("Saved in this browser only", "not synced to other devices", "Clear history", "reopen(", "loadHistory", "saveConversation"):
        assert needed in text, needed
    assert "Restored from this browser's history" in text


def test_safety_and_lifecycle_views_are_wired_everywhere_a_response_is_shown():
    assert "SafetyPanel" in read("components/Intelligence.tsx")
    explorer, traces = read("components/Journey.tsx"), read("components/Traces.tsx")
    for text in (explorer, traces):
        assert "SafetyPanel" in text and "LifecycleTimeline" in text
    assert "recomposition" in read("lib/dashboard.ts")


def test_no_view_computes_confidence_or_a_safety_verdict_itself():
    for name in ("lib/lifecycle.ts", "components/Safety.tsx"):
        text = read(name)
        assert "Math.random" not in text and "confidence =" not in text.replace("id: 'confidence'", "")


def test_nothing_risky_was_switched_on():
    assert config.LIVE_CALLS_ENABLED is False
    assert app.load_similarity().scorer is None
    assert len(config.RISK_CATEGORIES) == 6


def test_trace_view_without_passages_does_not_claim_the_evidence_is_missing(api, node):
    ask(api, HANDBOOK, THREE)
    item = api.get("/api/traces").json()["records"][0]
    detail = api.get(f"/api/traces/{item['id']}").json()
    out = node("""const r = (await import(input.dash)).traceAsResult(input.detail); return lc.safetyRows(r).find(x => x.id === 'evidence')""",
               {"detail": detail, "dash": (FRONT / "lib/dashboard.ts").as_uri()})
    assert out["disposition"] == "info" and "not shown in trace views" in out["value"]
    # a live response that really found nothing is still reported as such
    none = rows(node, synth(composition=comp([run("retrieve", "succeeded")]), passages=[]))
    assert none["evidence"]["disposition"] == "unavailable" and "No passages" in none["evidence"]["value"]


def test_trace_and_conversation_agree_on_every_row_but_evidence_wording(api, node):
    reply = ask(api, RISKY, FOUR)
    item = api.get("/api/traces").json()["records"][0]
    detail = api.get(f"/api/traces/{item['id']}").json()
    live = rows(node, reply)
    traced = node("""const r = (await import(input.dash)).traceAsResult(input.detail); return lc.safetyRows(r)""",
                  {"detail": detail, "dash": (FRONT / "lib/dashboard.ts").as_uri()})
    traced = {r["id"]: r for r in traced}
    assert {k: v["disposition"] for k, v in live.items()} == {k: v["disposition"] for k, v in traced.items()}
