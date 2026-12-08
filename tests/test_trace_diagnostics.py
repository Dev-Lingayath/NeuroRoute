"""Trace diagnostics: failed model calls, code version, knowledge-base
identity, and loading older traces.

TEST DOUBLES ONLY: the fake model backend, a fake clock, a fake embedder
and temporary databases, folders and Git repositories. Nothing here calls
a real model or measures answer quality."""
from __future__ import annotations

import dataclasses
import json
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import app
import config
import data_prep
import executor
import llm_client
from test_executor import GROUNDED, PLAIN, Retriever, setup  # noqa: F401
from test_executor_run import (FAST_Q, GROUNDED_Q, go,  # noqa: F401
                               reliable)
from test_llm_client import (api_error, loopback, reply_of,  # noqa: F401
                             sdk)
from test_trace_persistence import check_sequence, stored

Transient = llm_client.TransientLLMError
FAKE_KEY = "AIza" + "x" * 35                       # not a real key


def calls(trace):
    saved = stored(trace.request_id)
    assert saved.diagnostics == trace.diagnostics
    return saved.diagnostics["model_calls"]


# ------------------------------------------------------------ retries
def test_a_retry_that_succeeds_is_recorded(setup, fake_clock):
    trace = go(setup(Transient("Gemini HTTP 429"), PLAIN), FAST_Q)
    (call,) = calls(trace)
    assert call["outcome"] == "succeeded" and call["attempts"] == 2
    assert (call["sent"], call["not_sent"]) == (1, 0)   # 1st: unknown
    assert call["failures"] == [{
        "attempt": 1, "category": "http_429", "reason": "Gemini HTTP 429",
        "retried": True}]
    assert trace.totals["retries"] == 1
    check_sequence(stored(trace.request_id).events)


def test_retries_that_run_out_keep_every_reason(setup, configure,
                                                fake_clock):
    configure(RETRY_DELAYS_S=(1, 1))
    trace = go(setup(Transient("Gemini HTTP 503"),
                     Transient("Gemini request exceeded its time limit"),
                     Transient("Gemini network error ConnectError")), FAST_Q)
    assert (trace.status, trace.totals["reason"]) == ("ERROR", "llm_error")
    (call,) = calls(trace)
    assert (call["outcome"], call["category"]) == ("failed", "network")
    assert call["reason"].startswith("API failed after 2 retries")
    assert [(f["attempt"], f["category"], f["retried"])
            for f in call["failures"]] == [
        (1, "http_503", True), (2, "timeout", True), (3, "network", False)]


def test_the_live_app_wrapper_passes_diagnostics_through(setup):
    components = setup(llm_client.LLMError("Gemini HTTP 404"))
    components.llm = executor.LiveLLM(components.llm)
    (call,) = calls(go(components, FAST_Q))
    assert call["category"] == "http_404"


def test_a_reply_that_arrives_too_late_is_a_limit(make_client, live,
                                                  configure, fake_backend,
                                                  fake_clock):
    live(APPROVED_LIVE_MODELS=frozenset({"fake-small"}), DAILY_CALL_CAP=10)
    configure(MODELS={"small": "fake-small"})
    client = make_client()

    def slow(**_):
        fake_clock.sleep(100)
        return llm_client.BackendResult("late")

    fake_backend.generate = slow
    with pytest.raises(llm_client.LLMBudgetError):
        client.call("small", "p", request_id="r", time_left_s=5)
    (call,) = client.take_diagnostics("r")
    assert (call["outcome"], call["reason"], call["attempts"],
            call["reply_received"]) == ("limit", "budget_time", 1, True)


def test_a_failure_that_is_not_retried_says_so(setup):
    trace = go(setup(llm_client.LLMError("Gemini HTTP 403")), FAST_Q)
    (call,) = calls(trace)
    assert (call["outcome"], call["category"]) == ("failed", "http_403")
    assert call["failures"][0]["retried"] is False and call["attempts"] == 1


def test_a_blocked_call_records_the_safeguard_and_sends_nothing(
        setup, configure, fake_backend):
    components = setup(PLAIN)
    configure(DAILY_CALL_CAP=0)
    trace = go(components, FAST_Q)
    (call,) = calls(trace)
    assert (call["outcome"], call["category"], call["reason"]) == (
        "blocked", "blocked", llm_client.CAP_REACHED)
    assert call["attempts"] == 0 and fake_backend.count == 0


def test_a_clean_call_and_a_cache_replay_list_nothing(setup):
    assert calls(go(setup(PLAIN), FAST_Q)) == []
    assert calls(go(setup(), FAST_Q)) == []             # from the cache


def test_diagnostics_stay_with_their_own_request(make_client, live,
                                                 configure, fake_backend):
    live(APPROVED_LIVE_MODELS=frozenset({"fake-small"}), DAILY_CALL_CAP=10)
    configure(MODELS={"small": "fake-small"})
    client = make_client()
    fake_backend.script[:] = [llm_client.LLMError("Gemini HTTP 401"),
                              llm_client.LLMError("Gemini HTTP 403")]
    for request_id, prompt in (("a", "one"), ("b", "two")):
        with pytest.raises(llm_client.LLMError):
            client.call("small", prompt, request_id=request_id)
    assert [c["category"] for c in client.take_diagnostics("a")] == [
        "http_401"]
    assert client.take_diagnostics("a") == []           # read once
    assert [c["category"] for c in client.take_diagnostics("b")] == [
        "http_403"]


def test_unread_diagnostics_cannot_grow_without_limit(make_client,
                                                      monkeypatch):
    monkeypatch.setattr(llm_client, "_MAX_NOTED_REQUESTS", 3)
    client = make_client()                       # live calls are off
    for n in range(10):
        with pytest.raises(llm_client.LLMBlockedError):
            client.call("small", f"p{n}", request_id=str(n))
    assert len(client._noted) == 3


# --------------------------------------------- failures after the reply
@pytest.fixture
def client(make_client, live, configure, fake_clock):
    live(APPROVED_LIVE_MODELS=frozenset({"fake-small", "fake-noprice"}),
         DAILY_CALL_CAP=50)
    configure(MODELS={"small": "fake-small", "noprice": "fake-noprice"},
              RETRY_DELAYS_S=(1,))
    return make_client()


def only(client, error, key="small", **kwargs):
    with pytest.raises(error):
        client.call(key, "p", request_id="r", **kwargs)
    (call,) = client.take_diagnostics("r")
    return call


@pytest.mark.parametrize("retried", [False, True])
def test_no_price_after_the_reply_is_not_a_success(client, fake_backend,
                                                   retried):
    fake_backend.script[:] = (
        [Transient("Gemini HTTP 503")] if retried else []) + [PLAIN]
    call = only(client, llm_client.LLMError, key="noprice")
    assert (call["outcome"], call["category"], call["reply_received"]) == (
        "failed", "no_price", True)
    assert call["attempts"] == (2 if retried else 1)
    assert len(call["failures"]) == (1 if retried else 0)


@pytest.mark.parametrize("step,error,category", [
    ("_cache_put", sqlite3.OperationalError, "local_database"),
    ("_log_success", sqlite3.DatabaseError, "local_database"),
    ("_make_step", RuntimeError, "local_error")])
def test_a_local_failure_after_the_reply_is_not_a_success(
        client, fake_backend, monkeypatch, step, error, category):
    def broken(*_args, **_kwargs):
        raise error("private detail")

    monkeypatch.setattr(client, step, broken)
    fake_backend.script[:] = [Transient("Gemini HTTP 429"), PLAIN]
    call = only(client, error)
    assert (call["outcome"], call["category"], call["reason"]) == (
        "failed", category, error.__name__)
    assert call["reply_received"] is True


# ------------------------------------------ a later error, its own category
@pytest.mark.parametrize("error,reason", [
    (sqlite3.DatabaseError("disk image is malformed"), "DatabaseError"),
    (llm_client.LLMError("Could not claim an API attempt slot (database "
                         "is locked); no call was made."),
     "Could not claim an API attempt slot; no call was made.")])
def test_429_then_a_database_error_is_not_called_a_429(
        client, fake_backend, monkeypatch, error, reason):
    real, seen = client._reserve_attempt, []

    def reserve(*args, **kwargs):
        seen.append(1)
        if len(seen) == 2:
            raise error
        return real(*args, **kwargs)

    monkeypatch.setattr(client, "_reserve_attempt", reserve)
    fake_backend.script[:] = [Transient("Gemini HTTP 429")]
    call = only(client, type(error))
    assert (call["category"], call["reason"]) == ("local_database", reason)
    assert [(f["category"], f["retried"]) for f in call["failures"]] == [
        ("http_429", False)]


def test_only_the_retries_message_carries_the_last_category(client,
                                                            fake_backend):
    fake_backend.script[:] = [Transient("Gemini HTTP 429"),
                              Transient("Gemini HTTP 429")]
    call = only(client, llm_client.LLMError)
    assert (call["category"], call["reason"]) == (
        "http_429", "API failed after 1 retries: Gemini HTTP 429")


# ------------------------------------------------------- stored reasons
@pytest.mark.parametrize("secret,message", [
    (FAKE_KEY, f"rejected {FAKE_KEY}"),
    ("abc123def456ghi", "Authorization: Bearer abc123def456ghi"),
    ("dXNlcjpwYXNz", "Authorization: Basic dXNlcjpwYXNzd29yZA=="),
    ("plainsecret", "{'key': 'plainsecret98765'}"),
    ("AbCdEf123456", "url?access_token=ya29.AbCdEf123456"),
    ("s3cr3tvalue", "client_secret=s3cr3tvalue99"),
    ("hunter2pass", "https://bob:hunter2pass@example.invalid/x"),
    ("abc999xyz", "Cookie: session=abc999xyz"),
    ("zzz111", "GET /v1?key=zzz111 failed"),
    ("diabetes", '400: {"error": "the patient has diabetes"}'),
    ("4821", "rejected text 'PIN is 4821?'"),
    ("90000", "bad request: Salary\nis 90000"),
    ("hunter2pass", "Gemini HTTP 400 hunter2pass"),
    ("hunter2pass", "Gemini network error hunter2pass"),
])
@pytest.mark.parametrize("kind", [llm_client.LLMError, Transient])
def test_unrecognised_text_is_withheld(client, fake_backend, configure,
                                       secret, message, kind):
    configure(RETRY_DELAYS_S=())
    fake_backend.script[:] = [kind(message)]
    call = only(client, llm_client.LLMError)
    assert secret not in json.dumps(call)
    assert llm_client.WITHHELD in call["reason"]
    assert call["failures"][0]["reason"] == llm_client.WITHHELD
    assert call["category"] == (
        "transient" if kind is Transient else "llm_error")


def test_a_safeguard_code_that_is_not_ours_is_withheld(client, fake_backend):
    fake_backend.script[:] = [llm_client.LLMBlockedError("hunter2pass", "x")]
    call = only(client, llm_client.LLMBlockedError)
    assert (call["category"], call["reason"]) == (
        "blocked", llm_client.WITHHELD)


@pytest.mark.parametrize("message,category", [
    ("Gemini HTTP 429", "http_429"),
    ("Gemini request exceeded its time limit", "timeout"),
    ("Gemini network error ConnectError", "network"),
    ("Gemini reply not complete: MAX_TOKENS", "incomplete_reply"),
    ("Gemini reply had no text.", "empty_reply"),
    ("Gemini request failed: ValueError", "backend_error"),
    ("The backend cannot run inside an event loop.", "client_error"),
    ("GEMINI_API_KEY is not set.", "missing_key"),
    ("Image input is not supported in this build.", "unsupported_input"),
    ("No price entry for model 'gemini-3.5-flash'.", "no_price"),
    ("Could not read the cache; no call was made.", "local_database")])
def test_every_message_of_our_own_is_kept(message, category):
    assert llm_client.describe_message(message) == (category, message)


def test_the_allowlist_covers_what_the_client_source_can_raise():
    """Every fixed message the client raises is recognised, so a new one
    cannot be silently withheld."""
    source = Path(llm_client.__file__).read_text(encoding="utf-8")
    fixed = re.findall(r'LLMError\(\s*"([^"{}]+)"\)', source)
    assert len(fixed) >= 4
    for message in fixed:
        assert llm_client.describe_message(message)[1] == message


def test_a_stored_trace_holds_no_arbitrary_error_text(setup):
    trace = go(setup(llm_client.LLMError("Cookie: session=abc999xyz")),
               FAST_Q)
    assert calls(trace)[0]["reason"] == llm_client.WITHHELD
    assert "abc999xyz" not in json.dumps(dataclasses.asdict(trace),
                                         default=str)


def test_an_unexpected_exception_is_stored_by_type_name_only(setup):
    trace = go(setup(ValueError("private response body")), FAST_Q)
    (call,) = calls(trace)
    assert (call["outcome"], call["category"], call["reason"]) == (
        "failed", "backend_error", "ValueError")
    assert call["failures"] == [{
        "attempt": 1, "category": "backend_error", "reason": "ValueError",
        "retried": False}]
    assert "private response body" not in json.dumps(trace.diagnostics)


# ------------------------------------------------------- code version
@pytest.fixture
def repo(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("Git is not installed")
    root = tmp_path / "repo"
    (root / "prompts").mkdir(parents=True)

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(root), "-c", "user.name=t",
             "-c", "user.email=t@example.invalid", *args],
            check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    (root / "a.py").write_text("a = 1\n", encoding="utf-8")
    (root / "prompts" / "answer.txt").write_text("one\n", encoding="utf-8")
    git("add", "a.py", "prompts/answer.txt")
    git("commit", "-qm", "one")
    return root, git


def version(root):
    found = executor.read_code_version(root)
    return found["commit"], found["modified"], found["unavailable"]


def write(root, name, text):
    (root / name).write_text(text, encoding="utf-8")


def test_a_clean_commit_and_a_changed_tree_are_told_apart(repo):
    root, git = repo
    head = git("rev-parse", "HEAD")
    assert version(root) == (head, False, None)
    write(root, "a.py", "a = 2\n")
    assert version(root) == (head, True, None)


@pytest.mark.parametrize("name", ["new_module.py", "prompts/new.txt"])
def test_an_untracked_module_or_prompt_is_a_modification(repo, name):
    root, _ = repo
    write(root, name, "x\n")
    assert version(root)[1] is True


def test_an_ignored_untracked_module_still_counts(repo):
    root, _ = repo
    write(root, ".git/info/exclude", "hidden.py\n")
    write(root, "hidden.py", "x\n")
    assert version(root)[1] is True


def test_an_untracked_file_that_is_not_code_does_not_count(repo):
    root, _ = repo
    write(root, "notes.txt", "x\n")
    assert version(root)[1] is False


@pytest.mark.parametrize("flag", ["--assume-unchanged", "--skip-worktree"])
def test_a_file_hidden_from_git_status_is_never_called_clean(repo, flag):
    root, git = repo
    git("update-index", flag, "a.py")
    write(root, "a.py", "a = 2\n")
    assert version(root)[1] is None


def test_a_failing_status_command_is_unknown_not_clean(repo, monkeypatch):
    root, git = repo
    head, real = git("rev-parse", "HEAD"), subprocess.run

    def run(command, **kwargs):
        if "status" in command:
            raise subprocess.TimeoutExpired(command, 5)
        return real(command, **kwargs)

    monkeypatch.setattr(executor.subprocess, "run", run)
    assert version(root) == (head, None, None)


def test_a_folder_without_its_own_repository_has_no_commit(repo, tmp_path):
    root, _ = repo
    for folder in (root / "prompts", tmp_path):
        assert version(folder) == (None, None, "not_a_repository")


def traced(setup):
    trace = go(setup(PLAIN), FAST_Q)
    return stored(trace.request_id).diagnostics["code"]


def test_every_trace_uses_the_startup_snapshot(repo, setup, monkeypatch):
    root, git = repo
    head = git("rev-parse", "HEAD")
    write(root, "a.py", "a = 2\n")                      # modified at start
    monkeypatch.setattr(executor, "_STARTUP_CODE",
                        executor.snapshot_code(root))
    git("commit", "-qam", "two")        # committed BEFORE the first request
    monkeypatch.setattr(executor.subprocess, "run",
                        lambda *a, **k: pytest.fail("Git was asked again"))
    first, second = traced(setup), traced(setup)
    assert first == second == {
        "commit": head, "modified": True, "unavailable": None,
        "changed_since_start": False}


def test_reverting_before_the_first_request_stays_modified(repo, setup,
                                                           monkeypatch):
    root, git = repo
    write(root, "a.py", "a = 2\n")
    monkeypatch.setattr(executor, "_STARTUP_CODE",
                        executor.snapshot_code(root))
    git("checkout", "--", "a.py")
    found = traced(setup)
    assert (found["modified"], found["changed_since_start"]) == (True, True)


@pytest.mark.parametrize("name", ["a.py", "prompts/answer.txt",
                                  "new_module.py"])
def test_an_edit_while_running_withdraws_clean(repo, setup, monkeypatch,
                                               name):
    root, _ = repo
    monkeypatch.setattr(executor, "_STARTUP_CODE",
                        executor.snapshot_code(root))
    assert traced(setup)["modified"] is False
    write(root, name, "edited after startup\n")
    found = traced(setup)
    assert (found["modified"], found["changed_since_start"]) == (None, True)


def test_no_git_at_startup_is_reported_and_requests_still_work(
        setup, tmp_path, monkeypatch):
    def missing(*_args, **_kwargs):
        raise FileNotFoundError("git")

    with monkeypatch.context() as at_startup:
        at_startup.setattr(executor.subprocess, "run", missing)
        monkeypatch.setattr(executor, "_STARTUP_CODE",
                            executor.snapshot_code(tmp_path))
    assert traced(setup) == {
        "commit": None, "modified": None, "unavailable": "git_not_found",
        "changed_since_start": False}


def test_the_snapshot_is_taken_when_the_application_loads_the_module():
    assert executor._STARTUP_CODE["root"] == str(
        Path(executor.__file__).parent)
    assert {"commit", "modified", "unavailable", "stamp"} <= set(
        executor._STARTUP_CODE)


# ------------------------------------------------------ knowledge base
def embed(texts):
    out = np.zeros((len(texts), config.KB_EMBED_DIM))
    for row, text in enumerate(texts):
        out[row, len(text) % config.KB_EMBED_DIM] = 1.0
    return out


def identity(tmp_path, name, body):
    pages = tmp_path / name / "pages"
    pages.mkdir(parents=True)
    (pages / "01.md").write_text(f"# Visitors\n\n{body}\n", encoding="utf-8")
    kb = tmp_path / name / "kb"
    data_prep.build_handbook_kb(embed=embed, kb_dir=kb, handbook_dir=pages)
    retriever = data_prep.HandbookRetriever(embed=embed, kb_dir=kb,
                                            handbook_dir=pages)
    try:
        trace = config.Trace("r", config.Query("q", "x"))
        return executor._kb_diagnostics(trace, app.Recording(retriever))
    finally:
        retriever.close()


def test_same_contents_same_identifier_changed_contents_another(tmp_path):
    one = identity(tmp_path, "one", "Visitors wear a badge.")
    two = identity(tmp_path, "two", "Visitors wear a badge.")
    other = identity(tmp_path, "three", "Visitors wear a red badge.")
    assert one["status"] == "identified" and len(one["content_sha256"]) == 64
    assert one["content_sha256"] == two["content_sha256"]
    assert one["content_sha256"] != other["content_sha256"]


class Versioned(Retriever):
    provenance = {"name": "fake-retriever", "content_sha256": "f" * 64,
                  "revision": "rev-1"}


def test_a_trace_says_which_knowledge_base_and_whether_it_searched(
        setup, reliable):
    searched = go(setup(GROUNDED, retriever=Versioned()), GROUNDED_Q)
    assert stored(searched.request_id).diagnostics["knowledge_base"] == {
        "status": "identified", "content_sha256": "f" * 64,
        "embedding_revision": "rev-1", "searched": True}
    idle = go(setup(PLAIN, retriever=Versioned(),
                    reliability_path=reliable(retriever=Versioned())), FAST_Q)
    assert idle.status == "ACCEPTED"           # answered without a search
    assert idle.diagnostics["knowledge_base"]["searched"] is False


@pytest.mark.parametrize("retriever,status", [
    (None, "unavailable"),
    (app.UnavailableRetriever("no index"), "unavailable"),
    (Retriever(), "unversioned")])
def test_a_missing_identifier_is_not_invented(setup, retriever, status):
    trace = go(setup(PLAIN, retriever=retriever), FAST_Q)
    found = stored(trace.request_id).diagnostics["knowledge_base"]
    assert (found["status"], found["content_sha256"]) == (status, None)


# ------------------------------------------------------- older traces
@pytest.mark.parametrize("version,drop", [
    (1, ("schema_version", "started_at", "events", "diagnostics")),
    (2, ("diagnostics",))])
def test_older_rows_load_with_diagnostics_unknown(setup, version, drop):
    trace = go(setup(GROUNDED), GROUNDED_Q)
    data = json.loads(json.dumps(dataclasses.asdict(trace), default=str))
    for key in drop:
        del data[key]
    if version == 2:
        data["schema_version"] = 2
    old = app.trace_from_dict(data)
    assert (old.schema_version, old.diagnostics) == (version, {})
    assert old.events == ([] if version == 1 else data["events"])


@pytest.mark.parametrize("junk", [None, [], "text", 3])
def test_a_damaged_diagnostics_value_does_not_break_loading(junk):
    loaded = app.trace_from_dict({"request_id": "r", "diagnostics": junk})
    assert loaded.diagnostics == {}


def test_a_client_without_diagnostics_leaves_the_key_absent():
    class Scripted:
        pass

    trace = config.Trace("r", config.Query("q", "x"))
    executor._add_diagnostics(trace, executor.Components(llm=Scripted()))
    assert "model_calls" not in trace.diagnostics
    assert trace.diagnostics["knowledge_base"]["status"] == "unavailable"


# ------------------------------------- sent / not sent / reply received
@pytest.fixture
def gemini(make_client, live, configure, sdk, fake_clock):
    """LLMClient with the REAL GeminiBackend; only the SDK is fake."""
    live(APPROVED_LIVE_MODELS=frozenset({"fake-small"}), DAILY_CALL_CAP=50)
    configure(MODELS={"small": "fake-small"}, RETRY_DELAYS_S=())
    client = make_client()
    client._backend = llm_client.GeminiBackend()
    return client


def counters(call):
    return (call["attempts"], call["sent"], call["not_sent"],
            call["reply_received"])


def test_no_api_key_means_nothing_was_sent(gemini, monkeypatch, sdk):
    monkeypatch.delenv("GEMINI_API_KEY")
    call = only(gemini, llm_client.LLMError)
    assert counters(call) == (1, 0, 1, False)
    assert call["category"] == "missing_key" and not sdk.requests


def test_a_refused_image_was_not_sent(gemini, tmp_path):
    image = tmp_path / "i.png"
    image.write_bytes(b"x")
    call = only(gemini, llm_client.LLMError, image_path=str(image))
    assert counters(call) == (1, 0, 1, False)
    assert call["category"] == "unsupported_input"


@pytest.mark.parametrize("reply,category", [
    (dict(text=None), "empty_reply"),
    (dict(text="   "), "empty_reply"),
    (dict(finish="MAX_TOKENS"), "incomplete_reply")])
def test_a_rejected_reply_still_arrived(gemini, sdk, reply, category):
    sdk.outcome = reply_of(**reply)
    call = only(gemini, llm_client.LLMError)
    assert counters(call) == (1, 1, 0, True)
    assert (call["outcome"], call["category"]) == ("failed", category)


def test_an_http_error_was_answered_but_is_not_a_reply(gemini, sdk):
    sdk.outcome = api_error(403)
    call = only(gemini, llm_client.LLMError)
    assert counters(call) == (1, 1, 0, False)
    assert call["category"] == "http_403"


class H2Error(Exception):
    pass


class _private_error2(Exception):
    pass


@pytest.mark.parametrize("error,name", [
    (H2Error("private text"), "H2Error"),
    (struct.error("private text"), "error"),
    (_private_error2("private text"), "_private_error2")])
def test_an_unusual_error_inside_the_real_backend(gemini, sdk, error, name):
    sdk.outcome = error
    call = only(gemini, llm_client.LLMError)
    assert (call["category"], call["reason"]) == (
        "backend_error", f"Gemini request failed: {name}")
    assert counters(call) == (1, 0, 0, False)          # cannot be known
    assert "private text" not in json.dumps(call)


def test_a_failure_while_setting_up_the_client_sent_nothing(gemini, sdk):
    sdk.create_error = H2Error("private text")
    call = only(gemini, llm_client.LLMError)
    assert counters(call) == (1, 0, 1, False)
    assert call["category"] == "backend_error"


@pytest.mark.parametrize("error,name", [
    (H2Error("private text"), "H2Error"),
    (struct.error("private text"), "error"),
    (_private_error2("private text"), "_private_error2"),
    (type("bad name; key=abc", (Exception,), {})("private text"),
     llm_client.WITHHELD),
    (sqlite3.OperationalError("private text"), "OperationalError")])
def test_any_unexpected_backend_exception_is_backend_error(
        client, fake_backend, error, name):
    fake_backend.script[:] = [error]
    call = only(client, llm_client.LLMError)
    assert (call["category"], call["reason"]) == ("backend_error", name)
    assert call["failures"][0]["category"] == "backend_error"
    assert "private text" not in json.dumps(call)


# --------------------------------------------- Git: environment and failures
@pytest.mark.parametrize("variable", [
    "GIT_LITERAL_PATHSPECS", "GIT_NOGLOB_PATHSPECS"])
def test_a_git_variable_cannot_hide_an_untracked_module(repo, monkeypatch,
                                                        variable):
    root, _ = repo
    write(root, "new_module.py", "x\n")
    monkeypatch.setenv(variable, "1")
    assert version(root)[1] is True
    assert os.environ[variable] == "1"          # the caller's is untouched


def timing_out(monkeypatch, *marks):
    real = subprocess.run

    def run(command, **kwargs):
        if any(mark in command for mark in marks):
            raise subprocess.TimeoutExpired(command, 5)
        return real(command, **kwargs)

    monkeypatch.setattr(executor.subprocess, "run", run)


@pytest.mark.parametrize("mark", ["--show-toplevel", "--verify"])
def test_a_timeout_finding_the_commit_gives_no_commit(repo, monkeypatch,
                                                      mark):
    timing_out(monkeypatch, mark)
    assert version(repo[0]) == (None, None, "git_failed")


@pytest.mark.parametrize("mark", ["status", "--others", "-v"])
def test_any_failed_check_on_a_clean_tree_is_unknown(repo, monkeypatch, mark):
    timing_out(monkeypatch, mark)
    assert version(repo[0])[1] is None


@pytest.mark.parametrize("change,mark", [
    ("a.py", "-v"), ("a.py", "--others"), ("new_module.py", "status"),
    ("new_module.py", "-v")])
def test_a_found_change_survives_another_check_failing(repo, monkeypatch,
                                                       change, mark):
    root, _ = repo
    write(root, change, "changed\n")
    timing_out(monkeypatch, mark)
    assert version(root)[1] is True


@pytest.mark.parametrize("name", ["a.py", "prompts/answer.txt"])
def test_edits_with_no_git_are_still_not_called_clean(setup, repo,
                                                      monkeypatch, name):
    root, _ = repo
    with monkeypatch.context() as at_startup:
        timing_out(at_startup, "--show-toplevel")
        monkeypatch.setattr(executor, "_STARTUP_CODE",
                            executor.snapshot_code(root))
    write(root, name, "edited after startup\n")
    assert traced(setup) == {
        "commit": None, "modified": None, "unavailable": "git_failed",
        "changed_since_start": True}


def test_a_seen_change_is_remembered_even_if_undone(repo, setup, monkeypatch):
    root, _ = repo
    monkeypatch.setattr(executor, "_STARTUP_CODE",
                        executor.snapshot_code(root))
    path = root / "a.py"
    before, stamp = path.read_bytes(), path.stat()
    write(root, "a.py", "something else\n")
    assert traced(setup)["modified"] is None
    path.write_bytes(before)
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    found = traced(setup)
    assert (found["modified"], found["changed_since_start"]) == (None, True)


# ------------------------------------- Streamlit reload, cached objects
RELOAD = """
import json, subprocess, sys, threading
from pathlib import Path
from streamlit.watcher.local_sources_watcher import LocalSourcesWatcher

root = Path.cwd()
sys.path.insert(0, str(root))
NAMES = {"config", "llm_client", "router", "executor"}

def git(*args):
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid",
         *args], check=True, capture_output=True, text=True).stdout.strip()

def streamlit_reload():
    # Streamlit's own eviction code, as run before the next script run.
    watcher = LocalSourcesWatcher.__new__(LocalSourcesWatcher)
    watcher._pending_evictions = set(NAMES)
    watcher._pending_evictions_lock = threading.Lock()
    watcher.flush_pending_evictions()
    assert not NAMES & set(sys.modules)
    import executor
    return executor

def edit(text):
    (root / "router.py").write_text(
        (root / "router.py").read_text(encoding="utf-8") + text,
        encoding="utf-8")

if sys.argv[1] == "modified_at_start":
    edit("\\n# uncommitted at start\\n")
import executor
cached = executor                      # what a cached object still runs
seen = {"first": executor._code_diagnostics(),
        "head_at_start": git("rev-parse", "HEAD")}
if sys.argv[1] == "clean_at_start":
    edit("\\n# edited while running\\n")
git("commit", "-qam", "later")
new = streamlit_reload()
seen["old_code_still_alive"] = (
    new is not cached and new.Passage is not cached.Passage)
seen["after_reload"] = new._code_diagnostics()
git("revert", "--no-edit", "-n", "HEAD")
git("commit", "-qm", "back")
seen["after_second_reload"] = streamlit_reload()._code_diagnostics()
print(json.dumps(seen))
"""


@pytest.mark.parametrize("start,expected", [
    ("clean_at_start", False), ("modified_at_start", True)])
def test_a_module_reload_keeps_the_first_snapshot(tmp_path, start, expected):
    if shutil.which("git") is None:
        pytest.skip("Git is not installed")
    source = Path(executor.__file__).parent
    root = tmp_path / "app"
    root.mkdir()
    for name in ("config.py", "llm_client.py", "router.py", "executor.py"):
        shutil.copyfile(source / name, root / name)
    for command in (["init", "-q"], ["add", "."], ["commit", "-qm", "one"]):
        subprocess.run(["git", "-c", "user.name=t",
                        "-c", "user.email=t@example.invalid", *command],
                       cwd=root, check=True, capture_output=True)
    script = tmp_path / "reload.py"
    script.write_text(RELOAD, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(script), start], cwd=root,
        capture_output=True, text=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    seen = json.loads(done.stdout.strip().splitlines()[-1])
    assert seen["old_code_still_alive"] is True
    assert seen["first"] == {
        "commit": seen["head_at_start"], "modified": expected,
        "unavailable": None, "changed_since_start": False}
    for label in ("after_reload", "after_second_reload"):
        assert seen[label]["commit"] == seen["head_at_start"], label
        assert seen[label]["modified"] is not False, label
    if start == "clean_at_start":
        assert seen["after_reload"]["changed_since_start"] is True
