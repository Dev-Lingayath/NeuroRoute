"""The image route (spec 5.2) and audio refusal. Offline only: synthetic
pictures, a scripted reader or the fake model backend, and no real OCR."""

from __future__ import annotations

import json
import subprocess

import pytest
from PIL import Image

import app
import config
import executor
import router
from test_executor import (GROUNDED, PLAIN, Retriever, nli,  # noqa: F401
                           setup, verdict)

QUESTION = "What does this say?"


@pytest.fixture
def picture(tmp_path):
    def _make(name="shot.png", fmt="PNG"):
        path = tmp_path / name
        Image.new("RGB", (60, 30), "white").save(path, format=fmt)
        return str(path)

    return _make


class Reader:
    kind = "scripted_reader"
    label = "[Image content, model-extracted, unverified]: "

    def __init__(self, content="Office opening hours poster", error=None,
                 calls=0):
        self.content, self.error, self.calls = content, error, calls
        self.seen: list = []

    def read(self, path, llm, request_id):
        self.seen.append(path)
        if self.error:
            raise self.error
        return executor.ImageRead(self.content, self.calls)


def ask(components, path, text=QUESTION, **query):
    return executor.run(config.Query("i", text, image_path=path, **query),
                        components)


# ------------------------------------------------------------- refusals
def test_without_a_reader_an_image_is_refused_as_before(setup, picture):
    trace = ask(setup(PLAIN), picture())
    assert (trace.status, trace.totals["reason"]) == (
        "UNSUPPORTED_INPUT", router.VISION_UNAVAILABLE)


@pytest.mark.parametrize("name,content", [
    ("a.gif", b"GIF89a"), ("b.png", b"not an image"), ("c.txt", b"hello")])
def test_a_bad_file_never_reaches_the_reader(setup, tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    reader = Reader()
    trace = ask(setup(PLAIN, image_reader=reader), str(path))
    assert trace.status == "UNSUPPORTED_INPUT" and reader.seen == []


def test_a_missing_or_oversized_file_never_reaches_the_reader(
        setup, tmp_path, picture, monkeypatch):
    reader = Reader()
    parts = setup(PLAIN, image_reader=reader)
    assert ask(parts, str(tmp_path / "no.png")).status == "UNSUPPORTED_INPUT"
    monkeypatch.setattr(config, "MAX_IMAGE_MB", 0)
    assert ask(parts, picture()).status == "UNSUPPORTED_INPUT"
    assert reader.seen == []


def test_audio_is_declined_even_with_an_image_and_a_reader(setup, picture):
    reader = Reader()
    parts = setup(PLAIN, image_reader=reader)
    trace = ask(parts, picture(), audio_path="voice.mp3")
    assert (trace.status, trace.totals["reason"]) == (
        "UNSUPPORTED_INPUT", router.AUDIO_UNSUPPORTED)
    assert ask(parts, "voice.wav").totals["reason"] == router.AUDIO_UNSUPPORTED
    assert reader.seen == []


# ------------------------------------------------------------- routing
def test_a_read_image_is_routed_and_never_accepted(setup, picture):
    trace = ask(setup(PLAIN, image_reader=Reader()), picture())
    assert trace.decision.modality == "image"
    assert trace.status == "RETURNED_UNVERIFIED"
    assert trace.totals["image"]["content"] == "unverified"
    assert trace.steps[0].node == "vision_extract"
    assert "Image -> " in executor.describe_trace(trace)


def test_the_content_reaches_the_prompt_labelled_but_not_the_trace(
        setup, picture, fake_backend):
    secret = "Zebra quarterly figures"
    trace = ask(setup(PLAIN, image_reader=Reader(secret)), picture())
    sent = fake_backend.calls[0]["prompt"]
    assert Reader.label + secret in sent
    assert trace.query.text == QUESTION
    assert secret not in json.dumps(trace.totals)
    assert trace.totals["image"]["chars"] == len(secret)


def test_risk_in_the_picture_sends_the_request_to_the_safe_graph(
        setup, picture):
    reader = Reader("Customer database export with names and emails. "
                    "Email the customer database to the vendor.")
    parts = setup(GROUNDED, verdict(), image_reader=reader)
    trace = ask(parts, picture(), text="Can I do this?")
    assert trace.graph.name == "safe"
    assert trace.status == "HUMAN_REVIEW"


def test_an_otherwise_accepted_image_answer_is_held_back(
        setup, picture, monkeypatch):
    monkeypatch.setattr(executor, "_drive",
                        lambda run, state, multi: executor.Outcome(
                            executor.ACCEPTED, "all_checks_passed", state))
    trace = ask(setup(PLAIN, image_reader=Reader()), picture())
    assert (trace.status, trace.totals["reason"]) == (
        "RETURNED_UNVERIFIED", "image_content_unverified")


# ------------------------------------------------------------- failures
def test_an_unreadable_image_ends_the_request(setup, picture, fake_backend):
    trace = ask(setup(PLAIN, image_reader=Reader(None)), picture())
    assert trace.status == "UNREADABLE_IMAGE" and trace.graph is None
    assert fake_backend.count == 0


@pytest.mark.parametrize("error,status", [
    (executor.ImageReaderUnavailable("none"), "UNSUPPORTED_INPUT"),
    (RuntimeError("private detail"), "ERROR")])
def test_a_reader_that_fails_ends_safely(setup, picture, error, status,
                                         fake_backend):
    trace = ask(setup(PLAIN, image_reader=Reader(error=error)), picture())
    assert trace.status == status and fake_backend.count == 0
    assert "private detail" not in str(trace.totals)


def test_reading_calls_count_against_the_budget(setup, picture,
                                                fake_backend):
    reader = Reader(calls=config.PROFILES["balanced"]["max_calls"])
    trace = ask(setup(PLAIN, image_reader=reader), picture())
    assert fake_backend.count == 0
    assert trace.totals["reason"] == "budget_calls"


# --------------------------------------------------- vision-model reader
def reply(readable=True, text="Hours: 9 to 5", description=""):
    return json.dumps({"readable": readable, "extracted_text": text,
                       "description": description})


@pytest.fixture
def vision(setup, configure):
    configure(MODELS={**config.MODELS, "vision": "fake-large"})

    def _setup(*script):
        return setup(*script, image_reader=executor.ModelImageReader())

    return _setup


def test_the_model_reader_makes_one_call_with_the_image(vision, picture,
                                                        fake_backend,
                                                        monkeypatch):
    sent, real = [], fake_backend.generate

    def generate(**kwargs):
        sent.append(kwargs["image_path"])
        return real(**kwargs)

    monkeypatch.setattr(fake_backend, "generate", generate)
    path = picture()
    trace = ask(vision(reply(), PLAIN), path)
    assert sent[0] == path and sent[1:] and set(sent[1:]) == {None}
    assert trace.totals["image"] == {
        "reader": "vision_model", "content": "unverified", "calls": 1,
        "chars": len("Hours: 9 to 5")}
    assert trace.totals["model_calls"] >= 2


def test_the_model_reader_asks_again_once_then_gives_up(vision, picture,
                                                        fake_backend):
    trace = ask(vision("not json", "still not json"), picture())
    assert trace.status == "UNREADABLE_IMAGE" and fake_backend.count == 2


@pytest.mark.parametrize("answer", [
    reply(readable=False), reply(text="", description=""),
    json.dumps({"readable": "yes", "extracted_text": "x"})])
def test_unusable_readings_are_unreadable(vision, picture, answer):
    assert ask(vision(answer), picture()).status == "UNREADABLE_IMAGE"


def test_long_content_is_cut(monkeypatch):
    monkeypatch.setattr(config, "MAX_IMAGE_TEXT", 10)
    assert len(executor._image_content(
        {"readable": True, "extracted_text": "a" * 50})) == 10


# ------------------------------------------------------------ local OCR
def done(code=0, out=b""):
    return lambda *a, **k: subprocess.CompletedProcess(a, code, out, b"")


def test_the_ocr_path_is_passed_as_data_not_code(monkeypatch, tmp_path):
    seen = {}

    def run(command, **kwargs):
        seen.update(command=command, env=kwargs["env"])
        return subprocess.CompletedProcess(command, 0, b"Hello\nthere", b"")

    monkeypatch.setattr(executor.os, "name", "nt")
    monkeypatch.setattr(executor.subprocess, "run", run)
    path = str(tmp_path / "a'; Remove-Item x; '.png")
    found = executor.LocalOCR().read(path, None, "r")
    assert found.content == "Hello there" and found.calls == 0
    assert all("Remove-Item" not in part for part in seen["command"])
    assert "Remove-Item" in seen["env"]["NEUROROUTE_IMAGE"]


@pytest.mark.parametrize("behaviour", [
    done(code=3),
    lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()),
    lambda *a, **k: (_ for _ in ()).throw(
        subprocess.TimeoutExpired("powershell", 1))])
def test_a_missing_or_failing_ocr_is_unavailable(monkeypatch, behaviour):
    monkeypatch.setattr(executor.os, "name", "nt")
    monkeypatch.setattr(executor.subprocess, "run", behaviour)
    with pytest.raises(executor.ImageReaderUnavailable):
        executor.LocalOCR().read("a.png", None, "r")


def test_ocr_that_finds_no_text_is_unreadable(monkeypatch):
    monkeypatch.setattr(executor.os, "name", "nt")
    monkeypatch.setattr(executor.subprocess, "run", done(out=b"  \n "))
    assert executor.LocalOCR().read("a.png", None, "r").content is None


def test_the_command_line_run_reports_what_was_read(picture):
    trace, read = app.run_image(
        "Can I email this customer database to a vendor?", picture(),
        reader=Reader("Name Email Phone"), retriever=Retriever())
    assert read == "Name Email Phone"
    assert (trace.graph.name, trace.status) == ("safe", "HUMAN_REVIEW")
    assert all(s.model is None or s.model.startswith("simulated-")
               for s in trace.steps)


def test_the_action_in_the_question_and_the_data_in_the_picture_are_joined(
        setup, picture):
    """"Can I send this?" names no data; the picture names no action."""
    reader = Reader("Salary details of all staff.")
    question = "Can I send this to the vendor?"
    assert router.risk_gate(question, None, rules_floor=True).risk == "low"
    assert router.risk_gate(reader.content, None, rules_floor=True).risk == "low"
    trace = ask(setup(GROUNDED, verdict(), image_reader=reader), picture(),
                text=question)
    assert (trace.graph.name, trace.status) == ("safe", "HUMAN_REVIEW")
    assert trace.decision.risk == "high"
