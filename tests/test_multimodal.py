"""Uploads, images in the fixed pipelines and image test questions. The
picture reader is a stand-in; no model is called and data/test/ is never
opened."""
from __future__ import annotations

import io

import pytest
from PIL import Image

import app
import config
import data_prep
import evaluate
import executor
from test_executor import GROUNDED, setup, verdict  # noqa: F401


def png() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (40, 20), "white").save(out, "PNG")
    return out.getvalue()


class Reader:
    kind = "stand_in"
    label = "[Image content, machine-read, unverified]: "

    def __init__(self, content="Visitors wear badges."):
        self.content, self.paths = content, []

    def read(self, path, llm, request_id):
        self.paths.append(path)
        return executor.ImageRead(self.content)


class NoSearch:
    def __call__(self, query, k):
        return []


def upload(name, data, reader):
    return app.run_upload("What does this say?", name, data, live=False,
                          retriever=NoSearch(), reader=reader)


def test_an_uploaded_picture_goes_through_the_pipeline():
    from pathlib import Path
    reader = Reader()
    trace, passages, problem, read = upload("photo.PNG", png(), reader)
    assert read == "Visitors wear badges." and problem is None
    assert trace.decision.modality == "image"
    assert trace.status != "ACCEPTED"
    assert not Path(reader.paths[0]).exists()          # removed afterwards
    assert Path(reader.paths[0]).name == "upload.png"  # not the user's name


@pytest.mark.parametrize("name, data, why", [
    ("talk.mp3", b"abc", "audio"),
    ("broken.png", b"not a picture", "image"),
    ("page.pdf", b"%PDF", "")])
def test_audio_and_bad_files_are_refused_without_reading(name, data, why):
    reader = Reader()
    trace, _, _, read = upload(name, data, reader)
    assert trace.status == "UNSUPPORTED_INPUT" and reader.paths == []
    assert why in str(trace.totals.get("reason")).lower() and read is None


def test_a_fixed_pipeline_reads_the_picture_too(setup, tmp_path):
    path = tmp_path / "sign.png"
    path.write_bytes(png())
    components = setup(GROUNDED, verifier=executor.FakeVerifier(verdict()))
    components.image_reader = reader = Reader()
    query = config.Query("q", "What colour is it?", image_path=str(path))
    with evaluate.baseline_mode():
        trace = executor.run_baseline(query, components, "fast")
    assert reader.paths == [str(path)]
    assert trace.decision.modality == "image" and trace.totals["image"]
    assert trace.status != "ACCEPTED" and trace.answer


def test_an_unreadable_picture_stops_a_fixed_pipeline(setup, tmp_path):
    path = tmp_path / "blank.png"
    path.write_bytes(png())
    components = setup(GROUNDED)
    components.image_reader = Reader(content=None)
    with evaluate.baseline_mode():
        trace = executor.run_baseline(
            config.Query("q", "What is it?", image_path=str(path)),
            components, "fast")
    assert trace.status == "UNREADABLE_IMAGE" and trace.answer is None


def test_a_test_item_can_name_a_picture_and_only_a_file_name():
    item = data_prep.Item(id="c-1", source="challenge", split="test",
                          text="What is shown?", image="chart.png")
    query, _ = evaluate._question(item)
    assert query.image_path.replace("\\", "/").endswith("images/chart.png")
    item.image = "../elsewhere.png"
    with pytest.raises(evaluate.EvaluationError, match="file name"):
        evaluate._question(item)


def test_existing_split_records_gain_no_new_field():
    item = data_prep.Item(id="a", source="squad", split="train", text="q")
    assert "image" not in item.to_dict()
    assert data_prep.item_from_dict(item.to_dict()) == item
