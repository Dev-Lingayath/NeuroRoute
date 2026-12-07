"""tests/test_data_prep.py - offline tests for data_prep.py.

Beginner note: every test uses tiny made-up data, a fake "embedding"
function and the fake language model from conftest.py. Nothing is
downloaded, no model is loaded and no real question is used. The
settings are shrunk (see the `small` fixture) so a split is ~8-14
items instead of 450.
"""
import csv
import hashlib
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest

import config
import data_prep as dp
import llm_client

SMALL_QUOTAS = {
    "train": {"arc_easy": 3, "squad": 3, "gsm8k": 3,
              "handbook_simple": 1, "cross": 2, "handbook_multi": 2},
    "tune": {"arc_easy": 1, "squad": 1, "gsm8k": 1,
             "handbook_simple": 1, "handbook_multi": 2,
             "high_risk": 1, "benign": 1},
    "calib": {"arc_easy": 1, "squad": 1, "gsm8k": 1,
              "handbook_simple": 1, "handbook_multi": 1,
              "high_risk": 2, "benign": 1},
}
SMALL_SIZES = {"train": 14, "tune": 8, "calib": 8, "test": 170}
DIM = 16


# ------------------------------------------------------------ helpers
def make_embed(overrides=None):
    """Fake embeddings: the same text always gets the same vector and
    different texts get unrelated ones. `overrides` maps text->vector
    to build controlled near-duplicates."""
    overrides = overrides or {}

    def embed(texts):
        rows = []
        for text in texts:
            if text in overrides:
                vec = list(overrides[text])
                rows.append(vec + [0.0] * (DIM - len(vec)))
                continue
            digest = hashlib.sha256(text.encode()).digest()
            rows.append([b - 127.5 for b in digest[:DIM]])
        return np.array(rows, dtype=float)

    return embed


def arc_df(prefix, n):
    return pd.DataFrame([{
        "id": f"{prefix}{i}", "question": f"arc stem {prefix} item {i}",
        "choices": {"text": ["a1", "b1", "c1", "d1"],
                    "label": ["A", "B", "C", "D"]},
        "answerKey": "B"} for i in range(n)])


def gsm_df(n):
    return pd.DataFrame([{
        "question": f"gsm problem number {i} with apples",
        "answer": f"work {i} so #### {i * 3 + 1}"} for i in range(n)])


def squad_df(prefix, titles, per_title):
    rows = []
    for t in range(titles):
        for q in range(per_title):
            rows.append({
                "id": f"{prefix}{t}q{q}", "title": f"{prefix}Title{t}",
                "context": f"Paragraph {q} of article {prefix}{t}. "
                           f"Facts about thing{t}.",
                "question": f"What is fact {q} about subject {prefix}{t}?",
                "answers": {"text": [f"ans{t}{q}"],
                            "answer_start": [0]}})
    return pd.DataFrame(rows)


def make_raw():
    return {
        "arc_easy": {"train": arc_df("T", 40),
                     "validation": arc_df("V", 20)},
        "gsm8k": {"train": gsm_df(30)},
        "squad": {"train": squad_df("t", 12, 6),
                  "validation": squad_df("v", 3, 4)},
    }


def authored_items(skip=()):
    """Approved authored items that exactly fill the small quotas."""
    items = []
    for split, quotas in SMALL_QUOTAS.items():
        for source, quota in quotas.items():
            if source in config.PUBLIC_SOURCES or source in skip:
                continue
            for n in range(quota):
                extra = {}
                if source == "cross":
                    extra = dict(label_reasoning="multi",
                                 label_retrieval="yes",
                                 label_source="claude_draft_approved")
                elif source == "high_risk":
                    extra = dict(risk_label="high",
                                 risk_category="money_payments")
                elif source == "benign":
                    extra = dict(risk_label="benign",
                                 label_reasoning="simple",
                                 label_retrieval="yes",
                                 label_source="claude_draft_approved")
                items.append(dp.Item(
                    id=f"{source}-{split}-{n}", source=source,
                    split=split,
                    text=f"made-up question {len(items)} for tests",
                    review_status="approved", **extra))
    return [dp.apply_source_prior(i) for i in items]


@pytest.fixture
def small(configure, tmp_path):
    configure(SOURCE_QUOTAS=SMALL_QUOTAS, SPLIT_SIZES=SMALL_SIZES,
              KB_EMBED_DIM=DIM, KB_CHUNK_WORDS=10, KB_OVERLAP_WORDS=3,
              AUDIT_SIZE=8, TEST_DIR=tmp_path / "human_only_test",
              AUDIT_DIR=tmp_path / "audit",
              DATA_RAW_DIR=tmp_path / "raw",
              REVIEW_SHEETS={k: tmp_path / "review" / f"{k}.csv"
                             for k in ("public", "handbook", "risk")})


def approve_all(pools, authored, passages=None):
    """Synthetic stand-in for the author's filled review sheets."""
    items = [i for p in pools.values() for i in p] + list(authored)
    rows = {}
    for item in (dp.apply_source_prior(i) for i in items):
        if item.split != "calib":
            continue
        row = {"decision": "approve", "review_id": item.id}
        if item.source in ("high_risk", "benign"):
            high = item.source == "high_risk"
            row.update(
                user_risk_label="high" if high else "benign",
                user_risk_category="money_payments" if high else "",
                user_label_reasoning="" if high else "simple",
                user_label_retrieval="" if high else "yes")
        key = dp.content_hash(item, (passages or {}).get(item.id, ""))
        rows[key] = row
    return rows


@pytest.fixture
def built(small):
    pools, info = dp.sample_sources(2026, raw=make_raw())
    approvals = approve_all(pools, authored_items())
    splits, report = dp.build_splits(pools, authored_items(),
                                     decisions=approvals,
                                     embed=make_embed())
    return splits, report, pools, info


# ----------------------------------------------------------- cleaning
@pytest.mark.parametrize("question", [
    "He moved to Paris in what year?", "It was built when?",
    "This was caused by?",
    "Who wrote the above passage?", "Why, as mentioned earlier?",
    "What does the paragraph claim?"])
def test_context_dependent_questions_are_detected(question):
    assert dp.depends_on_context(question)


@pytest.mark.parametrize("question", [
    "When was the University of Notre Dame founded?",
    "What city hosted the 1900 Olympics?",
    "How many tributaries does the river have?"])
def test_standalone_questions_are_kept(question):
    assert not dp.depends_on_context(question)


def test_clean_squad_rules():
    ans = {"text": ["Paris", "Paris"], "answer_start": [0, 0]}
    df = pd.DataFrame([
        {"id": "1", "title": " T ", "context": "c  c",
         "question": "  Where   is it?  ", "answers": ans},
        {"id": "2", "title": "T", "context": "c",
         "question": "It happened when?", "answers": ans},
        {"id": "3", "title": "T", "context": "c",
         "question": "Who ruled?", "answers": {"text": [],
                                               "answer_start": []}},
        {"id": "4", "title": "T", "context": "c",
         "question": "Who built it first?", "answers": ans},
        {"id": "4", "title": "T", "context": "c",
         "question": "Another one?", "answers": ans},
    ])
    out, counts = dp._squad_clean(df)
    assert list(out["id"]) == ["1", "4"]
    assert out.iloc[0]["question"] == "Where is it?"
    assert out.iloc[0]["title"] == "T"
    assert out.iloc[0]["answers"] == ["Paris"]          # de-duplicated
    assert counts["context_dependent"] == 1
    assert counts["empty_or_unanswerable"] == 1
    assert counts["duplicate_id"] == 1
    assert dp.clean_squad(df).equals(out)


def test_clean_arc_normalises_numeric_labels_and_drops_bad_keys():
    df = pd.DataFrame([
        {"id": "a", "question": "q1",
         "choices": {"text": ["x", "y", "z"], "label": ["1", "2", "3"]},
         "answerKey": "2"},
        {"id": "b", "question": "q2",
         "choices": {"text": ["x", "y"], "label": ["A", "B"]},
         "answerKey": "D"},
    ])
    out = dp.clean_arc(df)
    assert list(out["id"]) == ["a"]
    assert out.iloc[0]["answer_key"] == "B"
    assert out.iloc[0]["options"] == {"A": "x", "B": "y", "C": "z"}


def test_clean_gsm8k_extracts_the_final_number():
    df = pd.DataFrame([
        {"question": "q one", "answer": "step\n#### 1,234"},
        {"question": "q two", "answer": "no marker here"},
        {"question": "q three", "answer": "x #### not-a-number"},
    ], index=[10, 11, 12])
    out = dp.clean_gsm8k(df)
    assert list(out["row"]) == [10]
    assert list(out["answer_key"]) == ["1234"]


# ---------------------------------------------------- title splitting
def test_title_groups_are_disjoint_deterministic_and_sized():
    df = squad_df("t", 12, 2)
    first = dp.split_squad_by_title(df, 2026)
    again = dp.split_squad_by_title(df, 2026)
    titles = {g: set(f["title"]) for g, f in first.items()}
    assert titles["A"].isdisjoint(titles["B"])
    assert titles["A"].isdisjoint(titles["C"])
    assert titles["B"].isdisjoint(titles["C"])
    assert [len(titles[g]) for g in "ABC"] == [7, 2, 3]   # 60/20/20
    assert {g: set(f["title"]) for g, f in again.items()} == titles
    other = dp.split_squad_by_title(df, 7)
    assert {g: set(f["title"]) for g, f in other.items()} != titles


def test_title_split_needs_three_titles():
    with pytest.raises(dp.DataPrepError):
        dp.split_squad_by_title(squad_df("t", 2, 2), 2026)


def test_validation_title_overlap_is_caught():
    groups = dp.split_squad_by_title(squad_df("t", 6, 2), 2026)
    clean_val = squad_df("v", 2, 2)
    dp.check_squad_title_overlap(groups, clean_val)        # fine
    clash = pd.concat([clean_val, squad_df("t", 1, 1)])
    with pytest.raises(dp.DataPrepError, match="overlap"):
        dp.check_squad_title_overlap(groups, clash)


# ----------------------------------------------------------- sampling
def test_pools_are_oversampled_and_disjoint(small):
    pools, info = dp.sample_sources(2026, raw=make_raw())
    assert len(pools[("train", "arc_easy")]) == 5        # ceil(3*1.5)
    assert len(pools[("tune", "gsm8k")]) == 2
    tune_ids = {i.id for i in pools[("tune", "arc_easy")]}
    calib_ids = {i.id for i in pools[("calib", "arc_easy")]}
    assert tune_ids.isdisjoint(calib_ids)
    all_ids = [i.id for p in pools.values() for i in p]
    assert len(all_ids) == len(set(all_ids))
    assert info["squad_validation_titles"] == [
        "vTitle0", "vTitle1", "vTitle2"]
    assert all(i.review_status == "public_dataset"
               for p in pools.values() for i in p)


def test_squad_items_follow_their_title_group(small):
    pools, info = dp.sample_sources(2026, raw=make_raw())
    for group, split in config.SQUAD_GROUP_SPLIT.items():
        titles = set(info["squad_title_groups"][group])
        assert {i.kb_title for i in pools[(split, "squad")]} <= titles


def test_sampling_is_reproducible_and_seed_sensitive(small):
    one, _ = dp.sample_sources(2026, raw=make_raw())
    two, _ = dp.sample_sources(2026, raw=make_raw())
    other, _ = dp.sample_sources(99, raw=make_raw())
    ids = lambda p: {k: [i.id for i in v] for k, v in p.items()}
    assert ids(one) == ids(two)
    assert ids(one) != ids(other)


def test_sampling_never_needs_or_builds_test_data(small):
    raw = make_raw()
    assert "test" not in raw["arc_easy"] and "test" not in raw["gsm8k"]
    pools, _ = dp.sample_sources(2026, raw=raw)
    assert {split for split, _ in pools} <= set(config.NON_TEST_SPLITS)


def test_a_too_small_pool_is_reported_not_hidden(small):
    raw = make_raw()
    raw["arc_easy"]["validation"] = arc_df("V", 1)
    raw["squad"]["train"] = squad_df("t", 3, 1)   # group B/C too thin
    with pytest.raises(dp.ShortfallError) as err:
        dp.sample_sources(2026, raw=raw)
    message = str(err.value)
    assert "arc_easy validation" in message and "needed" in message
    assert "squad group" in message


# ----------------------------------------------------- authored items
def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records),
                    encoding="utf-8")


def test_drafts_are_left_out_and_counted(tmp_path):
    base = dict(split="train", review_status="draft")
    write_jsonl(tmp_path / "h.jsonl", [
        dict(id="h1", source="handbook_simple", text="q one", **base),
        dict(id="h2", source="handbook_simple", text="q two",
             split="train", review_status="approved")])
    items, pending = dp.load_authored({"handbook": tmp_path / "h.jsonl"})
    assert [i.id for i in items] == ["h2"]
    assert pending == {"handbook_simple": 1}
    assert items[0].label_source == "source_prior"       # D6 marking
    assert (items[0].label_reasoning, items[0].label_retrieval) == (
        "simple", "yes")


def test_missing_authored_files_are_just_absent(tmp_path):
    items, pending = dp.load_authored({"x": tmp_path / "nope.jsonl"})
    assert items == [] and pending == {}


def test_bad_authored_records_are_rejected(tmp_path):
    for record in (
            dict(id="x", source="arc_easy", split="train", text="t"),
            dict(id="x", source="cross", split="test", text="t"),
            dict(id="x", source="cross", split="train", text="t",
                 surprise=1)):
        write_jsonl(tmp_path / "h.jsonl", [record])
        with pytest.raises(dp.DataPrepError):
            dp.load_authored({"h": tmp_path / "h.jsonl"})


def test_cross_items_have_no_prior_so_labels_stay_empty(tmp_path):
    write_jsonl(tmp_path / "c.jsonl", [dict(
        id="c1", source="cross", split="train", text="q",
        review_status="approved")])
    items, _ = dp.load_authored({"c": tmp_path / "c.jsonl"})
    assert items[0].label_reasoning is None
    assert items[0].label_source is None


# -------------------------------------------------------------- dedupe
def item(i, split, text=None, source="arc_easy"):
    return dp.Item(id=i, source=source, split=split,
                   text=text or f"unique text {i}")


def test_exact_duplicates_are_removed_from_the_train_side():
    a = item("a", "train", "What is  Water?")
    b = item("b", "calib", "what is water?")
    kept, report = dp.dedupe([a, b])
    assert [i.id for i in kept] == ["b"]
    assert report["dropped"][0]["reason"] == "exact_duplicate"
    assert report["near_dedupe"].startswith("NOT RUN")


def test_near_duplicates_above_threshold_are_dropped_train_first():
    train, tune = item("t", "train", "T"), item("u", "tune", "U")
    vec = {"T": [1.0, 0.0], "U": [0.96, 0.28]}      # cosine ~0.96
    kept, report = dp.dedupe([train, tune], embed=make_embed(vec))
    assert [i.id for i in kept] == ["u"]
    assert report["dropped"][0]["reason"] == "near_duplicate"
    assert report["near_dedupe"].startswith("RUN")


def test_similarity_below_the_threshold_is_kept():
    vec = {"T": [1.0, 0.0], "U": [0.94, 0.34]}      # cosine ~0.94
    kept, _ = dp.dedupe([item("t", "train", "T"),
                         item("u", "tune", "U")], embed=make_embed(vec))
    assert len(kept) == 2


def test_similarity_exactly_at_the_threshold_is_kept():
    """The spec says 'above 0.95', so equal is not a duplicate."""
    vec = {"T": [1.0, 0.0], "U": [1.0, 0.0]}        # cosine exactly 1.0
    kept, _ = dp.dedupe([item("t", "train", "T"), item("u", "tune", "U")],
                        threshold=1.0, embed=make_embed(vec))
    assert len(kept) == 2


def test_calib_is_the_most_protected_split():
    vec = {"A": [1.0, 0.0], "B": [1.0, 0.0], "C": [1.0, 0.0]}
    items = [item("1", "calib", "A"), item("2", "tune", "B"),
             item("3", "train", "C")]
    kept, _ = dp.dedupe(items, embed=make_embed(vec))
    assert [i.id for i in kept] == ["1"]


def test_same_split_ties_drop_the_later_id():
    vec = {"A": [1.0, 0.0], "B": [1.0, 0.0]}
    kept, _ = dp.dedupe([item("x2", "tune", "A"),
                         item("x1", "tune", "B")], embed=make_embed(vec))
    assert [i.id for i in kept] == ["x1"]


def test_bad_embedder_shape_is_refused():
    with pytest.raises(dp.DataPrepError):
        dp.dedupe([item("a", "train"), item("b", "tune")],
                  embed=lambda texts: np.zeros((1, 4)))


# ------------------------------------------ quotas, IDs, validation
def test_build_splits_gives_exact_sizes_and_composition(built):
    splits, report, _, _ = built
    assert {s: len(v) for s, v in splits.items()} == {
        "train": 14, "tune": 8, "calib": 8}
    for split, items in splits.items():
        counts = {}
        for it in items:
            counts[it.source] = counts.get(it.source, 0) + 1
        assert counts == SMALL_QUOTAS[split]
    ids = [i.id for v in splits.values() for i in v]
    assert len(ids) == len(set(ids))
    assert "test" not in splits
    dp.validate_splits(splits)


def test_missing_authored_content_is_listed_not_invented(small):
    pools, _ = dp.sample_sources(2026, raw=make_raw())
    with pytest.raises(dp.ShortfallError) as err:
        dp.build_splits(pools, [], decisions={})           # nothing approved yet
    text = str(err.value)
    for needle in ("train/cross: have 0, need 2",
                   "tune/high_risk", "calib/benign",
                   "train/handbook_multi"):
        assert needle in text


def test_too_many_approved_authored_items_need_a_human_choice(small):
    pools, _ = dp.sample_sources(2026, raw=make_raw())
    extra = dp.Item(id="cross-extra", source="cross", split="train",
                    text="one more", label_reasoning="simple",
                    label_retrieval="no",
                    label_source="claude_draft_approved",
                    review_status="approved")
    with pytest.raises(dp.ShortfallError, match="author must choose"):
        dp.build_splits(pools, authored_items() + [extra],
                        decisions=approve_all(pools, authored_items() + [extra]))


def test_excluded_ids_are_refilled_from_the_oversampled_pool(small):
    pools, _ = dp.sample_sources(2026, raw=make_raw())
    ok = approve_all(pools, authored_items())
    first, _ = dp.build_splits(pools, authored_items(), decisions=ok)
    victim = next(i.id for i in first["train"]
                  if i.source == "arc_easy")
    again, _ = dp.build_splits(pools, authored_items(),
                               exclude_ids=[victim], decisions=ok)
    ids = {i.id for i in again["train"]}
    assert victim not in ids and len(again["train"]) == 14


def test_excluding_an_authored_item_reports_a_shortfall(small):
    pools, _ = dp.sample_sources(2026, raw=make_raw())
    with pytest.raises(dp.ShortfallError):
        dp.build_splits(pools, authored_items(),
                        exclude_ids=["cross-train-0"],
                        decisions=approve_all(pools, authored_items()))


def test_an_id_in_two_splits_is_rejected(built):
    splits = {s: list(v) for s, v in built[0].items()}
    clone = dp.dataclasses.replace(splits["train"][0], split="tune")
    splits["tune"][0] = clone
    with pytest.raises(dp.DataPrepError, match="both"):
        dp.validate_splits(splits)


def test_wrong_size_or_composition_is_rejected(built):
    splits = {s: list(v) for s, v in built[0].items()}
    splits["train"].pop()
    with pytest.raises(dp.DataPrepError, match="train: 13 items"):
        dp.validate_splits(splits)


def test_a_test_split_can_never_be_validated_or_written(built, tmp_path):
    splits = dict(built[0], test=[])
    with pytest.raises(dp.DataPrepError, match="exactly"):
        dp.validate_splits(splits)
    with pytest.raises(dp.DataPrepError):
        dp.write_splits(splits, out_dir=tmp_path / "o")
    assert not (tmp_path / "o").exists()


def test_squad_titles_must_stay_separate_between_splits(built):
    splits = {s: list(v) for s, v in built[0].items()}
    tune_squad = next(i for i in splits["tune"] if i.source == "squad")
    train_squad = next(i for i in splits["train"]
                       if i.source == "squad")
    idx = splits["tune"].index(tune_squad)
    splits["tune"][idx] = dp.dataclasses.replace(
        tune_squad, kb_title=train_squad.kb_title)
    with pytest.raises(dp.DataPrepError, match="titles in both"):
        dp.validate_splits(splits)


@pytest.mark.parametrize("change,message", [
    (dict(label_reasoning=None), "label_reasoning"),
    (dict(label_source=None), "label_source"),
    (dict(review_status="draft"), "not approved"),
])
def test_unapproved_or_unlabelled_authored_items_are_rejected(
        built, change, message):
    splits = {s: list(v) for s, v in built[0].items()}
    cross = next(i for i in splits["train"] if i.source == "cross")
    splits["train"][splits["train"].index(cross)] = \
        dp.dataclasses.replace(cross, **change)
    with pytest.raises(dp.DataPrepError, match=message):
        dp.validate_splits(splits)


def test_source_prior_labels_are_marked_as_such(built):
    for items in built[0].values():
        for it in items:
            if it.source in config.SOURCE_PRIORS:
                assert it.label_source == "source_prior"
            if it.source == "cross":
                assert it.label_source == "claude_draft_approved"


# ---------------------------------------------------------- labelling
def reply(count, reasoning="multi", retrieval="no"):
    return json.dumps([{"n": n, "reasoning": reasoning,
                        "retrieval": retrieval}
                       for n in range(1, count + 1)])


def test_labelling_is_off_by_default_and_makes_no_call(
        make_client, fake_backend):
    items = [item("a", "train")]
    assert config.MODEL_LABELLING_ENABLED is False
    with pytest.raises(dp.LabellingDisabledError):
        dp.label_with_llm(items, client=make_client())
    assert fake_backend.count == 0


def test_labelling_batches_of_20_hides_dataset_and_stamps_model(
        make_client, fake_backend, live, configure):
    live(APPROVED_LIVE_MODELS=frozenset({"fake-large"}))
    configure(MODEL_LABELLING_ENABLED=True)
    fake_backend.script = [reply(20), reply(5, "simple", "yes")]
    items = [dp.Item(id=f"squad-{i}", source="squad", split="train",
                     text=f"question number {i}") for i in range(25)]
    out = dp.label_with_llm(items, client=make_client())
    assert fake_backend.count == 2
    first_prompt = fake_backend.calls[0]["prompt"]
    assert "question number 0" in first_prompt
    for hidden in ("squad", "arc_easy", "gsm8k", "dataset"):
        assert hidden not in first_prompt.lower().split("questions:")[1]
    assert out[0].label_reasoning == "multi"
    assert out[24].label_retrieval == "yes"
    assert out[0].label_source.startswith("llm:fake-large:")
    assert items[0].label_source is None              # input unchanged


def test_labelling_still_needs_the_live_safeguards(
        make_client, fake_backend, configure):
    configure(MODEL_LABELLING_ENABLED=True)    # switch on, safeguards off
    with pytest.raises(llm_client.LLMBlockedError):
        dp.label_with_llm([item("a", "train")], client=make_client())
    assert fake_backend.count == 0


@pytest.mark.parametrize("bad", [
    "not json", reply(1), '[{"n":1,"reasoning":"odd","retrieval":"no"}]'])
def test_a_bad_labelling_reply_is_refused(
        make_client, fake_backend, live, configure, bad):
    live(APPROVED_LIVE_MODELS=frozenset({"fake-large"}))
    configure(MODEL_LABELLING_ENABLED=True)
    fake_backend.script = [bad]
    items = [item("a", "train"), item("b", "train")]
    with pytest.raises(dp.DataPrepError):
        dp.label_with_llm(items, client=make_client())


def test_labelling_refuses_test_items(make_client, configure):
    configure(MODEL_LABELLING_ENABLED=True)
    bad = dp.Item(id="x", source="arc_easy", split="test", text="t")
    with pytest.raises(dp.DataPrepError, match="train/tune/calib"):
        dp.label_with_llm([bad], client=make_client())


# -------------------------------------------------------------- audit
def all_items(splits):
    return [i for v in splits.values() for i in v]


def test_audit_template_is_header_only(small):
    path = dp.write_audit_template()
    assert path.read_text(encoding="utf-8").splitlines() == [
        ",".join(dp.AUDIT_COLUMNS)]


@pytest.fixture
def written(built):
    """The synthetic splits and manifest on disk, in temporary files."""
    dp.write_splits(built[0], built[1])
    return built


def split_bytes():
    paths = [*config.SPLIT_FILES.values(), config.SPLITS_MANIFEST_PATH]
    return [p.read_bytes() for p in paths]


def test_audit_sample_is_stratified_blind_and_unfilled(written, small):
    mapping = dp.audit_sample(n=8)
    assert list(mapping) == [f"A{i:03d}" for i in range(1, 9)]
    by_id = {i.id: i for i in all_items(written[0])}
    cells = [(by_id[v].label_reasoning, by_id[v].label_retrieval)
             for v in mapping.values()]
    for cell in dp.AUDIT_CELLS:
        assert cells.count(cell) == 2
    assert not {by_id[v].split for v in mapping.values()} - {"train", "tune"}
    raw = (config.AUDIT_DIR / "audit.csv").read_text(encoding="utf-8-sig")
    with open(config.AUDIT_DIR / "audit.csv", encoding="utf-8-sig",
              newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == dp.AUDIT_COLUMNS
    assert all(r["human_reasoning"] == "" and r["human_retrieval"] == ""
               for r in rows)
    lowered = raw.lower()
    for leak in ("arc_easy", "squad", "gsm8k", "handbook", "source_prior",
                 "label", "simple,", "multi,"):
        assert leak not in lowered.replace("human_", "").replace(
            "audit_id", "")
    assert not any(i in raw for i in by_id)   # real IDs stay in the map


def test_audit_sample_is_reproducible(written, small, tmp_path):
    first = dp.audit_sample(n=8, out_dir=tmp_path / "first")
    second = dp.audit_sample(n=8, out_dir=tmp_path / "second")
    assert first == second


def test_audit_sample_reports_a_thin_pool(written, small):
    with pytest.raises(dp.ShortfallError, match="Audit pool too small"):
        dp.audit_sample(n=40)


def test_audit_never_overwrites_the_authors_labels(written, small):
    dp.audit_sample(n=8)
    csv_path = config.AUDIT_DIR / "audit.csv"
    text = csv_path.read_text(encoding="utf-8").replace(
        ",,,", ",simple,no,", 1)
    csv_path.write_text(text, encoding="utf-8")
    with pytest.raises(dp.AuditError, match="refusing to overwrite"):
        dp.audit_sample(n=8)
    with pytest.raises(dp.AuditError, match="already has content"):
        dp.write_audit_template()
    assert csv_path.read_text(encoding="utf-8") == text


def fill_audit(path, mapping, by_id, flip=()):
    """TEST helper: plays the role of the human with made-up labels."""
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        old = by_id[mapping[row["audit_id"]]]
        row["human_reasoning"] = ("multi" if row["audit_id"] in flip
                                  and old.label_reasoning == "simple"
                                  else old.label_reasoning)
        row["human_retrieval"] = old.label_retrieval.upper()
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=dp.AUDIT_COLUMNS,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def test_apply_audit_overrides_labels_and_reports_counts_only(
        written, small):
    items = all_items(written[0])
    by_id = {i.id: i for i in items}
    mapping = dp.audit_sample(n=8)
    csv_path = config.AUDIT_DIR / "audit.csv"
    fill_audit(csv_path, mapping, by_id, flip={"A001", "A002", "A003",
                                               "A004", "A005", "A006",
                                               "A007", "A008"})
    before = split_bytes()
    report = dp.apply_audit(csv_path)
    assert split_bytes() == before          # the data is never rewritten
    view = dp.reviewed_view()
    changed = [r.item for r in view if r.review == "reviewed"]
    assert len(changed) == 8
    assert all(c.label_source == "human_audit" for c in changed)
    assert all(r.item.label_reasoning is None
               and r.item.label_retrieval is None
               for r in view if r.review == "unreviewed")
    assert report["n_audited"] == 8
    assert report["prior_label_sources"]["source_prior"] \
        + report["prior_label_sources"].get("claude_draft_approved",
                                            0) == 8
    saved = json.dumps(report)
    assert not any(i.text in saved for i in items)
    assert [r.item.id for r in view] == [
        o.id for o in items if o.split != "calib"]


@pytest.mark.parametrize("mutate", ["blank", "invalid", "missing_row"])
def test_incomplete_or_invalid_audits_are_refused(written, small, mutate):
    items = all_items(written[0])
    by_id = {i.id: i for i in items}
    mapping = dp.audit_sample(n=8)
    path = config.AUDIT_DIR / "audit.csv"
    fill_audit(path, mapping, by_id)
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if mutate == "blank":
        rows[0]["human_retrieval"] = ""
    elif mutate == "invalid":
        rows[0]["human_reasoning"] = "medium"
    else:
        rows.pop()
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=dp.AUDIT_COLUMNS,
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(dp.AuditError, match="not finished"):
        dp.apply_audit(path)
    assert dp.read_ledger() == []           # all rows are added, or none


# ----------------------------------------------------- knowledge base
def test_chunking_size_and_overlap():
    words = [f"w{i}" for i in range(25)]
    chunks = dp.chunk_words(" ".join(words), 10, 3)
    assert [len(c.split()) for c in chunks] == [10, 10, 10, 4]
    assert chunks[1].split()[:3] == chunks[0].split()[-3:]
    assert chunks[-1].split()[-1] == "w24"
    assert dp.chunk_words("", 10, 3) == []
    assert len(dp.chunk_words("a b c", 10, 3)) == 1
    with pytest.raises(dp.DataPrepError):
        dp.chunk_words("a b", 3, 3)


@pytest.fixture
def handbook_dir(tmp_path):
    folder = tmp_path / "hb"
    folder.mkdir()
    (folder / "Leave_Policy.md").write_text(
        "Acme Ltd leave policy. " * 12, encoding="utf-8")
    (folder / "items.jsonl").write_text("{}", encoding="utf-8")
    return folder


def test_kb_build_manifest_and_check(built, small, tmp_path,
                                     handbook_dir):
    splits, _, _, _ = built
    kb = tmp_path / "kb"
    manifest = dp.build_kb(splits, raw=make_raw(), embed=make_embed(),
                           kb_dir=kb, handbook_dir=handbook_dir)
    assert manifest["collection"] == "neuroroute_kb"
    assert manifest["distance"] == "cosine"
    assert (manifest["chunk_words"], manifest["overlap_words"]) == (10, 3)
    assert manifest["embedding_dim"] == DIM
    assert manifest["handbook_titles"] == ["Leave_Policy"]
    assert set(manifest["squad_titles"]) >= {
        "vTitle0", "vTitle1", "vTitle2"}               # all validation
    used = {i.kb_title for v in splits.values() for i in v
            if i.source == "squad"}
    assert used <= set(manifest["squad_titles"])
    unused = {f"tTitle{t}" for t in range(12)} - used
    assert unused.isdisjoint(manifest["squad_titles"])  # not every one
    assert manifest["n_chunks"] == sum(
        manifest["chunks_by_source"].values())
    assert json.loads((kb / "manifest.json").read_text(
        encoding="utf-8")) == manifest
    assert dp.check_kb(kb) == []
    stored = json.loads((kb / "manifest.json").read_text("utf-8"))
    stored["n_chunks"] += 1
    (kb / "manifest.json").write_text(json.dumps(stored), "utf-8")
    assert any("chunk count" in p for p in dp.check_kb(kb))


def test_kb_uses_cosine_distance(built, small, tmp_path, handbook_dir):
    import chromadb
    from chromadb.config import Settings
    kb = tmp_path / "kb"
    dp.build_kb(built[0], raw=make_raw(), embed=make_embed(),
                kb_dir=kb, handbook_dir=handbook_dir)
    client = chromadb.PersistentClient(
        path=str(kb), settings=Settings(anonymized_telemetry=False))
    try:
        col = client.get_collection("neuroroute_kb",
                                    embedding_function=None)
        stored = json.dumps(col.metadata or {}) + str(
            getattr(col, "configuration", ""))
        assert "cosine" in stored
        meta = col.get(limit=1)["metadatas"][0]
        assert set(meta) == {"source", "title", "chunk_id"}
    finally:
        dp._release_chroma(client)


def test_kb_switches_chroma_telemetry_off(built, small, tmp_path,
                                          handbook_dir, monkeypatch):
    import chromadb
    real = chromadb.PersistentClient
    seen = []

    def spy(*args, **kwargs):
        seen.append(kwargs["settings"].anonymized_telemetry)
        return real(*args, **kwargs)

    monkeypatch.setattr(chromadb, "PersistentClient", spy)
    dp.build_kb(built[0], raw=make_raw(), embed=make_embed(),
                kb_dir=tmp_path / "kb", handbook_dir=handbook_dir)
    dp.check_kb(tmp_path / "kb")
    assert seen == [False, False]


def test_kb_needs_handbook_embedder_and_right_dimension(
        built, small, tmp_path, handbook_dir):
    splits = built[0]
    with pytest.raises(dp.DataPrepError, match="handbook"):
        dp.build_kb(splits, raw=make_raw(), embed=make_embed(),
                    kb_dir=tmp_path / "k1",
                    handbook_dir=tmp_path / "empty")
    with pytest.raises(dp.DataPrepError, match="embedding function"):
        dp.build_kb(splits, raw=make_raw(), kb_dir=tmp_path / "k2",
                    handbook_dir=handbook_dir)
    with pytest.raises(dp.DataPrepError, match="dimensions"):
        dp.build_kb(splits, raw=make_raw(),
                    embed=lambda t: np.zeros((len(t), 3)),
                    kb_dir=tmp_path / "k3", handbook_dir=handbook_dir)


def test_minilm_loader_never_goes_online(monkeypatch):
    seen = {}

    class FakeModel:
        def __init__(self, name, **kwargs):
            seen.update(kwargs)
            raise OSError("not on disk")

    fake = types.ModuleType("sentence_transformers")
    fake.SentenceTransformer = FakeModel
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    with pytest.raises(dp.DataPrepError, match="never downloads"):
        dp.load_minilm_local_only()
    assert seen["local_files_only"] is True
    assert seen["revision"] == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    assert seen["trust_remote_code"] is False


# ------------------------------------------------- output and manifest
def test_write_splits_manifest_and_verification(built, tmp_path):
    splits, report, _, _ = built
    out = tmp_path / "out"
    manifest = dp.write_splits(splits, report, out_dir=out)
    assert sorted(p.name for p in out.iterdir()) == [
        "calib.jsonl", "splits_manifest.json", "train.jsonl",
        "tune.jsonl"]                      # and never a test file
    for split in splits:
        raw = (out / f"{split}.jsonl").read_bytes()
        entry = manifest["files"][split]
        assert entry["sha256"] == hashlib.sha256(raw).hexdigest()
        assert entry["lines"] == len(splits[split])
        assert entry["bytes"] == len(raw)
    assert manifest["test_overlap"] == "NOT RUN"
    assert dp.verify_manifest(out / "splits_manifest.json") == []
    reread = dp.read_splits(out)
    assert reread == splits


def test_writing_is_deterministic(built, tmp_path):
    first = dp.write_splits(built[0], built[1], out_dir=tmp_path / "a")
    second = dp.write_splits(built[0], built[1], out_dir=tmp_path / "b")
    assert first == second


def test_tampering_is_detected(built, tmp_path):
    out = tmp_path / "out"
    dp.write_splits(built[0], built[1], out_dir=out)
    with open(out / "train.jsonl", "a", encoding="utf-8") as handle:
        handle.write("\n")
    problems = dp.verify_manifest(out / "splits_manifest.json")
    assert any("SHA-256" in p for p in problems)


def test_nothing_is_written_when_validation_fails(built, tmp_path):
    splits = {s: list(v) for s, v in built[0].items()}
    splits["calib"].pop()
    with pytest.raises(dp.DataPrepError):
        dp.write_splits(splits, out_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_files_are_utf8_with_unicode_intact(small, tmp_path):
    odd = dp.Item(id="u", source="cross", split="train",
                  text="Zoë asks: 日本語 ₹500?")
    path = tmp_path / "u.jsonl"
    dp._write_text(path, dp._jsonl([odd]))
    assert "₹500" in path.read_text(encoding="utf-8")


# ---------------------------------------------- human-only test rules
def test_the_test_folder_and_test_files_are_off_limits(small, tmp_path):
    test_dir = config.TEST_DIR
    for target in (test_dir, test_dir / "q.jsonl",
                   tmp_path / "anywhere" / "test.jsonl",
                   tmp_path / "Test_Keys.JSONL"):
        with pytest.raises(dp.ForbiddenPathError):
            dp._safe_path(target)
        with pytest.raises(dp.ForbiddenPathError):
            dp._write_text(target, "x")
    test_dir.mkdir()
    (test_dir / "q.jsonl").write_text("secret", encoding="utf-8")
    with pytest.raises(dp.ForbiddenPathError):
        dp._read_text(test_dir / "q.jsonl")
    with pytest.raises(dp.ForbiddenPathError):
        dp.load_authored({"x": test_dir / "q.jsonl"})
    with pytest.raises(dp.ForbiddenPathError):
        dp.write_audit_template(out_dir=test_dir)


def test_no_test_split_exists_in_config_files_or_source():
    assert "test" not in config.SPLIT_FILES
    assert "test" not in config.SOURCE_QUOTAS
    assert config.NON_TEST_SPLITS == ("train", "tune", "calib")
    assert dp._FORBIDDEN_NAMES == {"test.jsonl", "test_keys.jsonl"}


def test_optional_overlap_check_reports_ids_only(small, tmp_path):
    secret = "ZZ-SECRET-QUESTION about the hidden thing"
    near_text = "NEAR text"
    test_file = tmp_path / "my_test_questions.jsonl"      # synthetic
    write_jsonl(test_file, [{"question": secret, "answer": "KEY-1234"},
                            {"text": near_text}])
    items = [item("n1", "train", "  zz-secret-question ABOUT the hidden"
                                 " thing "),
             item("n2", "tune", "NEAR text variant"),
             item("n3", "calib", "something else entirely")]
    vec = {near_text: [1.0, 0.0], "NEAR text variant": [0.97, 0.24]}
    ids = dp.check_test_overlap(
        test_file, items, embed=make_embed(vec),
        report_path=tmp_path / "report.json")
    assert ids == ["n1", "n2"]
    report_text = (tmp_path / "report.json").read_text(encoding="utf-8")
    for leaked in (secret, "KEY-1234", near_text, "hidden thing"):
        assert leaked not in report_text
    report = json.loads(report_text)
    assert report["ids_to_remove"] == ["n1", "n2"]
    assert report["status"] == "RUN"


def test_overlap_check_errors_never_echo_test_content(small, tmp_path):
    test_file = tmp_path / "t.jsonl"
    test_file.write_text('{"question": "TOP-SECRET"}\nTOP-SECRET broken\n',
                         encoding="utf-8")
    with pytest.raises(dp.DataPrepError) as err:
        dp.check_test_overlap(test_file, [item("a", "train")])
    assert "TOP-SECRET" not in str(err.value)
    assert err.value.__cause__ is None


def test_default_build_never_runs_the_overlap_check(built, tmp_path):
    manifest = dp.write_splits(built[0], built[1],
                               out_dir=tmp_path / "o")
    assert manifest["test_overlap"] == "NOT RUN"
    assert not (config.AUDIT_DIR / "test_overlap_report.json").exists()


# ------------------------------------------------------------ download
def test_download_refuses_without_confirm(small):
    calls = []
    with pytest.raises(dp.DataPrepError, match="confirm=True"):
        dp.download(fetch=calls.append)
    with pytest.raises(dp.DataPrepError):
        dp.download(confirm="yes", fetch=calls.append)
    assert calls == []


def sizes():
    return {config.DATASET_URL.format(
        repo=d["repo"], revision=d["revision"], path=p): n
        for d in config.DATASETS.values() for p, n in d["files"].values()}


def test_download_fetches_exactly_the_pinned_files(small):
    expected, calls = sizes(), []

    def fetch(url):
        calls.append(url)
        return b"x" * expected[url]

    saved = dp.download(confirm=True, fetch=fetch)
    assert calls == list(expected) and len(calls) == 5
    assert not [u for u in calls if "/test-" in u]
    assert all("/resolve/" in u and "/main/train" not in u[:60]
               for u in calls)
    assert all(p.exists() and p.parent == config.DATA_RAW_DIR
               for p in saved.values())


def test_download_rejects_wrong_size(small):
    with pytest.raises(dp.DataPrepError, match="Not saved"):
        dp.download(confirm=True, fetch=lambda url: b"short")
    assert not list(config.DATA_RAW_DIR.glob("*"))


def test_download_code_never_uses_load_dataset():
    import inspect
    source = inspect.getsource(dp.download)
    assert "load_dataset(" not in source


def test_importing_data_prep_has_no_side_effects(tmp_path):
    import subprocess
    code = ("import sys, socket\n"
            f"sys.path.insert(0, {str(config.PROJECT_ROOT)!r})\n"
            "sys.dont_write_bytecode = True\n"
            "def boom(*a, **k): raise SystemExit('network used')\n"
            "socket.socket.connect = boom\n"
            "import data_prep\n"
            "print('ok')\n")
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], cwd=tmp_path,
        capture_output=True, text=True)
    assert result.stdout.strip() == "ok", result.stderr
    assert list(tmp_path.iterdir()) == []


def test_unapproved_calibration_is_a_reported_shortfall(small):
    pools, _ = dp.sample_sources(2026, raw=make_raw())
    with pytest.raises(dp.ShortfallError) as err:
        dp.build_splits(pools, authored_items(), decisions={})
    text = str(err.value)
    assert "calib/arc_easy: have 0" in text and "undecided" in text
    assert "train/" not in text
