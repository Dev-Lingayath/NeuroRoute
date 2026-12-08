"""tests/test_config.py - the safe defaults and key numbers."""
from pathlib import Path

import config


def test_live_calls_are_off_by_default():
    assert config.LIVE_CALLS_ENABLED is False


def test_live_model_allow_list_is_empty():
    assert config.APPROVED_LIVE_MODELS == frozenset()


def test_daily_cap_is_unset_by_default():
    assert config.DAILY_CALL_CAP is None


def test_candidate_models_are_not_approved():
    ids = set(config.CANDIDATE_MODEL_IDS.values())
    assert ids == {"gemini-3.1-flash-lite", "gemini-4-hydrogen"}
    assert ids.isdisjoint(config.APPROVED_LIVE_MODELS)


def test_every_model_in_use_has_a_dated_usd_price():
    for model_id in set(config.MODELS.values()) - config.UNPRICED_MODELS:
        price = config.PRICES[model_id]
        assert price["currency"] == "USD"
        assert price["checked"] == "2026-12-02"
        assert price["source"].startswith("https://")


def test_split_sizes_and_seed_match_the_approved_decisions():
    assert config.SPLIT_SIZES == {
        "train": 450, "tune": 150, "calib": 150, "test": 170}
    assert config.SEED == 2026


def test_test_set_groups_add_up_to_170():
    assert sum(config.TEST_GROUPS.values()) == 170
    assert config.TEST_GROUPS["high_risk"] == 20
    assert config.TEST_GROUPS["lookalike"] == 10


def test_only_the_balanced_profile_exists():
    assert list(config.PROFILES) == ["balanced"]
    assert config.PROFILES["balanced"] == {
        "max_escalations": 2, "max_calls": 5,
        "max_seconds": 20, "top_k": 3}


def test_policy_bars_and_group_size_are_fixed():
    assert config.BARS == {"low": 0.80, "high": 0.90}
    assert config.MIN_GROUP_N == 20


def test_routing_table_covers_all_four_low_risk_cases():
    assert config.ROUTING_TABLE == {
        ("simple", "no"): "fast",
        ("simple", "yes"): "grounded",
        ("multi", "no"): "reason",
        ("multi", "yes"): "grounded_reason"}


def test_safe_has_a_verifier_and_retrieval_graphs_have_nli():
    assert "verify" in config.GRAPH_STEPS["safe"]
    for name in ("grounded", "grounded_reason", "safe"):
        assert "nli_check" in config.GRAPH_STEPS[name]


def test_statuses_are_exactly_the_six_named_in_spec_table_6_6():
    # The spec text says "seven" but its table names six. We copy the
    # six and invent no seventh. Update this test if the author
    # resolves the gap.
    assert config.TERMINAL_STATUSES == (
        "ACCEPTED", "RETURNED_UNVERIFIED", "HUMAN_REVIEW",
        "UNSUPPORTED_INPUT", "UNREADABLE_IMAGE", "ERROR")


def test_paths_are_pathlib_paths():
    assert isinstance(config.PROJECT_ROOT, Path)
    assert config.CACHE_DB_PATH.name == "cache.db"
    assert config.CALLS_DB_PATH.name == "neuroroute.db"


def test_config_never_touches_the_environment_or_env_file():
    source = (config.PROJECT_ROOT / "config.py").read_text(
        encoding="utf-8")
    for forbidden in ("os.environ", "getenv", "dotenv", "load_dotenv"):
        assert forbidden not in source


def test_shared_dataclasses_build_with_defaults():
    query = config.Query(id="q1", text="fake question 1")
    assert query.profile == "balanced"
    step = config.Step(node="llm")
    assert step.cached is False and step.detail == {}
    other = config.Step(node="llm")
    assert step.detail is not other.detail  # no shared default
    trace = config.Trace(request_id="r1", query=query)
    assert trace.steps == [] and trace.status is None


# ---------------- Phase 3b data-preparation settings ----------------
def test_source_quotas_add_up_to_the_split_sizes():
    for split in ("train", "tune", "calib"):
        assert sum(config.SOURCE_QUOTAS[split].values()) == \
            config.SPLIT_SIZES[split]
    assert config.SOURCE_QUOTAS["train"] == {
        "arc_easy": 120, "squad": 120, "gsm8k": 120,
        "handbook_simple": 20, "cross": 40, "handbook_multi": 30}


def test_risk_quotas_match_the_approved_allocation():
    assert config.SOURCE_QUOTAS["tune"]["high_risk"] == 15
    assert config.SOURCE_QUOTAS["tune"]["benign"] == 15
    assert config.SOURCE_QUOTAS["calib"]["high_risk"] == 30
    assert config.SOURCE_QUOTAS["calib"]["benign"] == 15
    assert "high_risk" not in config.SOURCE_QUOTAS["train"]


def test_there_is_no_test_split_in_the_data_prep_settings():
    assert config.NON_TEST_SPLITS == ("train", "tune", "calib")
    assert set(config.SPLIT_FILES) == {"train", "tune", "calib"}
    assert set(config.SOURCE_QUOTAS) == {"train", "tune", "calib"}
    assert config.TEST_DIR == config.DATA_DIR / "test"


def test_model_labelling_is_off_by_default():
    assert config.MODEL_LABELLING_ENABLED is False
    assert config.LABEL_BATCH_SIZE == 20


def test_dataset_settings_use_only_the_approved_public_sources():
    assert {k: v["repo"] for k, v in config.DATASETS.items()} == {
        "arc_easy": "allenai/ai2_arc", "squad": "rajpurkar/squad",
        "gsm8k": "openai/gsm8k"}
    for spec in config.DATASETS.values():
        assert len(spec["revision"]) == 40
        assert "test" not in spec["files"]
        assert not [p for p, _ in spec["files"].values() if "test" in p]


def test_data_prep_numbers_match_the_approved_decisions():
    assert config.SQUAD_TITLE_FRACTIONS == (0.6, 0.2, 0.2)
    assert config.DEDUPE_THRESHOLD == 0.95
    assert config.AUDIT_SIZE == 60
    assert (config.KB_CHUNK_WORDS, config.KB_OVERLAP_WORDS,
            config.KB_EMBED_DIM) == (150, 30, 384)
    assert config.KB_COLLECTION == "neuroroute_kb"
    assert config.KB_DISTANCE == "cosine"


def test_source_priors_cover_only_sources_with_a_real_prior():
    assert set(config.SOURCE_PRIORS) == {
        "arc_easy", "squad", "gsm8k", "handbook_simple",
        "handbook_multi"}
    assert "cross" not in config.SOURCE_PRIORS
