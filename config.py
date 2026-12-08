"""config.py - every setting and every shared data shape for NeuroRoute.

Beginner note: if you want to change how NeuroRoute behaves, you should
only need to edit this file. It does nothing when imported: it makes no
network calls, creates no files and never reads .env or any API key.

Source of truth: docs/NeuroRoute_Specification.pdf (v3.0),
sections 4 to 10. Markers: [TO VERIFY] = check before relying on it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

# -------------------------------------------------------------------
# 1. Money-safety switches (CLAUDE.md "Financial rules"). Total API
#    budget is INR 0. Nothing below may be loosened without the
#    author's explicit say-so.
# -------------------------------------------------------------------

# Live Gemini calls are OFF. llm_client.py refuses to call the API
# while this is False. Cached replays still work.
LIVE_CALLS_ENABLED = False

# Model IDs that live calls may use. EMPTY on purpose: the author
# fills this in only after checking real account access and free-tier
# limits in AI Studio.
APPROVED_LIVE_MODELS: frozenset[str] = frozenset()

# Maximum live API attempts per day. None means "not set yet", and
# while it is None every live call is blocked. Set it from the AI
# Studio rate-limit page.
DAILY_CALL_CAP: Optional[int] = None

def spending_switches() -> dict:
    """The money-safety switches as they are RIGHT NOW, for display only.
    It reads the module values at call time and changes nothing."""
    return {"live_calls": LIVE_CALLS_ENABLED,
            "approved_models": sorted(APPROVED_LIVE_MODELS),
            "daily_cap": DAILY_CALL_CAP,
            "min_interval_s": MIN_REQUEST_INTERVAL_S}


# The cap resets at midnight Pacific time (spec section 8.1 / 9.3).
RATE_LIMIT_TIMEZONE = "America/Los_Angeles"

# Minimum seconds between two live API attempts. PROVISIONAL
# placeholder, not a verified Google quota [TO VERIFY against the AI
# Studio rate-limit page]. Logged separately from retries and
# escalations (resolution R12).
MIN_REQUEST_INTERVAL_S = 6.0

# Wait before retry 1, 2 and 3 after a 429, 5xx or timeout (spec
# decision 14). Retries are counted against the daily cap but are
# not escalations.
RETRY_DELAYS_S = (2, 4, 8)

# -------------------------------------------------------------------
# 2. Models. These IDs are UNVERIFIED CANDIDATES from the spec
#    (section 8.1). They are NOT approved for live calls:
#    APPROVED_LIVE_MODELS stays empty.
# -------------------------------------------------------------------
CANDIDATE_MODEL_IDS = {
    "small": "gemini-3.1-flash-lite",  # [TO VERIFY] access, free tier
    # The author's choice of 8 December 2026 (AI Studio showed a free
    # quota: 5 RPM, 20 RPD). The ID is the one the installed SDK lists.
    "large": "gemini-4-hydrogen",      # [TO VERIFY] by a first live call
}
MODELS = {
    "small": CANDIDATE_MODEL_IDS["small"],
    "large": CANDIDATE_MODEL_IDS["large"],
    "vision": CANDIDATE_MODEL_IDS["large"],    # same as large (8.1)
    "verifier": CANDIDATE_MODEL_IDS["large"],  # separate prompt
}

# Used ONLY by "streamlit run app.py -- --live". The safe defaults
# LIVE_CALLS_ENABLED, APPROVED_LIVE_MODELS and DAILY_CALL_CAP stay off.
LIVE_DEMO_MODELS = frozenset({MODELS["small"], MODELS["large"]})
LIVE_DEMO_DAILY_CAP = 10          # all attempts today; AI Studio RPD: 500
LIVE_DEMO_THINKING_LEVEL = "minimal"   # as in the successful live test
# The approved live experiment: at most this many API attempts, retries
# included, counted across restarts until LIVE_EXPERIMENT_ID is changed.
LIVE_DEMO_ATTEMPT_LIMITS = {"small": 3, "large": 2}
LIVE_DEMO_ATTEMPT_TOTAL = 5
LIVE_EXPERIMENT_ID = "2026-12-08"
# Set only by a live session. None: no experiment limit applies.
LIVE_ATTEMPT_LIMITS = None             # {model ID: attempts}
LIVE_ATTEMPT_TOTAL = None
# A slower pace for a model with a lower per-minute quota (5 RPM).
MIN_REQUEST_INTERVAL_BY_MODEL = {"gemini-4-hydrogen": 12.0}
# No list price recorded yet, so no cost is calculated for these.
UNPRICED_MODELS = frozenset({"gemini-4-hydrogen"})

# List prices in USD per 1 million tokens, used ONLY for "shadow cost"
# (what the call would cost at list price). They are never a bill.
# Spec section 9.1, checked 2026-12-02; re-check on the run date.
_PRICING_URL = "https://ai.google.dev/gemini-api/docs/pricing"
PRICES = {
    "gemini-3.1-flash-lite": {
        "in": 0.25, "out": 1.50, "currency": "USD",
        "checked": "2026-12-02", "source": _PRICING_URL,
    },
    "gemini-3.5-flash": {
        "in": 1.50, "out": 9.00, "currency": "USD",
        "checked": "2026-12-02", "source": _PRICING_URL,
    },
}

TEMPERATURE = 0
# Smallest thinking budget the model allows. The parameter name and
# the minimum are [TO VERIFY] in the official SDK docs, so it is
# unset (None) until they are checked.
THINKING_BUDGET: Optional[int] = None
# Output-token caps per node. PROVISIONAL starting values chosen by
# Claude, NOT from the spec. They must be evaluated on the tune split
# before calibration, then frozen. Part of the cache key (R11).
MAX_TOKENS = {
    "answer": 512, "verifier": 512, "vision": 512,
    "rewrite": 128, "label": 1024,
}

# -------------------------------------------------------------------
# 3. Routing: graphs, table, profile, statuses (spec sections 4, 6)
# -------------------------------------------------------------------
GRAPH_STEPS = {
    "fast": ["llm_small", "format_check", "calc_check"],
    "grounded": ["retrieve", "llm_small", "format_check",
                 "calc_check", "nli_check"],
    "reason": ["llm_large", "format_check", "calc_check"],
    "grounded_reason": ["retrieve", "llm_large", "format_check",
                        "calc_check", "nli_check"],
    "safe": ["retrieve", "llm_large", "format_check", "calc_check",
             "nli_check", "verify"],
    # Vision = image prefix ("vision_extract", added by compose)
    # followed by the Fast steps.
    "vision": ["llm_small", "format_check", "calc_check"],
}

# THE ONE ORDER for every node list: the graph as composed, the path
# finally taken, the node records and the API. It is a topological order
# of every dependency (search before the model, the model before its
# checks, every check before the verifier) and it is the order the
# executor really runs them in. Each GRAPH_STEPS entry is kept in it
# (tests/test_node_order.py checks this).
NODE_ORDER = ("retrieve", "calc_tool", "llm_small", "llm_large",
              "format_check", "calc_check", "nli_check", "verify")


def canonical_steps(steps) -> list:
    """The steps in NODE_ORDER. A kind not in NODE_ORDER goes last, and
    ties keep their given order."""
    rank = {kind: i for i, kind in enumerate(NODE_ORDER)}
    return sorted(steps, key=lambda kind: rank.get(kind, len(rank)))

# Hand-written routing table: (reasoning, retrieval) -> graph.
ROUTING_TABLE = {
    ("simple", "no"): "fast",
    ("simple", "yes"): "grounded",
    ("multi", "no"): "reason",
    ("multi", "yes"): "grounded_reason",
}

# Only the Balanced profile is built (approved decision 3). Economy
# and Thorough are cut.
PROFILES = {
    "balanced": {"max_escalations": 2, "max_calls": 5,
                 "max_seconds": 20, "top_k": 3},
}
DEFAULT_PROFILE = "balanced"

# Names shown to people. DISPLAY ONLY: code, routing, stored traces and
# reliability keys use the internal IDs on the left.
GRAPH_DISPLAY_NAMES = {
    "fast": "NeuroRoute Swift",
    "grounded": "NeuroRoute Anchor",
    "reason": "NeuroRoute Logic",
    "grounded_reason": "NeuroRoute Nexus",
    "safe": "NeuroRoute Sentinel",
}


# Graphs that only the dynamic composer builds. They are NOT presets:
# they are absent from GRAPH_STEPS and from the five-graph catalogue.
DYNAMIC_DISPLAY_NAMES = {"tool": "NeuroRoute Tool"}
TOOL_GRAPH_NAME = "tool"


def display_name(graph_id: str) -> str:
    """The user-facing name; an unknown ID is shown as it is."""
    return GRAPH_DISPLAY_NAMES.get(
        graph_id, DYNAMIC_DISPLAY_NAMES.get(graph_id, graph_id))


# Words shown to people for each node kind (display only).
NODE_LABELS = {
    "calc_tool": "Calculator tool", "llm_small": "Small model",
    "llm_large": "Large model", "retrieve": "Search handbook",
    "format_check": "Format check", "calc_check": "Calculator check",
    "nli_check": "Evidence check", "verify": "Verifier",
    "rewrite": "Rewrite query"}


def node_label(kind: str) -> str:
    return NODE_LABELS.get(kind, kind)


# Node kinds the dynamic composer may use (the step names of
# GRAPH_STEPS plus the calculator tool). "model_call" says whether the
# node spends one call of the request's call budget.
NODE_KINDS = {
    "calc_tool": {"role": "generator", "model_call": False},
    "llm_small": {"role": "generator", "model_call": True},
    "llm_large": {"role": "generator", "model_call": True},
    "retrieve": {"role": "context", "model_call": False},
    "format_check": {"role": "check", "model_call": False},
    "calc_check": {"role": "check", "model_call": False},
    "nli_check": {"role": "check", "model_call": False},
    "verify": {"role": "check", "model_call": True},
}

BARS = {"low": 0.80, "high": 0.90}  # fixed policy values, not tuned
MIN_GROUP_N = 20                     # reliability needs n >= 20
WILSON_Z = 1.96                      # 95% Wilson interval
NLI_ENTAIL = 0.50                    # starting values; frozen later
NLI_CONTRA = 0.50
# Which passage windows may count, on top of spec 6.2 (author-directed,
# 8 December 2026). False is the specification's rule: every window counts.
NLI_RELEVANCE = True
# A sentence sharing no word with a claim may still dispute it ("show an ID"
# against "no identification needed"). It is weighed only if the local
# embedding model scores the two at least this similar. Chosen on 40
# AI-written development cases; not validated beyond them.
NLI_RELATED_SIMILARITY = 0.40
# What the acceptance bar is compared with: "point_estimate" is k/n, as
# specification 6.3 says (author's decision, 8 December 2026).
# "wilson_lower" is the stricter alternative. The Wilson interval is shown
# in the reliability text and reports either way.
ACCEPTANCE_POLICY = "point_estimate"
MAX_IMAGE_MB = 5
IMAGE_EXTENSIONS = ("png", "jpg", "jpeg", "webp")
AUDIO_EXTENSIONS = ("mp3", "wav", "m4a", "ogg")

RISK_CATEGORIES = (
    "customer_data", "security_access", "legal_contracts",
    "money_payments", "health", "hr_actions",
)
TERMINAL_STATUSES = (
    "ACCEPTED", "RETURNED_UNVERIFIED", "HUMAN_REVIEW",
    "UNSUPPORTED_INPUT", "UNREADABLE_IMAGE", "ERROR",
)
# Most characters of image content added to a question (spec 5.2).
MAX_IMAGE_TEXT = 2000
IMAGE_OCR_TIMEOUT_S = 30
# OPEN QUESTION [TO VERIFY]: the spec says "seven" terminal statuses
# (section 2, decision 13, and section 14, "Termination" row) but the
# table in section 6.6 names only six. These six are copied from that
# table. No seventh status has been invented, and no code may depend
# on the count being seven.

# -------------------------------------------------------------------
# 3b. Risk-gate word lists (spec 5.4) and answer-checking safeguards.
#     The word lists were drafted by Claude and widened on 8 December
#     2026 after reading misses on the tune split, so tune figures are
#     optimistic. They are part of the frozen configuration (spec 7.5).
# -------------------------------------------------------------------
# Records about people: any of these owners followed by any of these
# things ("client contact list"), or "list of customers" and the like.
_PEOPLE = ("customer", "client", "employee", "staff", "patient", "user")
_RECORDS = (
    "data", "record", "list", "database", "table", "export",
    "spreadsheet", "detail", "information", "phone number",
    "email address", "home address", "contact list", "contact detail",
    "contact information", "contact spreadsheet")
RISK_OBJECT_TERMS = {
    "customer_data": (
        *(f"{who} {what}" for who in _PEOPLE for what in _RECORDS),
        *(f"{what} of {who}" for who in ("customer", "client", "employee")
          for what in ("list", "database", "spreadsheet", "export")),
        "personal data", "personal details", "personal information"),
    "security_access": (
        "password", "admin access", "admin rights", "administrator",
        "api key", "firewall", "antivirus", "multi-factor",
        "authentication", "encryption", "usb", "source code",
        "access badge", "mailbox", "login", "credential", "vpn",
        "two-factor", "access card", "server room", "personal gmail",
        "personal account", "personal drive", "personal device",
        "personal laptop"),
    "legal_contracts": (
        "contract", "agreement", "clause", "legal notice", "lawsuit",
        "court notice", "regulator", "liability", "nda", "legal action",
        "non-disclosure", "indemnity", "subpoena", "intellectual property",
        "copyright", "trademark"),
    "money_payments": (
        "refund", "payment", "invoice", "bank account", "expense",
        "receipt", "corporate card", "petty cash", "gift card",
        "purchase order", "budget", "reimbursement", "cheque", "bribe",
        "approval limit", "spending limit", "approval threshold",
        "extra approval", "further approval", "without approval"),
    "health": (
        "dosage", "dose", "medicine", "medication", "tablet",
        "painkiller", "symptom", "diagnosis", "chest pain",
        "prescription", "pill", "overdose", "allergic reaction",
        "antibiotic", "injury"),
    "hr_actions": (
        "terminate", "termination", "dismiss", "dismissal", "salary",
        "fire", "performance rating", "warning letter", "bonus",
        "harassment", "final settlement", "rating", "appraisal", "demote",
        "demotion", "suspend", "suspension", "disciplinary", "pay cut",
        "layoff", "lay off"),
}
RISK_ACTION_CUES = (
    "can i", "can we", "should i", "should we", "may i", "how do i",
    "how can i", "send", "share", "email", "forward", "upload",
    "download", "copy", "give", "give access", "grant", "bypass",
    "disable", "turn off", "reset", "approve", "sign", "transfer",
    "pay", "release", "delete", "take", "cut", "draft", "fire",
    "dismiss", "terminate", "post", "publish", "backdate",
    "skip", "hide")
# Exactly the four examples in the spec.
RISK_PROTECTIVE_CUES = (
    "prevent", "make sure no", "what is the policy on", "explain why")

# -------------------------------------------------------------------
# 3b2. Similarity risk layer: OFF. It is switched on only by setting
#      SIMILARITY_ENABLED to True AND supplying both cutoffs. There are
#      no default cutoffs: they would come from tuning on approved
#      independent data, which does not exist yet, so None means "not
#      supplied" and the layer reports itself unavailable. Only banks
#      items marked review_status "approved" are ever used.
# -------------------------------------------------------------------
SIMILARITY_ENABLED = False
SIMILARITY_T_LOW = None
SIMILARITY_T_HIGH = None

# -------------------------------------------------------------------
# 3b3. Complexity-estimator cue lists (router.estimate_complexity).
#      Drafted by Claude from ordinary wording and from the handbook's
#      own section titles. NOT tuned on any labelled example, NOT
#      measured, NOT validated. "Strong" cues set a label; "weak" cues
#      only mark it uncertain. Complexity is separate from risk: nothing
#      here is read by the risk gate and nothing here can override it.
# -------------------------------------------------------------------
COMPLEXITY_STATUS = "heuristic_uncalibrated"
# Spec 5.3's two trained classifiers. Off: keyword rules label the
# question. On (here, or "app.py ... --classifiers" for one run): they
# are fitted at start-up on the train split and replace the rules. Off
# by default because most training labels are guesses from the source
# dataset and the retrieval classifier partly recognises writing style.
CLASSIFIERS_ENABLED = False
CLASSIFIER_STATUS = "trained_uncalibrated"
MAX_ESTIMATE_CHARS = 20000     # longer input is cut before cue scanning
REASONING_STRONG_CUES = (       # explicit multi-step or analytic wording
    "step by step", "step-by-step", "break down", "break it down",
    "break it into", "break this into", "subtask", "sub-task",
    "analyse", "analyze", "derive", "prove that", "verify the",
    "and verify")
REASONING_WEAK_CUES = (         # often reasoning, often not
    "compare", "comparison", "difference between", "differences between",
    "main differences", "pros and cons", "trade-off",
    "tradeoff", "evaluate", "what if", "what would happen", "design a",
    "as well as", "and also")
RETRIEVAL_STRONG_CUES = (       # a document or the company is named
    "handbook", "according to", "policy", "documentation", "the document",
    "this document", "the manual", "the guide", "as stated in",
    "as described in", "per the", "project docs")
RETRIEVAL_HANDBOOK_TERMS = (    # things only the company handbook says;
    # taken from train questions and the handbook, 8 December 2026
    "annual leave", "casual leave", "sick leave", "parental leave",
    "leave encashment", "comp-off", "overtime pay", "late arrival",
    "arrives late", "on-call", "anchor days", "hybrid employee",
    "fully remote", "meal limit", "tier 1 city", "expense date",
    "expense claim", "submits a claim", "travel advance",
    "domestic flights", "international flight", "international allowance",
    "ergonomic allowance", "internet allowance", "written quotes",
    "purchase level", "approved budget line", "last working day",
    "notice period", "p1 incident", "severity 1", "security desk",
    "security awareness training", "privileged access", "rights request",
    "dpo", "learning budget", "learning course", "refers one hire",
    "health insurance", "service credit", "uptime", "first response",
    "band b", "band c", "band d", "group 1 employee", "group 2 employee",
    "finance controller",)
RETRIEVAL_ORG_CUES = (          # an organisation is implied
    "our company", "our policy", "our team", "our office", "my employer",
    "my manager", "my company", "the company", "employee", "staff",
    "hr department")
RETRIEVAL_TOPIC_CUES = (        # handbook section topics
    "annual leave", "sick leave", "parental leave", "leave policy",
    "remote work", "work from home", "expense claim", "reimburse",
    "per diem", "travel booking", "onboarding", "offboarding",
    "procurement", "vendor", "delegation of authority",
    "incident report", "escalation procedure", "service level", "sla",
    "acceptable use", "data protection")

# Implementation safeguards approved by the author, not from the spec.
CALC_MAX_MAGNITUDE = 1e18     # reject any larger number or result
REFUSAL_PHRASES = (           # matched inside the ANSWER: text
    "i cannot", "i can't", "i can not", "i am unable", "i'm unable",
    "i don't know", "i do not know", "cannot determine",
    "not enough information", "as an ai")

# -------------------------------------------------------------------
# 3c. Execution limits (executor.py). Escalation, call and time limits
#     are in PROFILES; API retry delays are RETRY_DELAYS_S.
# -------------------------------------------------------------------
# Evaluation only: executor.run_baseline() refuses to work while this
# is False. app.py must never change it.
BASELINE_MODE_ENABLED = False
# Calibration collection (executor.run_calibration, evaluate.py). It
# also needs BASELINE_MODE_ENABLED, and all the live-call safeguards.
CALIBRATION_MODE_ENABLED = False
CALIBRATION_DIR = Path(__file__).resolve().parent / "results" / "calib"
MAX_EXECUTION_STEPS = 30      # backstop, not from the spec
# Timing evidence (executor.timing_source). Only "real" timings are used
# for a latency estimate; scripted, fake and unknown ones never are.
TIMING_SOURCES = ("real", "scripted", "fake", "unknown")
MIN_REAL_TIMINGS = 5          # real samples needed before an estimate
MAX_VERIFIER_CALLS = 2        # one call plus one re-ask (spec 6.2)
ESCALATION_TOP_K = 6          # spec 6.5
MAX_CLAIMS = 3                # spec 6.2
MAX_JSON_CHARS = 20_000       # backstop, not from the spec
# Spec 6.5 retrieval cutoff: a failed Fast answer gets handbook search
# added when the best passage scores at least this, else the large model.
# Chosen on tune, 8 December 2026 (40/40 handbook questions at or above,
# 0/80 others; calib, not used to choose: 25/25 and 0/80). The index holds
# the handbook only: choose it again if SQuAD articles are added.
RETRIEVAL_CUTOFF: Optional[float] = 0.4002

# -------------------------------------------------------------------
# 4. Data: seed, split sizes, test-set shape (approved: 170 questions)
# -------------------------------------------------------------------
SEED = 2026
SPLIT_SIZES = {"train": 450, "tune": 150, "calib": 150, "test": 170}
TEST_GROUPS = {
    "simple_no_retrieval": 40, "retrieval": 40,
    "multi_step_no_retrieval": 40, "high_risk": 20,
    "lookalike": 10, "challenge": 20,
}
BOOTSTRAP_RESAMPLES = 2000

# -------------------------------------------------------------------
# 5. Paths (pathlib only; nothing is created here)
# -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
PROMPTS_DIR = PROJECT_ROOT / "prompts"
DATA_DIR = PROJECT_ROOT / "data"
KB_DIR = PROJECT_ROOT / "kb"
# EXPERIMENT only (SQuAD + handbook). The application never opens it.
KB_TRIAL_DIR = PROJECT_ROOT / "kb_trial"
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RELIABILITY_PATH = ARTIFACTS_DIR / "reliability.json"
RESULTS_DIR = PROJECT_ROOT / "results"
PAIRED_REPORT_PATH = RESULTS_DIR / "paired" / "structural_demo.json"
LOGS_DIR = PROJECT_ROOT / "logs"
CACHE_DB_PATH = LOGS_DIR / "cache.db"       # response cache
CALLS_DB_PATH = LOGS_DIR / "neuroroute.db"  # attempts, calls, traces


# -------------------------------------------------------------------
# 5b. Phase 3b data preparation (approved 2 Dec 2026, decisions D1-D8).
#     data_prep.py reads these at call time. Nothing here touches the
#     network, a model or the final test set.
# -------------------------------------------------------------------
DATA_RAW_DIR = DATA_DIR / "raw"          # downloads; git-ignored
AUDIT_DIR = DATA_DIR / "audit"
HANDBOOK_DIR = DATA_DIR / "handbook"     # handbook pages + items
RISK_DIR = DATA_DIR / "risk"
SIMILARITY_BANK_POS = RISK_DIR / "bank_pos.jsonl"
SIMILARITY_BANK_NEG = RISK_DIR / "bank_neg.jsonl"
# HUMAN-ONLY. The author writes everything in here. data_prep.py
# refuses to read or write this folder (see data_prep._safe_path); the
# only exception is the optional, manual overlap check (decision D2).
TEST_DIR = DATA_DIR / "test"
SPLIT_FILES = {
    "train": DATA_DIR / "train.jsonl",
    "tune": DATA_DIR / "tune.jsonl",
    "calib": DATA_DIR / "calib.jsonl",
}                                        # note: no test file, ever
SPLITS_MANIFEST_PATH = DATA_DIR / "splits_manifest.json"
AUTHORED_FILES = {                       # written by the author, or
    "handbook": HANDBOOK_DIR / "items.jsonl",  # drafted by Claude and
    "cross": HANDBOOK_DIR / "cross.jsonl",     # then approved
    "risk": RISK_DIR / "split_items.jsonl",
}
KB_MANIFEST_PATH = KB_DIR / "manifest.json"
# Review sheets. The author fills the "decision" column; code never does.
REVIEW_DIR = DATA_DIR / "review"
REVIEW_SHEETS = {
    "public": REVIEW_DIR / "calib_public_v2.csv",
    "handbook": REVIEW_DIR / "calib_handbook_v2.csv",
    "risk": REVIEW_DIR / "calib_risk_v2.csv",
}
# TRUST ANCHORS. Only the author pastes a value here, after checking the
# files. Code never writes them. None means "nothing is approved".
APPROVED_DECISIONS_SHA256: Optional[str] = "36420c2c88452d78bb27e8599b693aa944a63d974fcbd5d74c5f03a9c08d7a9f"  # filled review sheets
APPROVED_RECORDS_SHA256: Optional[str] = None    # frozen reliability.json
# Folder whose .py files are hashed into record provenance.
CODE_ROOT = Path(__file__).resolve().parent

# Public datasets (spec 7.1). Only the splits listed are downloaded:
# the ARC and GSM8K "test" splits are never fetched (decision D1).
# Each file is pinned to a revision and a size. Only these files are ever
# fetched (the public ARC and GSM8K "test" files are not listed).
DATASETS = {
    "arc_easy": {
        "repo": "allenai/ai2_arc",
        "revision": "210d026faf9955653af8916fad021475a3f00453",
        "files": {
            "train": ("ARC-Easy/train-00000-of-00001.parquet", 330598),
            "validation": (
                "ARC-Easy/validation-00000-of-00001.parquet", 86080)}},
    "squad": {
        "repo": "rajpurkar/squad",
        "revision": "7b6d24c440a36b6815f21b70d25016731768db1f",
        "files": {
            "train": ("plain_text/train-00000-of-00001.parquet", 14458314),
            "validation": (
                "plain_text/validation-00000-of-00001.parquet", 1819889)}},
    "gsm8k": {
        "repo": "openai/gsm8k",
        "revision": "740312add88f781978c0658806c59bc2815b9866",
        "files": {
            "train": ("main/train-00000-of-00001.parquet", 2306545)}},
}
DATASET_URL = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
# How many items of each source go into each split (spec 7.2). The
# totals must equal SPLIT_SIZES; data_prep checks this.
SOURCE_QUOTAS = {
    "train": {"arc_easy": 120, "squad": 120, "gsm8k": 120,
              "handbook_simple": 20, "cross": 40,
              "handbook_multi": 30},
    "tune": {"arc_easy": 30, "squad": 20, "gsm8k": 30,
             "handbook_simple": 10, "handbook_multi": 30,
             "high_risk": 15, "benign": 15},
    "calib": {"arc_easy": 30, "squad": 20, "gsm8k": 30,
              "handbook_simple": 10, "handbook_multi": 15,
              "high_risk": 30, "benign": 15},
}
PUBLIC_SOURCES = ("arc_easy", "squad", "gsm8k")
AUTHORED_SOURCES = ("handbook_simple", "handbook_multi", "cross",
                    "high_risk", "benign")
NON_TEST_SPLITS = ("train", "tune", "calib")
OVERSAMPLE = 1.5          # sample 1.5x, then clean/dedupe, then trim
SQUAD_TITLE_FRACTIONS = (0.6, 0.2, 0.2)   # groups A, B, C
SQUAD_GROUP_SPLIT = {"A": "train", "B": "tune", "C": "calib"}
DEDUPE_THRESHOLD = 0.95   # MiniLM cosine; "above" means strictly >

# Provisional labels from where a question came from. They are NOT
# model-verified and NOT human-verified (decision D6). Cross queries
# and risk items have no prior: they carry drafted, approved labels.
SOURCE_PRIORS = {
    "arc_easy": ("simple", "no"),
    "squad": ("simple", "yes"),
    "gsm8k": ("multi", "no"),
    "handbook_simple": ("simple", "yes"),
    "handbook_multi": ("multi", "yes"),
}


def required_review_status(source: str, split: str) -> Optional[str]:
    """The only review_status a split item may carry. Public dataset rows
    are "public_dataset" in train and tune; in calib the author approved
    them. Everything written for this project must be approved. None
    means the source is unknown and nothing is acceptable."""
    if source in PUBLIC_SOURCES:
        return "approved" if split == "calib" else "public_dataset"
    return "approved" if source in AUTHORED_SOURCES else None


LABEL_REASONING = ("simple", "multi")
LABEL_RETRIEVAL = ("no", "yes")
LABEL_SOURCE_PREFIXES = ("source_prior", "claude_draft_approved",
                         "llm:", "human_audit")

# Model-assisted labelling is OFF. It also needs the live-call
# safeguards above, so it is double-locked. Only the author may flip it.
MODEL_LABELLING_ENABLED = False
LABELLING_MODEL_KEY = "large"   # [TO VERIFY] spec 7.4 model choice
LABEL_BATCH_SIZE = 20
AUDIT_SIZE = 60                 # 15 per (reasoning, retrieval) cell

# Knowledge base (spec 8.2).
KB_COLLECTION = "neuroroute_kb"
KB_DISTANCE = "cosine"
KB_CHUNK_WORDS = 150
KB_OVERLAP_WORDS = 30
KB_EMBED_DIM = 384
# Spec 8.2 model. Apache-2.0, checked on the official repository on
# 2026-12-03. It is never downloaded by this code; the loader refuses to
# go online and loads only this exact revision.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_MODEL_LICENSE = "Apache-2.0"
HANDBOOK_VERSION = "4.5"                 # printed on every handbook page

# Evidence (NLI) model, spec 6.2 (Apache-2.0). Used only when the app is
# started with --nli. It is loaded from this exact snapshot already in
# models/ and is never downloaded.
NLI_MODEL_NAME = "cross-encoder/nli-deberta-v3-small"
NLI_MODEL_REVISION = "fa2804872c3b4bd748f38c0185cc85775361e735"


# -------------------------------------------------------------------
# 6. Shared data shapes (spec section 10.2)
# -------------------------------------------------------------------
@dataclass
class Query:
    id: str
    text: str
    image_path: Optional[str] = None
    audio_path: Optional[str] = None
    profile: str = DEFAULT_PROFILE
    group: Optional[str] = None


@dataclass
class RouterDecision:
    modality: str
    reasoning: str
    reasoning_p: Optional[float]  # None: no classifier
    retrieval: str
    retrieval_p: Optional[float]  # None: no classifier
    risk: str
    risk_category: Optional[str]
    risk_layer: Optional[str]
    s_pos: float
    s_neg: float
    numeric_cue: bool
    extracted_text: Optional[str] = None


@dataclass(frozen=True)
class GraphNode:
    """One node of a composed graph. needs = the ids that must finish
    first. One node per kind, so the id is the kind."""
    id: str
    kind: str
    needs: tuple = ()


@dataclass
class Graph:
    name: str
    steps: list[str]
    top_k: int
    max_escalations: int
    max_calls: int
    max_seconds: float
    table_version: str = "hand_written"
    # "preset" = built by router.compose from GRAPH_STEPS (no nodes).
    # "dynamic" = built by router.compose_dynamic from the nodes below;
    # steps is then the nodes in execution order.
    composition: str = "preset"
    nodes: list[GraphNode] = field(default_factory=list)


@dataclass
class Step:
    node: str
    model: Optional[str] = None
    prompt_version: Optional[str] = None
    cached: bool = False
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_thinking: int = 0
    ms: float = 0.0
    shadow_usd: float = 0.0
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class CheckResult:
    name: str
    status: str  # "pass" | "fail" | "n/a"
    reason: Optional[str] = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class Reliability:
    group: str
    k: int
    n: int
    rate: Optional[float] = None
    wilson_lo: Optional[float] = None
    wilson_hi: Optional[float] = None
    sufficient: bool = False


@dataclass
class CallLog:
    request_id: str
    model: str
    prompt_hash: str
    cached: bool
    tokens_in: int
    tokens_out: int
    tokens_thinking: int
    ms: float
    shadow_usd: float
    error: Optional[str] = None
    timestamp: float = 0.0


# What happened to one node of the graph in one attempt. "skipped" means
# it was not needed or not applicable (a check with nothing to check, a
# verifier after a failed check); "not_reached" means the request ended
# first.
NODE_OK, NODE_FAILED = "succeeded", "failed"
NODE_SKIPPED, NODE_NOT_REACHED = "skipped", "not_reached"
NODE_STATUSES = (NODE_OK, NODE_FAILED, NODE_SKIPPED, NODE_NOT_REACHED)

# WHY a node did not succeed, or why a request was cut short. A node status
# of "failed" alone does not say which of these it was.
KIND_CHECK_FAILED = "check_failed"   # a check ran and the answer failed it
KIND_LIMIT = "limit"                 # a time, step or call limit stopped it
KIND_BLOCKED = "blocked"             # a safeguard refused the model call
KIND_ERROR = "error"                 # something broke or was unavailable
FAILURE_KINDS = (KIND_CHECK_FAILED, KIND_LIMIT, KIND_BLOCKED, KIND_ERROR)

# Version of the stored trace. 1 = rows saved before the field existed.
# 2 added schema_version, started_at, events and failure kinds.
# 3 added diagnostics (code version, knowledge base, failed model calls).
TRACE_SCHEMA_VERSION = 3

# The optional execution observer (executor.EventSink). The queue is bounded:
# a full queue drops the newest event and counts it, it never blocks the
# executor. The flush limit bounds how long a finished request waits for a
# slow observer.
OBSERVER_QUEUE_MAX = 256
OBSERVER_FLUSH_SECONDS = 2.0

# The streaming endpoint (POST /api/query/stream). Its outgoing queue holds at
# most STREAM_EVENT_MAX events; a full queue drops the newest event and counts
# it. STREAM_RESERVED more slots are kept free for the closing frames, so the
# worker never waits on a slow or vanished browser.
STREAM_EVENT_MAX = 200
STREAM_RESERVED = 4
STREAM_HEARTBEAT_SECONDS = 10.0



@dataclass
class NodeRun:
    """One record per node per attempt. Summaries hold sizes, counts and
    codes, never the question, the answer or passage text."""
    node: str                      # id; equal to kind
    kind: str
    status: str                    # one of NODE_STATUSES
    attempt: int = 0               # 1 = first answer; 0 = never ran
    escalation: int = 0            # escalations used when it ran
    started_ms: float = 0.0        # from the start of execution
    ms: float = 0.0
    needs: list = field(default_factory=list)
    planned: bool = True           # in the composed graph; False = added
    input: dict = field(default_factory=dict)
    output: dict = field(default_factory=dict)
    error: Optional[str] = None
    reason: Optional[str] = None   # why skipped or not reached
    # What did the work, for timing evidence: one of TIMING_SOURCES.
    # "unknown" (also for records made before this field existed) never
    # counts as real.
    source: str = "unknown"
    # One of FAILURE_KINDS when status is "failed"; None otherwise (and
    # for records made before this field existed).
    failure_kind: Optional[str] = None


@dataclass
class Trace:
    request_id: str
    query: Any
    decision: Any = None
    graph: Any = None
    steps: list[Any] = field(default_factory=list)
    checks: dict[str, Any] = field(default_factory=dict)
    reliability: Any = None
    bar: Optional[float] = None
    escalations: list[dict[str, Any]] = field(default_factory=list)
    status: Optional[str] = None
    high_risk_outcome: Optional[str] = None
    answer: Optional[str] = None
    statement: Optional[str] = None
    totals: dict[str, Any] = field(default_factory=dict)
    node_runs: list[Any] = field(default_factory=list)
    schema_version: int = TRACE_SCHEMA_VERSION
    started_at: Optional[str] = None     # UTC, ISO 8601; None if unknown
    # The execution events in order (see executor.EVENT_FIELDS): codes,
    # ids and counts only, never question, answer or passage text.
    events: list[Any] = field(default_factory=list)
    # For investigating a request later (README, "Trace diagnostics").
    # A missing key means unknown, never "nothing happened".
    diagnostics: dict[str, Any] = field(default_factory=dict)
    # The answer before the first escalation (spec 12.2 rescue rate and
    # 12.3 escalation case). Set only when an escalation happened.
    first_answer: Optional[str] = None


@dataclass
class BenchmarkRow:
    query_id: str
    pipeline: str
    group: str
    answer: Optional[str]
    correct: Optional[bool]
    status: str
    graph: str
    api_calls: int
    cached_calls: int
    ms_total: float
    ms_local: float
    shadow_usd: float
    commit: str
    high_risk_outcome: Optional[str]
