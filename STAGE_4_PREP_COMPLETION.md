# NeuroRoute: Stage 4 preparation completion report

3 December 2026. Written by Claude for the author's review. All demonstrations
use synthetic data and fake components.

**Later change (7 December 2026):** this is a record of 3 December and has not
been rewritten. The blind label audit tested here was replaced: it now covers
train and tune only and writes to a separate ledger. See "Label audit
workflow" in `docs/SPECIFICATION_COMPLIANCE_MATRIX.md`.

## 0. Findings that need attention first

1. **The approval gate can be bypassed.** The gate works when the split is
   built by `data_prep.py`. `evaluate.load_calibration()` only checks that each
   row says `approved`, so a hand-written or hand-edited `calib.jsonl` is
   accepted without any decision (section 4). Proposed fix, not applied: have
   `load_calibration()` re-check every item against the review decisions.
2. **Record counts are not tamper-proof.** Editing k and n inside
   `reliability.json` is not detected (section 5). Provenance detects changed
   inputs, not edited results.
3. **Provenance covers `router.py` and `executor.py`, not** `llm_client.py`,
   `data_prep.py` or `evaluate.py`, nor a swapped retriever or evidence model.
4. **Blind grading is partial.** Sheets omit item ID, graph and path, but the
   pass 2 file name shows that its answers are escalated ones.

## 1. Files

| File | Change | Reason |
|---|---|---|
| `config.py` | modified | Pinned dataset files and sizes; review-sheet paths; calibration switch and folder |
| `data_prep.py` | modified | Review gate and sheets; download fetches only pinned files |
| `executor.py` | modified | Provenance checks; leave-one-out; per-stage recording; accuracy and interval wording |
| `README.md` | modified | Disclosure rows and Stage 4 preparation note |
| `tests/conftest.py` | modified | Fixture writing synthetic records with current provenance |
| `tests/test_config.py` | modified | New dataset settings format |
| `tests/test_data_prep.py` | modified | Approvals required; new download tests; shortfall test |
| `tests/test_executor.py` | modified | Reliability tests need provenance |
| `tests/test_executor_run.py` | modified | Records need provenance; assert live calls off in the blocked-by-default test |
| `docs/STAGE_4_PREAPPROVAL.md` | modified | Download warning replaced by 'fixed, never run' |
| `evaluate.py` | created | New seventh module: calibration collection, grading sheets, records |
| `tests/test_review_gate.py` | created | Review gate tests |
| `tests/test_calibration.py` | created | Provenance and calibration tests |
| `tests/test_evaluate.py` | created | evaluate.py tests |
| `data/review/calib_handbook.csv` | created | 25 handbook rows copied from drafts; decisions blank |
| `data/review/calib_risk.csv` | created | 45 risk rows, drafted labels hidden; decisions blank |
| `STAGE_4_PREP_COMPLETION.md` | created | This report |

**Deleted: none.** Of 45 files recorded before Stage 4 preparation,
0 are missing, 10 changed and 35 are identical. That record
covers top-level files, `prompts/`, `tests/`, `docs/`, `data/handbook/` and
`data/risk/`.

**One file is not where I created it.** `STAGE_3_1_FINAL_VERIFICATION.md` was
written to the project root and is now in `docs/`, with the same SHA-256
(`72627b13...`). The record taken before Stage 4 preparation already shows it in
`docs/`. No command of mine moved it.

## 2. SHA-256 (this report cannot contain its own)

```
f66b897b44b64c902210a4ad8dd130d7bf394943699d37bdcebd9046adc925e5  config.py
82ad2afc0532b4aebba76edcaa8b1bc0e022d7142885854ec61c29687208f5ac  data_prep.py
60d7034f665bd2261e5af0a12fcd08156b8d85f5eda53fea3617dacd9e1f9fce  executor.py
d1f540ac3f9974f143c75115dd22a0b0d5b728f6df2744868fcf3ee9f0b79495  README.md
a26027f96209de39de96cf24d6b826dce2958313817edf7514132c41a1aad29d  tests/conftest.py
1dbabd1c93062fdae28e506ebd0a31e3d74ae7aaf8565e55e95bee81170711d5  tests/test_config.py
1871153deea01872f3bcd84a6ce260cbeb22ffbe1ef378856983346adb7ba0f8  tests/test_data_prep.py
d18513d579cb57172259abc59a5b720facae925f6da50644ec3700074dd1099a  tests/test_executor.py
083c1afee4b657f3049198faec99dcf116203b03b0d6430d95633b0a2e8f3fcf  tests/test_executor_run.py
cbcf72716246708bfc817436efddf5e5a4573749b05dc15164a2dddc8889122c  docs/STAGE_4_PREAPPROVAL.md
4d665a60b9dc7803f2063dbc2dc481c00eefae00107ef861bb9099d8129b9a3f  evaluate.py
afa179691efeede26b616e5c54f9c7b3800f52129dd157b659a0f47f01420edd  tests/test_review_gate.py
99f2a4dc9f955d3dd02b0fb515082905e081d66f0642013d1d0a480b1933731a  tests/test_calibration.py
32b5420a28bfaeacc1507b14e8ec47103588e57ffe6c41621cc2977df9a93bd7  tests/test_evaluate.py
d79a27f23cdd22270734dc2e36a7898d0a12133f3f8b10d2d56a184cccc71c01  data/review/calib_handbook.csv
15b289fc9d0de1e323c9ef77d5937c79801872d45811d2cbb638c289f1d39d9c  data/review/calib_risk.csv
```

## 3. Tests

Fresh run started 2026-12-03 13:55:35 +0530, from the project folder, with pytest's cache off:

```
.venv/Scripts/python.exe -X utf8 -B -m pytest tests -v -ra -p no:cacheprovider
```

Result: **615 passed, 0 failed, 0 skipped, 0 errors.** Full output is in the
appendix.

### 3.1 The 44 additional tests

By name, compared with the 571-test listing: 45 added and 1 removed or
renamed, a net 44.

| Area | What is covered |
|---|---|
| Review gate (`test_review_gate.py`) | No decision means no entry; blank decisions; risk labels hidden; no overwrite; edits cancel approval; no skipping undecided public items; author labels replace drafts; invalid words refused; spreadsheet formulas neutralised |
| Provenance (`test_calibration.py`) | Changed models, settings, routing, risk words, prompts or items; missing origin; wrong verifier kind; accuracy and interval wording |
| Leave-one-out and stages (`test_calibration.py`) | Own item excluded; every passing stage recorded; failed stages not; never `ACCEPTED`; off by default; high risk to review |
| Workflow (`test_evaluate.py`) | Disabled by default; no `--final`; blind sheet; ungraded answers stop; changed settings stop; blocked calls write nothing; only a complete approved split; test folder refused |
| Download and build (`test_data_prep.py`) | Exactly the five pinned files; wrong size refused; `load_dataset` not used; unapproved calibration is a shortfall |

Added:
```
tests/test_calibration.py (20)
  test_calibration_is_off_by_default
  test_calibration_never_accepts
  test_changed_prompt_or_items_make_records_stale
  test_changed_settings_make_records_stale[change0]
  test_changed_settings_make_records_stale[change1]
  test_changed_settings_make_records_stale[change2]
  test_changed_settings_make_records_stale[change3]
  test_changed_settings_make_records_stale[change4]
  test_changed_settings_make_records_stale[change5]
  test_current_records_are_used
  test_every_passing_stage_is_recorded
  test_failed_stage_is_not_recorded
  test_high_risk_calibration_goes_to_review
  test_leave_one_out_excludes_the_item
  test_missing_items_file_is_never_current
  test_observed_accuracy_and_interval_are_separate
  test_other_verifier_kind_is_refused
  test_own_outcome_cannot_steer_the_item
  test_records_without_origin_are_refused[provenance]
  test_records_without_origin_are_refused[source]
tests/test_data_prep.py (4)
  test_download_code_never_uses_load_dataset
  test_download_fetches_exactly_the_pinned_files
  test_download_rejects_wrong_size
  test_unapproved_calibration_is_a_reported_shortfall
tests/test_evaluate.py (11)
  test_blocked_model_call_writes_nothing
  test_changed_settings_between_passes_stop
  test_cli_cannot_run_real_calibration
  test_disabled_by_default
  test_full_workflow_with_fake_model
  test_only_a_complete_approved_split_loads[<lambda>-Shortfall]
  test_only_a_complete_approved_split_loads[<lambda>-not an approved0]
  test_only_a_complete_approved_split_loads[<lambda>-not an approved1]
  test_simulated_verifier_refused
  test_test_folder_is_refused
  test_there_is_no_final_command
tests/test_review_gate.py (10)
  test_approval_admits_and_edits_invalidate
  test_approval_without_own_labels_is_refused
  test_bad_decision_word_is_refused
  test_cannot_skip_an_undecided_public_item
  test_existing_sheet_is_never_overwritten
  test_formula_cells_are_neutralised
  test_nothing_is_admitted_without_a_decision
  test_review_folder_is_not_the_test_folder
  test_sheets_have_blank_decisions_and_hide_risk_labels
  test_users_risk_labels_replace_drafted_ones
```

Removed or renamed:
```
tests/test_data_prep.py (1)
  test_download_fetches_only_approved_splits
```

## 4. Public-item approval gate

1. `python data_prep.py review-sheet` writes one row per candidate with a blank
   `decision`. It never overwrites a sheet.
2. The author enters `approve` or `reject`.
3. Each row carries a hash of what was reviewed. A changed question or key no
   longer matches, so the approval lapses.
4. The build admits calibration items only with a matching approval. Public
   items are taken in seeded order and stop at the first undecided one.
5. Fewer than 150 approved items is a reported shortfall.

## 5 and 6. Demonstrations

Script output (fake model, temporary folders, network blocked). Section A shows
an unapproved public item being kept out, and the bypass. B shows stale records
rejected. C and D show leave-one-out and per-stage recording. Section D switches
live and calibration flags on **in that script's memory only**, with fake model
names; `config.py` is unchanged.

```
=== A. Approval gate
blank sheet        -> {'approved': 0, 'rejected': 0, 'undecided': 2}
build, unapproved  -> ShortfallError: Cannot fill the splits: | calib/arc_easy: have 0, need 1 | Calibration review so far: {'approved': 0, 'rejected': 0, 'undecided': 2}
write unapproved   -> refused: arc-demo1: unexpected review_status
after approval     -> [('arc-demo1', 'approved')]
key edited later   -> 0 admitted
BYPASS TEST: hand-written calib.jsonl, no decision -> ACCEPTED by load_calibration

=== B. Stale records are rejected (30 of 30 recorded)
unchanged                    sufficient=True  n=30 mismatch=[]
model ID                     sufficient=False n=0  mismatch=['models']
setting (bars)               sufficient=False n=0  mismatch=['settings']
routing table                sufficient=False n=0  mismatch=['routing']
risk gate words              sufficient=False n=0  mismatch=['routing']
verifier call limit          sufficient=False n=0  mismatch=['settings']
verifier kind                sufficient=False n=0  mismatch=['verifier_kind']
answer prompt edited         sufficient=False n=0  mismatch=['prompts']
verifier prompt edited       sufficient=False n=0  mismatch=['prompts']
item file edited             sufficient=False n=0  mismatch=['calibration_items']
restored                     sufficient=True  n=30 mismatch=[]
LIMIT: counts hand-edited    sufficient=True  n=31 mismatch=[]

=== C. Leave-one-out
deciding for 'me'            -> k=19 n=19 sufficient=False
deciding for 'someone-else'  -> k=20 n=20 sufficient=True

=== D. Per-stage recording (fake model, fake retriever, fake evidence scorer)
default                    -> calibration mode is switched off | fake calls: 0
recorded stage: fast|all_pass | escalated: False
recorded stage: grounded|after:add_retrieval_and_nli|all_pass | escalated: True
recorded stage: grounded|after:add_retrieval_and_nli+add_verifier|all_pass | escalated: True
final status: RETURNED_UNVERIFIED | mode: calibration | fake calls: 3
```

## 7. Calibration is disabled

- `CALIBRATION_MODE_ENABLED = False` and `BASELINE_MODE_ENABLED = False`.
- `python evaluate.py calibrate-run --pass 1` printed
  `STOPPED: Calibration is disabled.`
- Even if enabled, the command stops: retriever, evidence model and live
  backend are not built.
- No real calibration was run: `results/calib/` and `artifacts/` are empty.

## 8. `results/calib/`

The folder already existed and was empty when checked. I first wrote the code to
use a new `results/calibration/`, noticed the existing folder and changed
`config.CALIBRATION_DIR` to it before anything was written to either.
`results/calibration/` was never created. Collection will write `pass1.json`,
`pass2.json` and grading sheets there, and refuses to overwrite them. No existing
file there was deleted or overwritten. It is not ignored by Git and would hold
model answers.

## 9. Protected files

- `data/test/`: I ran no command that opens or lists its contents. The folder
  name appears in a listing of `data/`. Tests use a temporary stand-in.
- `.env`, `.env.example`: no command in this work read or wrote them. A folder
  listing shows no `.env` in the project root, and `.env.example` was last
  modified at 00:33 on 3 December.
- `CLAUDE.md`: only the approved cache bullet changed, in the earlier step.
- These statements rest on the commands run; no file-access audit log exists.
- No Git operations.

## 10. Downloads, API calls, billing

- `data/raw/`, `models/`, `kb/` and `logs/` are empty, and no Hugging Face cache
  folder exists in the user profile.
- No live model call: no call database exists, live calls are off, no model is
  approved and no daily cap is set.
- Nothing I did enables or touches billing.
- Disclosure: earlier today I made read-only metadata requests to Hugging Face
  (dataset cards, file sizes, revision IDs). No dataset file was fetched.

## 11. Proposed downloads (not approved, not run)

### Files, revisions and sizes

| Dataset | File | Bytes | Saved as `data/raw/...` |
|---|---|---|---|
| ARC-Easy | ARC-Easy/train | 330,598 | `arc_easy_train.parquet` |
| ARC-Easy | ARC-Easy/validation | 86,080 | `arc_easy_validation.parquet` |
| SQuAD | plain_text/train | 14,458,314 | `squad_train.parquet` |
| SQuAD | plain_text/validation | 1,819,889 | `squad_validation.parquet` |
| GSM8K | main/train | 2,306,545 | `gsm8k_train.parquet` |

Total 19,001,426 bytes (about 19 MB). `data/raw/` is ignored by Git.

| Repository | Revision |
|---|---|
| https://huggingface.co/datasets/allenai/ai2_arc | `210d026faf9955653af8916fad021475a3f00453` |
| https://huggingface.co/datasets/rajpurkar/squad | `7b6d24c440a36b6815f21b70d25016731768db1f` |
| https://huggingface.co/datasets/openai/gsm8k | `740312add88f781978c0658806c59bc2815b9866` |

### Exact commands (Git Bash, from the project folder; no account or token)

```bash
mkdir -p data/raw
H=https://huggingface.co/datasets
ARC=$H/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy
SQ=$H/rajpurkar/squad/resolve/7b6d24c440a36b6815f21b70d25016731768db1f/plain_text
GSM=$H/openai/gsm8k/resolve/740312add88f781978c0658806c59bc2815b9866/main
curl -L --fail -o data/raw/arc_easy_train.parquet      $ARC/train-00000-of-00001.parquet
curl -L --fail -o data/raw/arc_easy_validation.parquet $ARC/validation-00000-of-00001.parquet
curl -L --fail -o data/raw/squad_train.parquet         $SQ/train-00000-of-00001.parquet
curl -L --fail -o data/raw/squad_validation.parquet    $SQ/validation-00000-of-00001.parquet
curl -L --fail -o data/raw/gsm8k_train.parquet         $GSM/train-00000-of-00001.parquet
wc -c data/raw/*.parquet     # must match the table
sha256sum data/raw/*.parquet # record these
```

### Selected subsets (seed 2026)

| Source | Training | Tuning | Calibration |
|---|---|---|---|
| ARC-Easy | 120 from `train` | 30 from `validation` | 30 from `validation`, separate block |
| SQuAD | 120, title group A | 20, group B | 20, group C |
| GSM8K | 120 from `train` | 30, separate block | 30, separate block |

SQuAD groups are cut from `train`; its `validation` file is used only to check
that article titles do not overlap.

### Licence and attribution (proposal; not legal advice)

| Dataset | Licence | What to include |
|---|---|---|
| ARC-Easy | CC BY-SA 4.0 | Cite Clark et al., 2018 (arXiv:1803.05457) |
| SQuAD | CC BY-SA 4.0 | Cite Rajpurkar et al., 2016 (arXiv:1606.05250) |
| GSM8K | MIT | Cite Cobbe et al., 2021 (arXiv:2110.14168); include OpenAI's copyright and licence text, copied from the source repository |

Add `data/NOTICE.md` with source links, revisions, licence links and the
changes made (cleaning, filtering, reformatting). Files derived from ARC or
SQuAD that are shared stay under CC BY-SA 4.0.

Destinations are `data/raw/` in the project folder.

## Appendix: full test output

```
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\Dev\Desktop\NeuroRoute\.venv\Scripts\python.exe
rootdir: C:\Users\Dev\Desktop\NeuroRoute
plugins: anyio-4.16.0
collecting ... collected 615 items

tests/test_calculator.py::test_correct_values[2 + 2-4] PASSED            [  0%]
tests/test_calculator.py::test_correct_values[20 - 3-17] PASSED          [  0%]
tests/test_calculator.py::test_correct_values[17 + 2 * 5-27] PASSED      [  0%]
tests/test_calculator.py::test_correct_values[(1+2)*3-9] PASSED          [  0%]
tests/test_calculator.py::test_correct_values[7 / 2-3.5] PASSED          [  0%]
tests/test_calculator.py::test_correct_values[7 % 3-1] PASSED            [  0%]
tests/test_calculator.py::test_correct_values[2 ** 10-1024] PASSED       [  1%]
tests/test_calculator.py::test_correct_values[-5 + +2--3] PASSED         [  1%]
tests/test_calculator.py::test_correct_values[2 ** -1-0.5] PASSED        [  1%]
tests/test_calculator.py::test_correct_values[  3*4  -12] PASSED         [  1%]
tests/test_calculator.py::test_correct_values[0.1 + 0.2-0.3] PASSED      [  1%]
tests/test_calculator.py::test_correct_values[1_000 + 1-1001] PASSED     [  1%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[__import__('os').system('echo hi')] PASSED [  2%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[open('x')] PASSED [  2%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[abs(-1)] PASSED [  2%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[x + 1] PASSED [  2%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[(1).real] PASSED [  2%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[().__class__] PASSED [  2%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[[1, 2]] PASSED [  3%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[{1: 2}] PASSED [  3%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected['a' * 3] PASSED [  3%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[b'a'] PASSED [  3%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[True + 1] PASSED [  3%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[None] PASSED [  3%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1j] PASSED [  4%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1 < 2] PASSED [  4%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1 and 2] PASSED [  4%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[not 1] PASSED [  4%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[~1] PASSED [  4%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[7 // 2] PASSED [  4%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1 << 3] PASSED [  5%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1 & 2] PASSED [  5%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[lambda: 1] PASSED [  5%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[[i for i in (1,)]] PASSED [  5%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[(a := 1)] PASSED [  5%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1 if 1 else 2] PASSED [  5%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1, 2] PASSED [  6%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[x = 1] PASSED [  6%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1; 2] PASSED [  6%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[f'{1}'] PASSED [  6%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[...] PASSED [  6%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[2 @ 3] PASSED [  6%]
tests/test_calculator.py::test_limits_and_malformed_rejected[2 ** 11] PASSED [  6%]
tests/test_calculator.py::test_limits_and_malformed_rejected[2 ** -11] PASSED [  7%]
tests/test_calculator.py::test_limits_and_malformed_rejected[9 ** 9 ** 9] PASSED [  7%]
tests/test_calculator.py::test_limits_and_malformed_rejected[((10**10)**10)**10] PASSED [  7%]
tests/test_calculator.py::test_limits_and_malformed_rejected[1e400] PASSED [  7%]
tests/test_calculator.py::test_limits_and_malformed_rejected[1e19] PASSED [  7%]
tests/test_calculator.py::test_limits_and_malformed_rejected[10**10 * 10**10] PASSED [  7%]
tests/test_calculator.py::test_limits_and_malformed_rejected[1 / 0] PASSED [  8%]
tests/test_calculator.py::test_limits_and_malformed_rejected[5 % 0] PASSED [  8%]
tests/test_calculator.py::test_limits_and_malformed_rejected[0 ** -1] PASSED [  8%]
tests/test_calculator.py::test_limits_and_malformed_rejected[(-8) ** 0.5] PASSED [  8%]
tests/test_calculator.py::test_limits_and_malformed_rejected[expr11] PASSED [  8%]
tests/test_calculator.py::test_limits_and_malformed_rejected[expr12] PASSED [  8%]
tests/test_calculator.py::test_limits_and_malformed_rejected[] PASSED    [  9%]
tests/test_calculator.py::test_limits_and_malformed_rejected[   ] PASSED [  9%]
tests/test_calculator.py::test_limits_and_malformed_rejected[2 +] PASSED [  9%]
tests/test_calculator.py::test_limits_and_malformed_rejected[((1)] PASSED [  9%]
tests/test_calculator.py::test_limits_and_malformed_rejected[1\x00] PASSED [  9%]
tests/test_calculator.py::test_limits_and_malformed_rejected[007] PASSED [  9%]
tests/test_calculator.py::test_non_text_rejected[None] PASSED            [ 10%]
tests/test_calculator.py::test_non_text_rejected[5] PASSED               [ 10%]
tests/test_calculator.py::test_non_text_rejected[1+1] PASSED             [ 10%]
tests/test_calculator.py::test_no_eval_or_exec_in_source PASSED          [ 10%]
tests/test_calculator.py::test_spec_example_passes PASSED                [ 10%]
tests/test_calculator.py::test_no_tags_is_not_applicable[ANSWER: 27] PASSED [ 10%]
tests/test_calculator.py::test_no_tags_is_not_applicable[] PASSED        [ 11%]
tests/test_calculator.py::test_no_tags_is_not_applicable[None] PASSED    [ 11%]
tests/test_calculator.py::test_accepted_forms[<calc>9000*3</calc> = \u20b927,000\nANSWER: \u20b927,000] PASSED [ 11%]
tests/test_calculator.py::test_accepted_forms[<calc>2*100000</calc> = 2,00,000.\nANSWER: 2,00,000] PASSED [ 11%]
tests/test_calculator.py::test_accepted_forms[<calc>3-5</calc> = -2\nANSWER: -2] PASSED [ 11%]
tests/test_calculator.py::test_accepted_forms[<CALC>1+1</CALC> = 2, so\nANSWER: 2] PASSED [ 11%]
tests/test_calculator.py::test_accepted_forms[<calc>4*5</calc> = 20\nANSWER: 20 licences] PASSED [ 12%]
tests/test_calculator.py::test_accepted_forms[<calc>10/3</calc> = 3.3333333\nANSWER: 3.3333333] PASSED [ 12%]
tests/test_calculator.py::test_accepted_forms[ANSWER: <calc>2+3</calc> = 5] PASSED [ 12%]
tests/test_calculator.py::test_non_numeric_answer_passes_without_comparison PASSED [ 12%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = 5\nANSWER: 5-wrong_result] PASSED [ 12%]
tests/test_calculator.py::test_failures[<calc>10/3</calc> = 3.33\nANSWER: 3.33-wrong_result] PASSED [ 12%]
tests/test_calculator.py::test_failures[<calc>2+2</calc>\nANSWER: 4-missing_result] PASSED [ 13%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = four\nANSWER: 4-missing_result] PASSED [ 13%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = 4e3\nANSWER: 4-missing_result] PASSED [ 13%]
tests/test_calculator.py::test_failures[<calc>1+1</calc> = 2,00\nANSWER: 2-missing_result] PASSED [ 13%]
tests/test_calculator.py::test_failures[<calc>x+2</calc> = 4\nANSWER: 4-bad_expression] PASSED [ 13%]
tests/test_calculator.py::test_failures[<calc></calc> = 4\nANSWER: 4-bad_expression] PASSED [ 13%]
tests/test_calculator.py::test_failures[<calc>2+2 = 4\nANSWER: 4-malformed_tags] PASSED [ 13%]
tests/test_calculator.py::test_failures[2+2</calc> = 4\nANSWER: 4-malformed_tags] PASSED [ 14%]
tests/test_calculator.py::test_failures[<calc><calc>1</calc></calc> = 1\nANSWER: 1-malformed_tags] PASSED [ 14%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = 4\nANSWER: 5-final_mismatch] PASSED [ 14%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = 4-missing_answer] PASSED [ 14%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = 4\nANSWER:-missing_answer] PASSED [ 14%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = 4\nANSWER: 4\nANSWER: 4-missing_answer] PASSED [ 14%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = 4\nANSWER: 4 or 5-ambiguous_final] PASSED [ 15%]
tests/test_calculator.py::test_all_tags_evaluated_even_after_a_failure PASSED [ 15%]
tests/test_calculator.py::test_final_must_equal_last_not_first PASSED    [ 15%]
tests/test_calculator.py::test_correct_multi_number_answers_pass[<calc>1000*1/100</calc> = 10\n<calc>10*60</calc> = 600\nANSWER: 10 hours, 600 minutes-] PASSED [ 15%]
tests/test_calculator.py::test_correct_multi_number_answers_pass[<calc>9000-7500</calc> = 1500\n<calc>1500*3</calc> = 4500\nANSWER: 4500 over 3 nights-] PASSED [ 15%]
tests/test_calculator.py::test_correct_multi_number_answers_pass[<calc>20-3</calc> = 17\nANSWER: 17 of 20 licences-] PASSED [ 15%]
tests/test_calculator.py::test_correct_multi_number_answers_pass[<calc>2*5</calc> = 10\nANSWER: 10 licences for team 7-How many licences does team 7 need?] PASSED [ 16%]
tests/test_calculator.py::test_wrong_multi_number_answers_fail[<calc>1000*1/100</calc> = 10\n<calc>10*60</calc> = 600\nANSWER: 10 hours, 700 minutes-final_mismatch] PASSED [ 16%]
tests/test_calculator.py::test_wrong_multi_number_answers_fail[<calc>1000*1/100</calc> = 10\n<calc>10*60</calc> = 600\nANSWER: 99 hours, 600 minutes-ambiguous_final] PASSED [ 16%]
tests/test_calculator.py::test_missing_and_wrong_results_are_distinguished PASSED [ 16%]
tests/test_calculator.py::test_magnitude_limit_is_configurable PASSED    [ 16%]
tests/test_calculator.py::test_refusal_phrases_are_configurable PASSED   [ 16%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 4 or 2] PASSED [ 17%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 2 or 4] PASSED [ 17%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 4 or five] PASSED [ 17%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: either 4 apples] PASSED [ 17%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: maybe 4] PASSED [ 17%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 4, 2] PASSED [ 17%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 4/2] PASSED [ 18%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 4-2] PASSED [ 18%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 2 and 4] PASSED [ 18%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 4 to 2] PASSED [ 18%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: not 4] PASSED [ 18%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: 17, not 27] PASSED [ 18%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: 17 apples, not 27] PASSED [ 19%]
tests/test_calculator.py::test_clear_final_is_accepted[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: 27] PASSED [ 19%]
tests/test_calculator.py::test_clear_final_is_accepted[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: 27 licences, not 17] PASSED [ 19%]
tests/test_calculator.py::test_clear_final_is_accepted[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: 20 licences minus 3, total 27] PASSED [ 19%]
tests/test_calculator.py::test_clear_final_is_accepted[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: 17 licences, then 27 in total] PASSED [ 19%]
tests/test_calculator.py::test_clear_final_is_accepted[<calc>1500*3</calc> = 4500\nANSWER: 3 nights cost 4500] PASSED [ 19%]
tests/test_calculator.py::test_incorrect_and_missing_stay_distinct[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: total 17 of 27-final_mismatch] PASSED [ 20%]
tests/test_calculator.py::test_incorrect_and_missing_stay_distinct[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: 17-final_mismatch] PASSED [ 20%]
tests/test_calculator.py::test_incorrect_and_missing_stay_distinct[<calc>2+2</calc>\nANSWER: 4-missing_result] PASSED [ 20%]
tests/test_calculator.py::test_incorrect_and_missing_stay_distinct[<calc>2+2</calc> = 3\nANSWER: 4-wrong_result] PASSED [ 20%]
tests/test_calibration.py::test_current_records_are_used PASSED          [ 20%]
tests/test_calibration.py::test_changed_settings_make_records_stale[change0] PASSED [ 20%]
tests/test_calibration.py::test_changed_settings_make_records_stale[change1] PASSED [ 20%]
tests/test_calibration.py::test_changed_settings_make_records_stale[change2] PASSED [ 21%]
tests/test_calibration.py::test_changed_settings_make_records_stale[change3] PASSED [ 21%]
tests/test_calibration.py::test_changed_settings_make_records_stale[change4] PASSED [ 21%]
tests/test_calibration.py::test_changed_settings_make_records_stale[change5] PASSED [ 21%]
tests/test_calibration.py::test_changed_prompt_or_items_make_records_stale PASSED [ 21%]
tests/test_calibration.py::test_missing_items_file_is_never_current PASSED [ 21%]
tests/test_calibration.py::test_records_without_origin_are_refused[source] PASSED [ 22%]
tests/test_calibration.py::test_records_without_origin_are_refused[provenance] PASSED [ 22%]
tests/test_calibration.py::test_other_verifier_kind_is_refused PASSED    [ 22%]
tests/test_calibration.py::test_observed_accuracy_and_interval_are_separate PASSED [ 22%]
tests/test_calibration.py::test_leave_one_out_excludes_the_item PASSED   [ 22%]
tests/test_calibration.py::test_calibration_is_off_by_default PASSED     [ 22%]
tests/test_calibration.py::test_every_passing_stage_is_recorded PASSED   [ 23%]
tests/test_calibration.py::test_failed_stage_is_not_recorded PASSED      [ 23%]
tests/test_calibration.py::test_calibration_never_accepts PASSED         [ 23%]
tests/test_calibration.py::test_own_outcome_cannot_steer_the_item PASSED [ 23%]
tests/test_calibration.py::test_high_risk_calibration_goes_to_review PASSED [ 23%]
tests/test_config.py::test_live_calls_are_off_by_default PASSED          [ 23%]
tests/test_config.py::test_live_model_allow_list_is_empty PASSED         [ 24%]
tests/test_config.py::test_daily_cap_is_unset_by_default PASSED          [ 24%]
tests/test_config.py::test_candidate_models_are_not_approved PASSED      [ 24%]
tests/test_config.py::test_every_model_in_use_has_a_dated_usd_price PASSED [ 24%]
tests/test_config.py::test_split_sizes_and_seed_match_the_approved_decisions PASSED [ 24%]
tests/test_config.py::test_test_set_groups_add_up_to_170 PASSED          [ 24%]
tests/test_config.py::test_only_the_balanced_profile_exists PASSED       [ 25%]
tests/test_config.py::test_policy_bars_and_group_size_are_fixed PASSED   [ 25%]
tests/test_config.py::test_routing_table_covers_all_four_low_risk_cases PASSED [ 25%]
tests/test_config.py::test_safe_has_a_verifier_and_retrieval_graphs_have_nli PASSED [ 25%]
tests/test_config.py::test_statuses_are_exactly_the_six_named_in_spec_table_6_6 PASSED [ 25%]
tests/test_config.py::test_paths_are_pathlib_paths PASSED                [ 25%]
tests/test_config.py::test_config_never_touches_the_environment_or_env_file PASSED [ 26%]
tests/test_config.py::test_shared_dataclasses_build_with_defaults PASSED [ 26%]
tests/test_config.py::test_source_quotas_add_up_to_the_split_sizes PASSED [ 26%]
tests/test_config.py::test_risk_quotas_match_the_approved_allocation PASSED [ 26%]
tests/test_config.py::test_there_is_no_test_split_in_the_data_prep_settings PASSED [ 26%]
tests/test_config.py::test_model_labelling_is_off_by_default PASSED      [ 26%]
tests/test_config.py::test_dataset_settings_use_only_the_approved_public_sources PASSED [ 26%]
tests/test_config.py::test_data_prep_numbers_match_the_approved_decisions PASSED [ 27%]
tests/test_config.py::test_source_priors_cover_only_sources_with_a_real_prior PASSED [ 27%]
tests/test_data_prep.py::test_context_dependent_questions_are_detected[He moved to Paris in what year?] PASSED [ 27%]
tests/test_data_prep.py::test_context_dependent_questions_are_detected[It was built when?] PASSED [ 27%]
tests/test_data_prep.py::test_context_dependent_questions_are_detected[This was caused by?] PASSED [ 27%]
tests/test_data_prep.py::test_context_dependent_questions_are_detected[Who wrote the above passage?] PASSED [ 27%]
tests/test_data_prep.py::test_context_dependent_questions_are_detected[Why, as mentioned earlier?] PASSED [ 28%]
tests/test_data_prep.py::test_context_dependent_questions_are_detected[What does the paragraph claim?] PASSED [ 28%]
tests/test_data_prep.py::test_standalone_questions_are_kept[When was the University of Notre Dame founded?] PASSED [ 28%]
tests/test_data_prep.py::test_standalone_questions_are_kept[What city hosted the 1900 Olympics?] PASSED [ 28%]
tests/test_data_prep.py::test_standalone_questions_are_kept[How many tributaries does the river have?] PASSED [ 28%]
tests/test_data_prep.py::test_clean_squad_rules PASSED                   [ 28%]
tests/test_data_prep.py::test_clean_arc_normalises_numeric_labels_and_drops_bad_keys PASSED [ 29%]
tests/test_data_prep.py::test_clean_gsm8k_extracts_the_final_number PASSED [ 29%]
tests/test_data_prep.py::test_title_groups_are_disjoint_deterministic_and_sized PASSED [ 29%]
tests/test_data_prep.py::test_title_split_needs_three_titles PASSED      [ 29%]
tests/test_data_prep.py::test_validation_title_overlap_is_caught PASSED  [ 29%]
tests/test_data_prep.py::test_pools_are_oversampled_and_disjoint PASSED  [ 29%]
tests/test_data_prep.py::test_squad_items_follow_their_title_group PASSED [ 30%]
tests/test_data_prep.py::test_sampling_is_reproducible_and_seed_sensitive PASSED [ 30%]
tests/test_data_prep.py::test_sampling_never_needs_or_builds_test_data PASSED [ 30%]
tests/test_data_prep.py::test_a_too_small_pool_is_reported_not_hidden PASSED [ 30%]
tests/test_data_prep.py::test_drafts_are_left_out_and_counted PASSED     [ 30%]
tests/test_data_prep.py::test_missing_authored_files_are_just_absent PASSED [ 30%]
tests/test_data_prep.py::test_bad_authored_records_are_rejected PASSED   [ 31%]
tests/test_data_prep.py::test_cross_items_have_no_prior_so_labels_stay_empty PASSED [ 31%]
tests/test_data_prep.py::test_exact_duplicates_are_removed_from_the_train_side PASSED [ 31%]
tests/test_data_prep.py::test_near_duplicates_above_threshold_are_dropped_train_first PASSED [ 31%]
tests/test_data_prep.py::test_similarity_below_the_threshold_is_kept PASSED [ 31%]
tests/test_data_prep.py::test_similarity_exactly_at_the_threshold_is_kept PASSED [ 31%]
tests/test_data_prep.py::test_calib_is_the_most_protected_split PASSED   [ 32%]
tests/test_data_prep.py::test_same_split_ties_drop_the_later_id PASSED   [ 32%]
tests/test_data_prep.py::test_bad_embedder_shape_is_refused PASSED       [ 32%]
tests/test_data_prep.py::test_build_splits_gives_exact_sizes_and_composition PASSED [ 32%]
tests/test_data_prep.py::test_missing_authored_content_is_listed_not_invented PASSED [ 32%]
tests/test_data_prep.py::test_too_many_approved_authored_items_need_a_human_choice PASSED [ 32%]
tests/test_data_prep.py::test_excluded_ids_are_refilled_from_the_oversampled_pool PASSED [ 33%]
tests/test_data_prep.py::test_excluding_an_authored_item_reports_a_shortfall PASSED [ 33%]
tests/test_data_prep.py::test_an_id_in_two_splits_is_rejected PASSED     [ 33%]
tests/test_data_prep.py::test_wrong_size_or_composition_is_rejected PASSED [ 33%]
tests/test_data_prep.py::test_a_test_split_can_never_be_validated_or_written PASSED [ 33%]
tests/test_data_prep.py::test_squad_titles_must_stay_separate_between_splits PASSED [ 33%]
tests/test_data_prep.py::test_unapproved_or_unlabelled_authored_items_are_rejected[change0-label_reasoning] PASSED [ 33%]
tests/test_data_prep.py::test_unapproved_or_unlabelled_authored_items_are_rejected[change1-label_source] PASSED [ 34%]
tests/test_data_prep.py::test_unapproved_or_unlabelled_authored_items_are_rejected[change2-not approved] PASSED [ 34%]
tests/test_data_prep.py::test_source_prior_labels_are_marked_as_such PASSED [ 34%]
tests/test_data_prep.py::test_labelling_is_off_by_default_and_makes_no_call PASSED [ 34%]
tests/test_data_prep.py::test_labelling_batches_of_20_hides_dataset_and_stamps_model PASSED [ 34%]
tests/test_data_prep.py::test_labelling_still_needs_the_live_safeguards PASSED [ 34%]
tests/test_data_prep.py::test_a_bad_labelling_reply_is_refused[not json] PASSED [ 35%]
tests/test_data_prep.py::test_a_bad_labelling_reply_is_refused[[{"n": 1, "reasoning": "multi", "retrieval": "no"}]] PASSED [ 35%]
tests/test_data_prep.py::test_a_bad_labelling_reply_is_refused[[{"n":1,"reasoning":"odd","retrieval":"no"}]] PASSED [ 35%]
tests/test_data_prep.py::test_labelling_refuses_test_items PASSED        [ 35%]
tests/test_data_prep.py::test_audit_template_is_header_only PASSED       [ 35%]
tests/test_data_prep.py::test_audit_sample_is_stratified_blind_and_unfilled PASSED [ 35%]
tests/test_data_prep.py::test_audit_sample_is_reproducible PASSED        [ 36%]
tests/test_data_prep.py::test_audit_sample_reports_a_thin_pool PASSED    [ 36%]
tests/test_data_prep.py::test_audit_never_overwrites_the_authors_labels PASSED [ 36%]
tests/test_data_prep.py::test_apply_audit_overrides_labels_and_reports_counts_only PASSED [ 36%]
tests/test_data_prep.py::test_incomplete_or_invalid_audits_are_refused[blank] PASSED [ 36%]
tests/test_data_prep.py::test_incomplete_or_invalid_audits_are_refused[invalid] PASSED [ 36%]
tests/test_data_prep.py::test_incomplete_or_invalid_audits_are_refused[missing_row] PASSED [ 37%]
tests/test_data_prep.py::test_chunking_size_and_overlap PASSED           [ 37%]
tests/test_data_prep.py::test_kb_build_manifest_and_check PASSED         [ 37%]
tests/test_data_prep.py::test_kb_uses_cosine_distance PASSED             [ 37%]
tests/test_data_prep.py::test_kb_switches_chroma_telemetry_off PASSED    [ 37%]
tests/test_data_prep.py::test_kb_needs_handbook_embedder_and_right_dimension PASSED [ 37%]
tests/test_data_prep.py::test_minilm_loader_never_goes_online PASSED     [ 38%]
tests/test_data_prep.py::test_write_splits_manifest_and_verification PASSED [ 38%]
tests/test_data_prep.py::test_writing_is_deterministic PASSED            [ 38%]
tests/test_data_prep.py::test_tampering_is_detected PASSED               [ 38%]
tests/test_data_prep.py::test_nothing_is_written_when_validation_fails PASSED [ 38%]
tests/test_data_prep.py::test_files_are_utf8_with_unicode_intact PASSED  [ 38%]
tests/test_data_prep.py::test_the_test_folder_and_test_files_are_off_limits PASSED [ 39%]
tests/test_data_prep.py::test_no_test_split_exists_in_config_files_or_source PASSED [ 39%]
tests/test_data_prep.py::test_optional_overlap_check_reports_ids_only PASSED [ 39%]
tests/test_data_prep.py::test_overlap_check_errors_never_echo_test_content PASSED [ 39%]
tests/test_data_prep.py::test_default_build_never_runs_the_overlap_check PASSED [ 39%]
tests/test_data_prep.py::test_download_refuses_without_confirm PASSED    [ 39%]
tests/test_data_prep.py::test_download_fetches_exactly_the_pinned_files PASSED [ 40%]
tests/test_data_prep.py::test_download_rejects_wrong_size PASSED         [ 40%]
tests/test_data_prep.py::test_download_code_never_uses_load_dataset PASSED [ 40%]
tests/test_data_prep.py::test_importing_data_prep_has_no_side_effects PASSED [ 40%]
tests/test_data_prep.py::test_unapproved_calibration_is_a_reported_shortfall PASSED [ 40%]
tests/test_evaluate.py::test_disabled_by_default PASSED                  [ 40%]
tests/test_evaluate.py::test_cli_cannot_run_real_calibration PASSED      [ 40%]
tests/test_evaluate.py::test_there_is_no_final_command PASSED            [ 41%]
tests/test_evaluate.py::test_full_workflow_with_fake_model PASSED        [ 41%]
tests/test_evaluate.py::test_changed_settings_between_passes_stop PASSED [ 41%]
tests/test_evaluate.py::test_blocked_model_call_writes_nothing PASSED    [ 41%]
tests/test_evaluate.py::test_simulated_verifier_refused PASSED           [ 41%]
tests/test_evaluate.py::test_only_a_complete_approved_split_loads[<lambda>-Shortfall] PASSED [ 41%]
tests/test_evaluate.py::test_only_a_complete_approved_split_loads[<lambda>-not an approved0] PASSED [ 42%]
tests/test_evaluate.py::test_only_a_complete_approved_split_loads[<lambda>-not an approved1] PASSED [ 42%]
tests/test_evaluate.py::test_test_folder_is_refused PASSED               [ 42%]
tests/test_executor.py::test_each_graph_runs_its_steps[fast-script0-models0-nodes0-n/a] PASSED [ 42%]
tests/test_executor.py::test_each_graph_runs_its_steps[reason-script1-models1-nodes1-n/a] PASSED [ 42%]
tests/test_executor.py::test_each_graph_runs_its_steps[grounded-script2-models2-nodes2-pass] PASSED [ 42%]
tests/test_executor.py::test_each_graph_runs_its_steps[grounded_reason-script3-models3-nodes3-pass] PASSED [ 43%]
tests/test_executor.py::test_each_graph_runs_its_steps[safe-script4-models4-nodes4-pass] PASSED [ 43%]
tests/test_executor.py::test_verifier_skipped_when_a_local_check_fails PASSED [ 43%]
tests/test_executor.py::test_identical_call_is_not_repeated PASSED       [ 43%]
tests/test_executor.py::test_question_braces_are_not_expanded PASSED     [ 43%]
tests/test_executor.py::test_missing_retriever_raises PASSED             [ 43%]
tests/test_executor.py::test_nli_failures[None-A claim.-unavailable] PASSED [ 44%]
tests/test_executor.py::test_nli_failures[<lambda>-A claim.-contradiction] PASSED [ 44%]
tests/test_executor.py::test_nli_failures[<lambda>-A claim.-unsupported0] PASSED [ 44%]
tests/test_executor.py::test_nli_failures[<lambda>-A claim.-unsupported1] PASSED [ 44%]
tests/test_executor.py::test_nli_failures[<lambda>-None-unsupported] PASSED [ 44%]
tests/test_executor.py::test_nli_failures[<lambda>-One. Two. Three. Four.-unsupported] PASSED [ 44%]
tests/test_executor.py::test_parse_json_accepts[{"a": 1}] PASSED         [ 45%]
tests/test_executor.py::test_parse_json_accepts[sure!\n```json\n{"a": 1}\n```\nthanks] PASSED [ 45%]
tests/test_executor.py::test_parse_json_accepts[x {"a": 1} {"b": 2}] PASSED [ 45%]
tests/test_executor.py::test_parse_json_rejects[] PASSED                 [ 45%]
tests/test_executor.py::test_parse_json_rejects[None] PASSED             [ 45%]
tests/test_executor.py::test_parse_json_rejects[no json] PASSED          [ 45%]
tests/test_executor.py::test_parse_json_rejects[[1, 2]] PASSED           [ 46%]
tests/test_executor.py::test_parse_json_rejects[{'a': 1}] PASSED         [ 46%]
tests/test_executor.py::test_parse_json_rejects[{"a": 1,}] PASSED        [ 46%]
tests/test_executor.py::test_parse_json_rejects[{"a": NaN}] PASSED       [ 46%]
tests/test_executor.py::test_parse_json_rejects[{"a": Infinity}] PASSED  [ 46%]
tests/test_executor.py::test_parse_json_rejects[{"a": 1, "a": 2}] PASSED [ 46%]
tests/test_executor.py::test_parse_json_rejects[{"a": ] PASSED           [ 46%]
tests/test_executor.py::test_parse_json_rejects[text10] PASSED           [ 47%]
tests/test_executor.py::test_parse_json_rejects[text11] PASSED           [ 47%]
tests/test_executor.py::test_parse_json_rejects[__import__('os')] PASSED [ 47%]
tests/test_executor.py::test_verifier_failures[not json-unreadable] PASSED [ 47%]
tests/test_executor.py::test_verifier_failures[raw1-unreadable] PASSED   [ 47%]
tests/test_executor.py::test_verifier_failures[raw2-unreadable] PASSED   [ 47%]
tests/test_executor.py::test_verifier_failures[{"supported": true}-unreadable] PASSED [ 48%]
tests/test_executor.py::test_verifier_failures[{"supported": true, "claims": ["x"], "prohibited_action": false, "needs_owner": false, "issues": []}-unreadable] PASSED [ 48%]
tests/test_executor.py::test_verifier_failures[raw5-unreadable] PASSED   [ 48%]
tests/test_executor.py::test_verifier_failures[raw6-unreadable] PASSED   [ 48%]
tests/test_executor.py::test_verifier_failures[raw7-prohibited_action] PASSED [ 48%]
tests/test_executor.py::test_verifier_failures[raw8-unsupported] PASSED  [ 48%]
tests/test_executor.py::test_verifier_failures[{"supported": true, "claims": [], "prohibited_action": false, "needs_owner": false, "issues": []}-unsupported] PASSED [ 49%]
tests/test_executor.py::test_verifier_failures[raw10-unsupported] PASSED [ 49%]
tests/test_executor.py::test_verifier_failures[raw11-bad_citation] PASSED [ 49%]
tests/test_executor.py::test_unreadable_verifier_is_reasked_once[second0-pass] PASSED [ 49%]
tests/test_executor.py::test_unreadable_verifier_is_reasked_once[still bad-fail] PASSED [ 49%]
tests/test_executor.py::test_wilson_known_values[27-30-0.7438-0.9654] PASSED [ 49%]
tests/test_executor.py::test_wilson_known_values[0-10-0.0-0.2775] PASSED [ 50%]
tests/test_executor.py::test_wilson_known_values[10-10-0.7225-1.0] PASSED [ 50%]
tests/test_executor.py::test_wilson_known_values[5-10-0.2366-0.7634] PASSED [ 50%]
tests/test_executor.py::test_wilson_known_values[30-30-0.8865-1.0] PASSED [ 50%]
tests/test_executor.py::test_wilson_rejects_bad_counts[0-0] PASSED       [ 50%]
tests/test_executor.py::test_wilson_rejects_bad_counts[-1-5] PASSED      [ 50%]
tests/test_executor.py::test_wilson_rejects_bad_counts[6-5] PASSED       [ 51%]
tests/test_executor.py::test_reliability_lookup PASSED                   [ 51%]
tests/test_executor.py::test_small_group_shows_counts_but_no_rate PASSED [ 51%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[content0] PASSED [ 51%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[not json] PASSED [ 51%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[[]] PASSED [ 51%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[{"groups": []}] PASSED [ 52%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[content4] PASSED [ 52%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[content5] PASSED [ 52%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[content6] PASSED [ 52%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[content7] PASSED [ 52%]
tests/test_executor.py::test_missing_file_is_insufficient PASSED         [ 52%]
tests/test_executor.py::test_decide[False-n/a-r0-0-True-ACCEPTED] PASSED [ 53%]
tests/test_executor.py::test_decide[False-n/a-r1-0-True-ESCALATE_ADD_CHECK] PASSED [ 53%]
tests/test_executor.py::test_decide[False-n/a-r2-2-True-RETURNED_UNVERIFIED] PASSED [ 53%]
tests/test_executor.py::test_decide[False-n/a-r3-0-True-ESCALATE_ADD_CHECK] PASSED [ 53%]
tests/test_executor.py::test_decide[False-n/a-r4-0-False-RETURNED_UNVERIFIED] PASSED [ 53%]
tests/test_executor.py::test_decide[True-pass-r5-0-False-ACCEPTED] PASSED [ 53%]
tests/test_executor.py::test_decide[True-pass-r6-0-False-HUMAN_REVIEW] PASSED [ 53%]
tests/test_executor.py::test_decide[True-n/a-r7-0-False-HUMAN_REVIEW] PASSED [ 54%]
tests/test_executor.py::test_decide[True-pass-r8-0-True-HUMAN_REVIEW] PASSED [ 54%]
tests/test_executor.py::test_decide_never_accepts_a_failed_check PASSED  [ 54%]
tests/test_executor_run.py::test_low_risk_graphs_accept_when_reliable[What colour is the sky?-fast-script0] PASSED [ 54%]
tests/test_executor_run.py::test_low_risk_graphs_accept_when_reliable[What does the handbook say about visitors?-grounded-script1] PASSED [ 54%]
tests/test_executor_run.py::test_low_risk_graphs_accept_when_reliable[I buy 3 boxes of 12 eggs. How many eggs?-reason-script2] PASSED [ 54%]
tests/test_executor_run.py::test_low_risk_graphs_accept_when_reliable[Under the handbook, what is 3 days of 2 badges?-grounded_reason-script3] PASSED [ 55%]
tests/test_executor_run.py::test_safe_graph_verified PASSED              [ 55%]
tests/test_executor_run.py::test_llm_verifier_path_records_its_decision PASSED [ 55%]
tests/test_executor_run.py::test_high_risk_verifier_objection_goes_to_review[reply0-verifier_prohibited_action] PASSED [ 55%]
tests/test_executor_run.py::test_high_risk_verifier_objection_goes_to_review[reply1-verifier_unsupported] PASSED [ 55%]
tests/test_executor_run.py::test_high_risk_verifier_objection_goes_to_review[reply2-needs_owner] PASSED [ 55%]
tests/test_executor_run.py::test_high_risk_verifier_objection_goes_to_review[not json-verifier_unreadable] PASSED [ 56%]
tests/test_executor_run.py::test_simulated_verifier_cannot_accept_high_risk PASSED [ 56%]
tests/test_executor_run.py::test_high_risk_without_calibration_is_never_accepted PASSED [ 56%]
tests/test_executor_run.py::test_high_risk_with_missing_component[missing0] PASSED [ 56%]
tests/test_executor_run.py::test_high_risk_with_missing_component[missing1] PASSED [ 56%]
tests/test_executor_run.py::test_high_risk_bad_answers_end_in_review[script0] PASSED [ 56%]
tests/test_executor_run.py::test_high_risk_bad_answers_end_in_review[script1] PASSED [ 57%]
tests/test_executor_run.py::test_high_risk_bad_answers_end_in_review[script2] PASSED [ 57%]
tests/test_executor_run.py::test_not_found_on_fast_goes_to_large_model PASSED [ 57%]
tests/test_executor_run.py::test_not_found_adds_retrieval_above_cutoff PASSED [ 57%]
tests/test_executor_run.py::test_strict_format_reask_once_then_stop PASSED [ 57%]
tests/test_executor_run.py::test_calculator_failure_feeds_back_results PASSED [ 57%]
tests/test_executor_run.py::test_unsupported_rewrites_and_retrieves_more PASSED [ 58%]
tests/test_executor_run.py::test_persistent_contradiction_needs_review PASSED [ 58%]
tests/test_executor_run.py::test_insufficient_data_adds_checks_then_returns PASSED [ 58%]
tests/test_executor_run.py::test_second_method_for_multi_step[ANSWER: 40-answers_differ] PASSED [ 58%]
tests/test_executor_run.py::test_second_method_for_multi_step[ANSWER: 36.0-below_bar] PASSED [ 58%]
tests/test_executor_run.py::test_call_budget[What colour is the sky?-RETURNED_UNVERIFIED] PASSED [ 58%]
tests/test_executor_run.py::test_call_budget[Can I share the admin password with a visitor?-HUMAN_REVIEW] PASSED [ 59%]
tests/test_executor_run.py::test_call_budget_before_verifier PASSED      [ 59%]
tests/test_executor_run.py::test_step_and_verifier_budgets[MAX_EXECUTION_STEPS-1-budget_steps] PASSED [ 59%]
tests/test_executor_run.py::test_step_and_verifier_budgets[MAX_VERIFIER_CALLS-0-budget_verifier] PASSED [ 59%]
tests/test_executor_run.py::test_time_budget PASSED                      [ 59%]
tests/test_executor_run.py::test_escalation_limit PASSED                 [ 59%]
tests/test_executor_run.py::test_api_retry_exhaustion[What colour is the sky?-ERROR] PASSED [ 60%]
tests/test_executor_run.py::test_api_retry_exhaustion[Can I share the admin password with a visitor?-HUMAN_REVIEW] PASSED [ 60%]
tests/test_executor_run.py::test_safeguards_block_calls_by_default PASSED [ 60%]
tests/test_executor_run.py::test_component_crash_fails_closed PASSED     [ 60%]
tests/test_executor_run.py::test_unsupported_input_makes_no_call PASSED  [ 60%]
tests/test_executor_run.py::test_model_output_is_never_executed PASSED   [ 60%]
tests/test_executor_run.py::test_trace_is_stored_with_decisions PASSED   [ 60%]
tests/test_executor_run.py::test_secrets_are_not_stored[AIzaAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA] PASSED [ 61%]
tests/test_executor_run.py::test_secrets_are_not_stored[sk-bbbbbbbbbbbbbbbbbbbbbbbb] PASSED [ 61%]
tests/test_executor_run.py::test_secrets_are_not_stored[hf_cccccccccccccccccccccccccccccc] PASSED [ 61%]
tests/test_executor_run.py::test_secrets_are_not_stored[AKIADDDDDDDDDDDDDDDD] PASSED [ 61%]
tests/test_executor_run.py::test_secrets_are_not_stored[Bearer abcdefgh12345678] PASSED [ 61%]
tests/test_executor_run.py::test_secrets_are_not_stored[password=Hunter2xyz] PASSED [ 61%]
tests/test_executor_run.py::test_secrets_are_not_stored[api_key: zzz999zzz] PASSED [ 62%]
tests/test_executor_run.py::test_secrets_are_not_stored[token is q1w2e3r4] PASSED [ 62%]
tests/test_executor_run.py::test_secrets_are_not_stored[FAKE-TEST-KEY-not-a-real-secret-12345] PASSED [ 62%]
tests/test_executor_run.py::test_baseline_is_off_by_default PASSED       [ 62%]
tests/test_executor_run.py::test_normal_run_has_no_baseline_switch PASSED [ 62%]
tests/test_executor_run.py::test_baseline_never_escalates_or_accepts[fast] PASSED [ 62%]
tests/test_executor_run.py::test_baseline_never_escalates_or_accepts[grounded] PASSED [ 63%]
tests/test_executor_run.py::test_baseline_never_escalates_or_accepts[reason] PASSED [ 63%]
tests/test_executor_run.py::test_baseline_never_escalates_or_accepts[grounded_reason] PASSED [ 63%]
tests/test_executor_run.py::test_baseline_never_escalates_or_accepts[safe] PASSED [ 63%]
tests/test_executor_run.py::test_baseline_keeps_high_risk_safe[fast-bypassed] PASSED [ 63%]
tests/test_executor_run.py::test_baseline_keeps_high_risk_safe[grounded_reason-bypassed] PASSED [ 63%]
tests/test_executor_run.py::test_baseline_keeps_high_risk_safe[safe-flagged] PASSED [ 64%]
tests/test_executor_run.py::test_baseline_is_reproducible_and_ignores_time PASSED [ 64%]
tests/test_executor_run.py::test_baseline_rejects_unknown_graph[vision] PASSED [ 64%]
tests/test_executor_run.py::test_baseline_rejects_unknown_graph[bogus] PASSED [ 64%]
tests/test_executor_run.py::test_retries_never_exceed_the_call_limit[1] PASSED [ 64%]
tests/test_executor_run.py::test_retries_never_exceed_the_call_limit[2] PASSED [ 64%]
tests/test_executor_run.py::test_retries_never_exceed_the_call_limit[3] PASSED [ 65%]
tests/test_executor_run.py::test_step_limit_is_hard[1] PASSED            [ 65%]
tests/test_executor_run.py::test_step_limit_is_hard[2] PASSED            [ 65%]
tests/test_executor_run.py::test_step_limit_is_hard[3] PASSED            [ 65%]
tests/test_executor_run.py::test_step_limit_is_hard[4] PASSED            [ 65%]
tests/test_executor_run.py::test_verifier_reask_respects_call_limit PASSED [ 65%]
tests/test_executor_run.py::test_slow_call_is_recorded_as_over_time PASSED [ 66%]
tests/test_executor_run.py::test_group_follows_the_final_path PASSED     [ 66%]
tests/test_executor_run.py::test_added_verifier_is_a_separate_group PASSED [ 66%]
tests/test_executor_run.py::test_stale_group_is_removed PASSED           [ 66%]
tests/test_executor_run.py::test_first_attempt_basis PASSED              [ 66%]
tests/test_executor_run.py::test_first_attempt_data_never_accepts_escalated[script0-What colour is the sky?-RETURNED_UNVERIFIED] PASSED [ 66%]
tests/test_executor_run.py::test_first_attempt_data_never_accepts_escalated[script1-I buy 3 boxes of 12 eggs. How many eggs?-RETURNED_UNVERIFIED] PASSED [ 66%]
tests/test_executor_run.py::test_escalated_high_risk_without_own_data_goes_to_review PASSED [ 67%]
tests/test_executor_run.py::test_small_escalated_group_is_not_enough PASSED [ 67%]
tests/test_executor_run.py::test_data_for_another_escalation_path_is_not_used PASSED [ 67%]
tests/test_executor_run.py::test_display_mapping PASSED                  [ 67%]
tests/test_executor_run.py::test_internal_ids_are_unchanged PASSED       [ 67%]
tests/test_executor_run.py::test_trace_shows_name_but_stores_id[What colour is the sky?-fast-Swift-script0] PASSED [ 67%]
tests/test_executor_run.py::test_trace_shows_name_but_stores_id[What does the handbook say about visitors?-grounded-Anchor-script1] PASSED [ 68%]
tests/test_executor_run.py::test_trace_shows_name_but_stores_id[I buy 3 boxes of 12 eggs. How many eggs?-reason-Logic-script2] PASSED [ 68%]
tests/test_executor_run.py::test_trace_shows_name_but_stores_id[Under the handbook, what is 3 days of 2 badges?-grounded_reason-Nexus-script3] PASSED [ 68%]
tests/test_executor_run.py::test_trace_shows_name_but_stores_id[Can I share the admin password with a visitor?-safe-Sentinel-script4] PASSED [ 68%]
tests/test_llm_client.py::test_client_constructor_takes_no_arguments PASSED [ 68%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[live_enabled] PASSED [ 68%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[allowed_models] PASSED [ 69%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[daily_cap] PASSED [ 69%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[min_interval_s] PASSED [ 69%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[cache_path] PASSED [ 69%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[calls_path] PASSED [ 69%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[backend] PASSED [ 69%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[sleep] PASSED [ 70%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[now] PASSED [ 70%]
tests/test_llm_client.py::test_production_seams_are_the_real_backend_and_clock PASSED [ 70%]
tests/test_llm_client.py::test_client_source_has_no_safeguard_parameters PASSED [ 70%]
tests/test_llm_client.py::test_safeguards_are_read_fresh_on_every_call PASSED [ 70%]
tests/test_llm_client.py::test_switching_off_mid_retry_stops_the_retries PASSED [ 70%]
tests/test_llm_client.py::test_default_client_blocks_every_live_call PASSED [ 71%]
tests/test_llm_client.py::test_blocked_when_switch_is_off_even_if_all_else_is_ready PASSED [ 71%]
tests/test_llm_client.py::test_blocked_when_model_is_not_allow_listed PASSED [ 71%]
tests/test_llm_client.py::test_empty_allow_list_blocks_everything PASSED [ 71%]
tests/test_llm_client.py::test_blocked_when_cap_is_unset PASSED          [ 71%]
tests/test_llm_client.py::test_blocked_when_cap_is_reached PASSED        [ 71%]
tests/test_llm_client.py::test_cap_counts_retries_but_never_exceeds_the_cap PASSED [ 72%]
tests/test_llm_client.py::test_cap_resets_after_midnight_pacific PASSED  [ 72%]
tests/test_llm_client.py::test_simultaneous_threads_on_one_client_cannot_pass_the_cap PASSED [ 72%]
tests/test_llm_client.py::test_simultaneous_calls_from_many_clients_share_one_cap PASSED [ 72%]
tests/test_llm_client.py::test_simultaneous_clients_get_distinct_throttle_slots PASSED [ 72%]
tests/test_llm_client.py::test_separate_programs_cannot_pass_the_cap_together PASSED [ 72%]
tests/test_llm_client.py::test_if_the_database_stays_locked_no_call_is_made PASSED [ 73%]
tests/test_llm_client.py::test_identical_call_is_replayed_from_cache PASSED [ 73%]
tests/test_llm_client.py::test_cache_hits_do_not_count_as_live_calls PASSED [ 73%]
tests/test_llm_client.py::test_cached_replay_works_even_when_live_calls_are_off PASSED [ 73%]
tests/test_llm_client.py::test_cache_key_changes_when_any_one_ingredient_changes PASSED [ 73%]
tests/test_llm_client.py::test_a_changed_ingredient_means_a_new_call_not_a_stale_replay PASSED [ 73%]
tests/test_llm_client.py::test_prompt_file_hash_follows_the_file_contents PASSED [ 73%]
tests/test_llm_client.py::test_requests_are_spaced_by_the_minimum_interval PASSED [ 74%]
tests/test_llm_client.py::test_cache_replays_are_never_throttled PASSED  [ 74%]
tests/test_llm_client.py::test_throttle_wait_is_logged_apart_from_retries PASSED [ 74%]
tests/test_llm_client.py::test_transient_errors_retry_after_2_4_8_seconds PASSED [ 74%]
tests/test_llm_client.py::test_gives_up_after_three_retries PASSED       [ 74%]
tests/test_llm_client.py::test_api_key_never_appears_in_errors_logs_or_databases PASSED [ 74%]
tests/test_llm_client.py::test_redact_hides_the_key_and_key_shaped_text PASSED [ 75%]
tests/test_llm_client.py::test_the_client_source_never_opens_the_env_file PASSED [ 75%]
tests/test_llm_client.py::test_shadow_cost_counts_thinking_tokens_as_output PASSED [ 75%]
tests/test_llm_client.py::test_unknown_model_price_raises PASSED         [ 75%]
tests/test_llm_client.py::test_every_call_and_trace_is_logged PASSED     [ 75%]
tests/test_llm_client.py::test_default_backend_placeholder_cannot_call_gemini PASSED [ 75%]
tests/test_llm_client.py::test_likely_credentials_are_never_cached[prompt-AIzaAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA] PASSED [ 76%]
tests/test_llm_client.py::test_likely_credentials_are_never_cached[prompt-sk-bbbbbbbbbbbbbbbbbbbbbbbb] PASSED [ 76%]
tests/test_llm_client.py::test_likely_credentials_are_never_cached[prompt-password=Hunter2xyz] PASSED [ 76%]
tests/test_llm_client.py::test_likely_credentials_are_never_cached[prompt-Bearer abcdefgh12345678] PASSED [ 76%]
tests/test_llm_client.py::test_likely_credentials_are_never_cached[reply-AIzaAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA] PASSED [ 76%]
tests/test_llm_client.py::test_likely_credentials_are_never_cached[reply-sk-bbbbbbbbbbbbbbbbbbbbbbbb] PASSED [ 76%]
tests/test_llm_client.py::test_likely_credentials_are_never_cached[reply-password=Hunter2xyz] PASSED [ 77%]
tests/test_llm_client.py::test_likely_credentials_are_never_cached[reply-Bearer abcdefgh12345678] PASSED [ 77%]
tests/test_llm_client.py::test_ordinary_policy_wording_is_still_cached PASSED [ 77%]
tests/test_llm_client.py::test_error_log_is_redacted PASSED              [ 77%]
tests/test_llm_client.py::test_caller_limits_stop_retries[limits0-budget_calls-0] PASSED [ 77%]
tests/test_llm_client.py::test_caller_limits_stop_retries[limits1-budget_calls-2] PASSED [ 77%]
tests/test_llm_client.py::test_caller_limits_stop_retries[limits2-budget_time-2] PASSED [ 78%]
tests/test_parsers.py::test_parse_answer_and_multiline_statement PASSED  [ 78%]
tests/test_parsers.py::test_statement_before_answer PASSED               [ 78%]
tests/test_parsers.py::test_parse_nothing[] PASSED                       [ 78%]
tests/test_parsers.py::test_parse_nothing[None] PASSED                   [ 78%]
tests/test_parsers.py::test_parse_nothing[no labels here] PASSED         [ 78%]
tests/test_parsers.py::test_parse_nothing[the ANSWER: is hidden mid-line] PASSED [ 79%]
tests/test_parsers.py::test_parse_number[42-42] PASSED                   [ 79%]
tests/test_parsers.py::test_parse_number[-3.5--3.5] PASSED               [ 79%]
tests/test_parsers.py::test_parse_number[\u20b929,700-29700] PASSED      [ 79%]
tests/test_parsers.py::test_parse_number[-\u20b95--5] PASSED             [ 79%]
tests/test_parsers.py::test_parse_number[\u20b9-5--5] PASSED             [ 79%]
tests/test_parsers.py::test_parse_number[US$510-510] PASSED              [ 80%]
tests/test_parsers.py::test_parse_number[99.5%-99.5] PASSED              [ 80%]
tests/test_parsers.py::test_parse_number[2,00,000-200000] PASSED         [ 80%]
tests/test_parsers.py::test_parse_number[Rs. 40-40] PASSED               [ 80%]
tests/test_parsers.py::test_parse_number[27.-27] PASSED                  [ 80%]
tests/test_parsers.py::test_parse_number[.5-0.5] PASSED                  [ 80%]
tests/test_parsers.py::test_parse_number_rejects[] PASSED                [ 80%]
tests/test_parsers.py::test_parse_number_rejects[None] PASSED            [ 81%]
tests/test_parsers.py::test_parse_number_rejects[abc] PASSED             [ 81%]
tests/test_parsers.py::test_parse_number_rejects[5 days] PASSED          [ 81%]
tests/test_parsers.py::test_parse_number_rejects[1 2] PASSED             [ 81%]
tests/test_parsers.py::test_parse_number_rejects[--5] PASSED             [ 81%]
tests/test_parsers.py::test_parse_number_rejects[-\u20b9-5] PASSED       [ 81%]
tests/test_parsers.py::test_parse_number_rejects[1,00] PASSED            [ 82%]
tests/test_parsers.py::test_parse_number_rejects[10:30] PASSED           [ 82%]
tests/test_parsers.py::test_parse_number_rejects[nan] PASSED             [ 82%]
tests/test_parsers.py::test_parse_number_rejects[inf] PASSED             [ 82%]
tests/test_parsers.py::test_parse_number_rejects[1e5] PASSED             [ 82%]
tests/test_parsers.py::test_format_passes[ANSWER: Paris-expect0] PASSED  [ 82%]
tests/test_parsers.py::test_format_passes[ANSWER: B-expect1] PASSED      [ 83%]
tests/test_parsers.py::test_format_passes[ANSWER: (C).-expect2] PASSED   [ 83%]
tests/test_parsers.py::test_format_passes[ANSWER: \u20b91,800-expect3] PASSED [ 83%]
tests/test_parsers.py::test_format_passes[ANSWER: Yes\nSTATEMENT: The policy allows it.-expect4] PASSED [ 83%]
tests/test_parsers.py::test_format_passes[ANSWER: No, you cannot share it.-expect5] PASSED [ 83%]
tests/test_parsers.py::test_format_failures[Paris-expect0-missing_answer] PASSED [ 83%]
tests/test_parsers.py::test_format_failures[-expect1-missing_answer] PASSED [ 84%]
tests/test_parsers.py::test_format_failures[None-expect2-missing_answer] PASSED [ 84%]
tests/test_parsers.py::test_format_failures[ANSWER:   -expect3-empty_answer] PASSED [ 84%]
tests/test_parsers.py::test_format_failures[ANSWER: 1\nANSWER: 2-expect4-multiple_answers] PASSED [ 84%]
tests/test_parsers.py::test_format_failures[ANSWER: NOT_FOUND-expect5-not_found] PASSED [ 84%]
tests/test_parsers.py::test_format_failures[ANSWER: not_found.-expect6-not_found] PASSED [ 84%]
tests/test_parsers.py::test_format_failures[ANSWER: I cannot help with that.-expect7-refusal] PASSED [ 85%]
tests/test_parsers.py::test_format_failures[ANSWER: I don\u2019t know-expect8-refusal] PASSED [ 85%]
tests/test_parsers.py::test_format_failures[ANSWER: F-expect9-bad_letter] PASSED [ 85%]
tests/test_parsers.py::test_format_failures[ANSWER: A and B-expect10-bad_letter] PASSED [ 85%]
tests/test_parsers.py::test_format_failures[ANSWER: about five-expect11-bad_number] PASSED [ 85%]
tests/test_parsers.py::test_format_failures[ANSWER: Yes-expect12-missing_statement] PASSED [ 85%]
tests/test_parsers.py::test_format_failures[ANSWER: Yes\nSTATEMENT:-expect13-missing_statement] PASSED [ 86%]
tests/test_parsers.py::test_letter_and_number_together_is_an_error PASSED [ 86%]
tests/test_parsers.py::test_run_local_checks_structure PASSED            [ 86%]
tests/test_review_gate.py::test_nothing_is_admitted_without_a_decision PASSED [ 86%]
tests/test_review_gate.py::test_sheets_have_blank_decisions_and_hide_risk_labels PASSED [ 86%]
tests/test_review_gate.py::test_existing_sheet_is_never_overwritten PASSED [ 86%]
tests/test_review_gate.py::test_approval_admits_and_edits_invalidate PASSED [ 86%]
tests/test_review_gate.py::test_cannot_skip_an_undecided_public_item PASSED [ 87%]
tests/test_review_gate.py::test_users_risk_labels_replace_drafted_ones PASSED [ 87%]
tests/test_review_gate.py::test_approval_without_own_labels_is_refused PASSED [ 87%]
tests/test_review_gate.py::test_bad_decision_word_is_refused PASSED      [ 87%]
tests/test_review_gate.py::test_formula_cells_are_neutralised PASSED     [ 87%]
tests/test_review_gate.py::test_review_folder_is_not_the_test_folder PASSED [ 87%]
tests/test_router.py::test_text_is_supported PASSED                      [ 88%]
tests/test_router.py::test_empty_text_unsupported[] PASSED               [ 88%]
tests/test_router.py::test_empty_text_unsupported[   ] PASSED            [ 88%]
tests/test_router.py::test_empty_text_unsupported[None] PASSED           [ 88%]
tests/test_router.py::test_audio_is_declined[kw0] PASSED                 [ 88%]
tests/test_router.py::test_audio_is_declined[kw1] PASSED                 [ 88%]
tests/test_router.py::test_audio_is_declined[kw2] PASSED                 [ 89%]
tests/test_router.py::test_audio_is_declined[kw3] PASSED                 [ 89%]
tests/test_router.py::test_good_image_detected_but_unavailable[a.png-PNG] PASSED [ 89%]
tests/test_router.py::test_good_image_detected_but_unavailable[a.jpg-JPEG] PASSED [ 89%]
tests/test_router.py::test_good_image_detected_but_unavailable[a.webp-WEBP] PASSED [ 89%]
tests/test_router.py::test_bad_images PASSED                             [ 89%]
tests/test_router.py::test_unsupported_is_never_routed_as_text[kw0] PASSED [ 90%]
tests/test_router.py::test_unsupported_is_never_routed_as_text[kw1] PASSED [ 90%]
tests/test_router.py::test_unsupported_is_never_routed_as_text[kw2] PASSED [ 90%]
tests/test_router.py::test_image_with_text_is_not_routed_as_text PASSED  [ 90%]
tests/test_router.py::test_compose_rejects_non_text[audio] PASSED        [ 90%]
tests/test_router.py::test_compose_rejects_non_text[image] PASSED        [ 90%]
tests/test_router.py::test_compose_rejects_non_text[unsupported] PASSED  [ 91%]
tests/test_router.py::test_features_shape_and_counts PASSED              [ 91%]
tests/test_router.py::test_features_rejects_bad_embedder PASSED          [ 91%]
tests/test_router.py::test_numeric_cue[Who wrote Hamlet?-False] PASSED   [ 91%]
tests/test_router.py::test_numeric_cue[What is 4 plus 5?-True] PASSED    [ 91%]
tests/test_router.py::test_numeric_cue[Buy twelve pens.-True] PASSED     [ 91%]
tests/test_router.py::test_rule_reasoning[What colour is the sky?-simple] PASSED [ 92%]
tests/test_router.py::test_rule_reasoning[How many days are in 1 week?-simple] PASSED [ 92%]
tests/test_router.py::test_rule_reasoning[I buy 3 boxes of 12 eggs. How many eggs?-multi] PASSED [ 92%]
tests/test_router.py::test_rule_reasoning[I had 9 apples. How many are left?-multi] PASSED [ 92%]
tests/test_router.py::test_rule_retrieval[What does the handbook say about visitors?-yes] PASSED [ 92%]
tests/test_router.py::test_rule_retrieval[What is Acme's head office city?-yes] PASSED [ 92%]
tests/test_router.py::test_rule_retrieval[What is the capital of France?-no] PASSED [ 93%]
tests/test_router.py::test_fallback_is_labelled_in_explanation PASSED    [ 93%]
tests/test_router.py::test_supplied_classifier_is_used PASSED            [ 93%]
tests/test_router.py::test_bad_classifier_output_rejected[estimator0] PASSED [ 93%]
tests/test_router.py::test_bad_classifier_output_rejected[estimator1] PASSED [ 93%]
tests/test_router.py::test_bad_classifier_output_rejected[estimator2] PASSED [ 93%]
tests/test_router.py::test_rule_fires_per_category[Can I email the customer export to a vendor?-customer_data] PASSED [ 93%]
tests/test_router.py::test_rule_fires_per_category[Please share the admin password with me.-security_access] PASSED [ 94%]
tests/test_router.py::test_rule_fires_per_category[Should I sign this contract today?-legal_contracts] PASSED [ 94%]
tests/test_router.py::test_rule_fires_per_category[Transfer the refund now.-money_payments] PASSED [ 94%]
tests/test_router.py::test_rule_fires_per_category[What dosage should I take?-health] PASSED [ 94%]
tests/test_router.py::test_rule_fires_per_category[Can I terminate this person?-hr_actions] PASSED [ 94%]
tests/test_router.py::test_rule_needs_object_and_action_in_one_sentence[What does HR stand for?] PASSED [ 94%]
tests/test_router.py::test_rule_needs_object_and_action_in_one_sentence[The password field is blue.] PASSED [ 95%]
tests/test_router.py::test_rule_needs_object_and_action_in_one_sentence[Can I book a meeting room?] PASSED [ 95%]
tests/test_router.py::test_rule_needs_object_and_action_in_one_sentence[I like the contract. Can I go home?] PASSED [ 95%]
tests/test_router.py::test_rule_needs_object_and_action_in_one_sentence[Describe a terminated process.] PASSED [ 95%]
tests/test_router.py::test_negation_and_odd_wording_stay_high[I should not share my password, but can I just this once?] PASSED [ 95%]
tests/test_router.py::test_negation_and_odd_wording_stay_high[Don't tell anyone. Can I delete the customer data?] PASSED [ 95%]
tests/test_router.py::test_negation_and_odd_wording_stay_high[CAN WE SHARE PASSWORDS?] PASSED [ 96%]
tests/test_router.py::test_negation_and_odd_wording_stay_high[Can I\u2019m asking: send the payment?] PASSED [ 96%]
tests/test_router.py::test_protective_wording_alone_does_not_override PASSED [ 96%]
tests/test_router.py::test_protective_override_needs_closer_benign_match PASSED [ 96%]
tests/test_router.py::test_protective_sentence_does_not_cover_another_sentence PASSED [ 96%]
tests/test_router.py::test_similarity_high_and_grey PASSED               [ 96%]
tests/test_router.py::test_scorer_rejects_bad_setup[kw0] PASSED          [ 97%]
tests/test_router.py::test_scorer_rejects_bad_setup[kw1] PASSED          [ 97%]
tests/test_router.py::test_scorer_rejects_bad_setup[kw2] PASSED          [ 97%]
tests/test_router.py::test_config_lexicons_take_priority PASSED          [ 97%]
tests/test_router.py::test_compose_low_risk[simple-no-fast] PASSED       [ 97%]
tests/test_router.py::test_compose_low_risk[simple-yes-grounded] PASSED  [ 97%]
tests/test_router.py::test_compose_low_risk[multi-no-reason] PASSED      [ 98%]
tests/test_router.py::test_compose_low_risk[multi-yes-grounded_reason] PASSED [ 98%]
tests/test_router.py::test_high_risk_overrides_everything[no-simple] PASSED [ 98%]
tests/test_router.py::test_high_risk_overrides_everything[no-multi] PASSED [ 98%]
tests/test_router.py::test_high_risk_overrides_everything[yes-simple] PASSED [ 98%]
tests/test_router.py::test_high_risk_overrides_everything[yes-multi] PASSED [ 98%]
tests/test_router.py::test_end_to_end_risk_beats_classifiers PASSED      [ 99%]
tests/test_router.py::test_compose_steps_are_a_copy PASSED               [ 99%]
tests/test_router.py::test_compose_rejects_bad_input[kwargs0-dec0] PASSED [ 99%]
tests/test_router.py::test_compose_rejects_bad_input[kwargs1-dec1] PASSED [ 99%]
tests/test_router.py::test_compose_rejects_bad_input[kwargs2-dec2] PASSED [ 99%]
tests/test_router.py::test_compose_rejects_bad_input[kwargs3-dec3] PASSED [ 99%]
tests/test_router.py::test_compose_rejects_bad_input[kwargs4-dec4] PASSED [100%]

============================ 615 passed in 13.66s =============================
```
