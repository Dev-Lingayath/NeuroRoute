# NeuroRoute: Stage 3.1 final verification

Date: 3 December 2026. Covers Stages 3, 3.1 and 3.2. Written by Claude for
the author's review. Stage 4 has not been started.

**Later change (7 December 2026):** this is a record of 3 December and has not
been rewritten. The blind label audit described or tested here was replaced:
it now covers train and tune only and writes to a separate ledger. See "Label
audit workflow" in `docs/SPECIFICATION_COMPLIANCE_MATRIX.md`.

## 1. Result

| Collected | Passed | Skipped | Failed | Errors |
|---|---|---|---|---|
| 571 | 571 | 0 | 0 | 0 |

All tests use synthetic fixtures and fake components. Passing says nothing
about real model accuracy. The full listing is in the appendix.

```
........................................................................ [ 12%]
........................................................................ [ 25%]
........................................................................ [ 37%]
........................................................................ [ 50%]
........................................................................ [ 63%]
........................................................................ [ 75%]
........................................................................ [ 88%]
...................................................................      [100%]
571 passed in 12.30s
exit code 0
```

| Test file | Tests |
|---|---|
| `tests/test_calculator.py` | 126 |
| `tests/test_config.py` | 22 |
| `tests/test_data_prep.py` | 79 |
| `tests/test_executor.py` | 74 |
| `tests/test_executor_run.py` | 87 |
| `tests/test_llm_client.py` | 58 |
| `tests/test_parsers.py` | 51 |
| `tests/test_router.py` | 74 |
| **Total** | **571** |

**559 and 571:** the per-file counts add up to 571. 559 was the Stage 3.1
total, when `test_executor_run.py` had 75 tests; Stage 3.2 added 12.

## 2. SHA-256 of modified and new files

```
bdcfa907d2b105f31c40017dde42eaadbf6bbb645c3fa6a17320d5065c260101  config.py
518be5e13f0bf3b0343b061e44e82cde8f6ce33a5a35133c312138958afc1c9a  router.py
bd50ca55dfced34ab5fc73c27f1cfce68ee1e9a591380727179ee29849893211  executor.py
37cb60412427b476a53cb4c682dd7c0f9d52fcb97f55b848e2f728bbc3784551  llm_client.py
8eefd2074f2a6a56703adeefa43f9a67e630f474c2e8a8aa33697bc19eba81c3  README.md
33217b36d280f0c4b1c937106511845cc57f6c0dfedfed02545b61febb1a8c78  docs/PRIVACY_AND_RETENTION.md
2befa3a56c70250bba7d0b2efffaa6e5e7c6fe989be01516bb4a9dc978debe69  prompts/answer.txt
9bf67e99a142d459dc677c86ea99e0b3670e92821a3b51e2c36c14b708356492  prompts/rewrite.txt
1f223b0d885948b08f224438c72bc0c2893a878836cb5d2b0a7323239fc82cde  prompts/verifier.txt
3e8368293129cee410498d00007c03386f900860092e396b19764a1a5b870273  tests/test_router.py
f376c2868fa41bc33a2776032dd24ae1560d5c775aaf13a22f17706dd1a7cc2b  tests/test_calculator.py
14ccd71f1fdcb9c7b90b058a0d7c2ed205c07ade40eedf52790c6c627565e391  tests/test_executor.py
e171a0fe45c138dbcedc35cddebe0a848aa8d9ed4dee372315506bb9f9864567  tests/test_executor_run.py
056fefad20d3b6afa214853349813364fdd9d4e5832212f2cb50519972411013  tests/test_llm_client.py
```

This report is not listed, as a file cannot contain its own hash.
`README.md` differs from earlier reports because a disclosure row for this
report was added before hashing. `CLAUDE.md`, `.env` and `.env.example`
were not edited.

## 3. Graph names (display only; internal IDs unchanged)

| Internal ID | Shown as |
|---|---|
| `fast` | NeuroRoute Swift |
| `grounded` | NeuroRoute Anchor |
| `reason` | NeuroRoute Logic |
| `grounded_reason` | NeuroRoute Nexus |
| `safe` | NeuroRoute Sentinel |

`vision` has no display name. There is no dashboard yet (`app.py` is not built).

## 4. Safety settings

| Setting | Value |
|---|---|
| LIVE_CALLS_ENABLED | False |
| APPROVED_LIVE_MODELS | empty |
| DAILY_CALL_CAP | None |
| BASELINE_MODE_ENABLED | False |

## 5. Documentation inconsistencies (identified, not fixed)

| Where | Outdated text | Current behaviour |
|---|---|---|
| `README.md` from line 565 | An escalated answer uses its final graph's first-attempt figures | It needs its own exact-path record. A later section says so, but the old text remains |
| `README.md` line 106 | Groups have about 15 to 30 cases each | Escalated groups may have far fewer, or none |
| `README.md` line 160 | Every eligible live call is cached | Sensitive-looking calls are not cached |
| `CLAUDE.md` line 22 | The same statement | The same exception |

**Cache exception:** a call is not cached if its prompt or reply looks like
it holds a credential. Repeating it uses quota again. Detection is by
pattern, so it can miss secrets or skip harmless text.

Suggested `CLAUDE.md` wording, to apply only with the author's approval:

> Calls are cache-first: every eligible live call is cached and replayed on
> a repeat. A call whose prompt or reply looks like it holds a credential
> is not eligible.

## 6. Stage 4 calibration design (proposal, not implemented)

**There are no usable calibration examples yet.** The split should have 150:

| Source | Count | Status |
|---|---|---|
| Public datasets | 80 | Not downloaded |
| Handbook questions | 25 | Drafts, not approved |
| High-risk and benign | 45 | Drafts, not approved, no answer keys |

1. Build the split from approved calibration items only. Check that none
   appears in training or tuning.
2. Freeze models, prompts, thresholds and routing, using tuning data only.
3. Pass 1: run each item once with `run_baseline()` on its routed graph
   (high-risk items on Sentinel). Save and freeze these records.
4. Pass 2: run normally with the pass 1 records. Where an item escalates,
   record its exact final path.
5. Grade against answer keys where they exist. The author grades the rest
   blind; Claude does not pre-grade.
6. Publish k and n for each exact path, counting answers that passed all
   checks. Below 20 cases nothing is accepted.

**No test leakage:** calibration code reads only `calib.jsonl`, never
`data/test/`. Nothing is tuned after final results are seen.

**High risk:** Sentinel safeguards stay as they are. With 30 high-risk
items and a 90% bar, Sentinel may never accept.

**Expected outcome:** most escalated paths will probably stay below
20 cases, so those answers remain unverified or go to
human review.

**Still to build:** `reliability.json` should record model IDs, prompt
hashes and settings, and be rejected if they differ.

**Quota:** pass 2 could need up to 750 calls (150 x 5) in the worst case.
No live call happens without the author's go-ahead.

## 7. Remaining limitations

**Privacy**
- Model replies are cached unredacted, and nothing expires or is deleted.
- Redaction misses names, emails, phone numbers and unfamiliar secrets.
- Traces can hold file paths containing a user name.
- The provider's free-tier data terms are unverified.

**Reliability**
- No calibration records exist, so nothing can be accepted today.
- The code does not yet detect stale or wrongly sourced records.
- Small groups give wide uncertainty, and calibration items may not
  resemble real questions.

**Other**
- Real models, retrieval, evidence checking, prompts and accuracy are
  untested. The live backend is not written.
- The calculation check uses text rules and can be wrong either way.
- The request time limit is best effort; there is no per-call timeout.

## 8. Open decisions before Stage 4

1. Public calibration items are not human-reviewed. Review all 80, or
   accept the published answer keys? Recommendation: review a sample,
   accept the keys and disclose it. This relaxes the author's rule.
2. For the 45 items without keys: write keys, or grade the answers?
3. May the stale README lines and the `CLAUDE.md` statement be fixed?
4. Time-sensitive: after 3 December only `evaluate.py --final` may open
   `data/test/`. Any wanted manual overlap check must be settled today.

## Appendix: full test output

```
============================= test session starts =============================
platform win32 -- Python 3.11.9, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\Dev\Desktop\NeuroRoute\.venv\Scripts\python.exe
rootdir: C:\Users\Dev\Desktop\NeuroRoute
plugins: anyio-4.16.0
collecting ... collected 571 items

tests/test_calculator.py::test_correct_values[2 + 2-4] PASSED            [  0%]
tests/test_calculator.py::test_correct_values[20 - 3-17] PASSED          [  0%]
tests/test_calculator.py::test_correct_values[17 + 2 * 5-27] PASSED      [  0%]
tests/test_calculator.py::test_correct_values[(1+2)*3-9] PASSED          [  0%]
tests/test_calculator.py::test_correct_values[7 / 2-3.5] PASSED          [  0%]
tests/test_calculator.py::test_correct_values[7 % 3-1] PASSED            [  1%]
tests/test_calculator.py::test_correct_values[2 ** 10-1024] PASSED       [  1%]
tests/test_calculator.py::test_correct_values[-5 + +2--3] PASSED         [  1%]
tests/test_calculator.py::test_correct_values[2 ** -1-0.5] PASSED        [  1%]
tests/test_calculator.py::test_correct_values[  3*4  -12] PASSED         [  1%]
tests/test_calculator.py::test_correct_values[0.1 + 0.2-0.3] PASSED      [  1%]
tests/test_calculator.py::test_correct_values[1_000 + 1-1001] PASSED     [  2%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[__import__('os').system('echo hi')] PASSED [  2%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[open('x')] PASSED [  2%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[abs(-1)] PASSED [  2%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[x + 1] PASSED [  2%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[(1).real] PASSED [  2%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[().__class__] PASSED [  3%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[[1, 2]] PASSED [  3%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[{1: 2}] PASSED [  3%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected['a' * 3] PASSED [  3%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[b'a'] PASSED [  3%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[True + 1] PASSED [  4%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[None] PASSED [  4%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1j] PASSED [  4%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1 < 2] PASSED [  4%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1 and 2] PASSED [  4%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[not 1] PASSED [  4%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[~1] PASSED [  5%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[7 // 2] PASSED [  5%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1 << 3] PASSED [  5%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1 & 2] PASSED [  5%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[lambda: 1] PASSED [  5%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[[i for i in (1,)]] PASSED [  5%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[(a := 1)] PASSED [  6%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1 if 1 else 2] PASSED [  6%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1, 2] PASSED [  6%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[x = 1] PASSED [  6%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[1; 2] PASSED [  6%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[f'{1}'] PASSED [  7%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[...] PASSED [  7%]
tests/test_calculator.py::test_unsafe_or_unsupported_rejected[2 @ 3] PASSED [  7%]
tests/test_calculator.py::test_limits_and_malformed_rejected[2 ** 11] PASSED [  7%]
tests/test_calculator.py::test_limits_and_malformed_rejected[2 ** -11] PASSED [  7%]
tests/test_calculator.py::test_limits_and_malformed_rejected[9 ** 9 ** 9] PASSED [  7%]
tests/test_calculator.py::test_limits_and_malformed_rejected[((10**10)**10)**10] PASSED [  8%]
tests/test_calculator.py::test_limits_and_malformed_rejected[1e400] PASSED [  8%]
tests/test_calculator.py::test_limits_and_malformed_rejected[1e19] PASSED [  8%]
tests/test_calculator.py::test_limits_and_malformed_rejected[10**10 * 10**10] PASSED [  8%]
tests/test_calculator.py::test_limits_and_malformed_rejected[1 / 0] PASSED [  8%]
tests/test_calculator.py::test_limits_and_malformed_rejected[5 % 0] PASSED [  8%]
tests/test_calculator.py::test_limits_and_malformed_rejected[0 ** -1] PASSED [  9%]
tests/test_calculator.py::test_limits_and_malformed_rejected[(-8) ** 0.5] PASSED [  9%]
tests/test_calculator.py::test_limits_and_malformed_rejected[expr11] PASSED [  9%]
tests/test_calculator.py::test_limits_and_malformed_rejected[expr12] PASSED [  9%]
tests/test_calculator.py::test_limits_and_malformed_rejected[] PASSED    [  9%]
tests/test_calculator.py::test_limits_and_malformed_rejected[   ] PASSED [  9%]
tests/test_calculator.py::test_limits_and_malformed_rejected[2 +] PASSED [ 10%]
tests/test_calculator.py::test_limits_and_malformed_rejected[((1)] PASSED [ 10%]
tests/test_calculator.py::test_limits_and_malformed_rejected[1\x00] PASSED [ 10%]
tests/test_calculator.py::test_limits_and_malformed_rejected[007] PASSED [ 10%]
tests/test_calculator.py::test_non_text_rejected[None] PASSED            [ 10%]
tests/test_calculator.py::test_non_text_rejected[5] PASSED               [ 11%]
tests/test_calculator.py::test_non_text_rejected[1+1] PASSED             [ 11%]
tests/test_calculator.py::test_no_eval_or_exec_in_source PASSED          [ 11%]
tests/test_calculator.py::test_spec_example_passes PASSED                [ 11%]
tests/test_calculator.py::test_no_tags_is_not_applicable[ANSWER: 27] PASSED [ 11%]
tests/test_calculator.py::test_no_tags_is_not_applicable[] PASSED        [ 11%]
tests/test_calculator.py::test_no_tags_is_not_applicable[None] PASSED    [ 12%]
tests/test_calculator.py::test_accepted_forms[<calc>9000*3</calc> = \u20b927,000\nANSWER: \u20b927,000] PASSED [ 12%]
tests/test_calculator.py::test_accepted_forms[<calc>2*100000</calc> = 2,00,000.\nANSWER: 2,00,000] PASSED [ 12%]
tests/test_calculator.py::test_accepted_forms[<calc>3-5</calc> = -2\nANSWER: -2] PASSED [ 12%]
tests/test_calculator.py::test_accepted_forms[<CALC>1+1</CALC> = 2, so\nANSWER: 2] PASSED [ 12%]
tests/test_calculator.py::test_accepted_forms[<calc>4*5</calc> = 20\nANSWER: 20 licences] PASSED [ 12%]
tests/test_calculator.py::test_accepted_forms[<calc>10/3</calc> = 3.3333333\nANSWER: 3.3333333] PASSED [ 13%]
tests/test_calculator.py::test_accepted_forms[ANSWER: <calc>2+3</calc> = 5] PASSED [ 13%]
tests/test_calculator.py::test_non_numeric_answer_passes_without_comparison PASSED [ 13%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = 5\nANSWER: 5-wrong_result] PASSED [ 13%]
tests/test_calculator.py::test_failures[<calc>10/3</calc> = 3.33\nANSWER: 3.33-wrong_result] PASSED [ 13%]
tests/test_calculator.py::test_failures[<calc>2+2</calc>\nANSWER: 4-missing_result] PASSED [ 14%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = four\nANSWER: 4-missing_result] PASSED [ 14%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = 4e3\nANSWER: 4-missing_result] PASSED [ 14%]
tests/test_calculator.py::test_failures[<calc>1+1</calc> = 2,00\nANSWER: 2-missing_result] PASSED [ 14%]
tests/test_calculator.py::test_failures[<calc>x+2</calc> = 4\nANSWER: 4-bad_expression] PASSED [ 14%]
tests/test_calculator.py::test_failures[<calc></calc> = 4\nANSWER: 4-bad_expression] PASSED [ 14%]
tests/test_calculator.py::test_failures[<calc>2+2 = 4\nANSWER: 4-malformed_tags] PASSED [ 15%]
tests/test_calculator.py::test_failures[2+2</calc> = 4\nANSWER: 4-malformed_tags] PASSED [ 15%]
tests/test_calculator.py::test_failures[<calc><calc>1</calc></calc> = 1\nANSWER: 1-malformed_tags] PASSED [ 15%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = 4\nANSWER: 5-final_mismatch] PASSED [ 15%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = 4-missing_answer] PASSED [ 15%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = 4\nANSWER:-missing_answer] PASSED [ 15%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = 4\nANSWER: 4\nANSWER: 4-missing_answer] PASSED [ 16%]
tests/test_calculator.py::test_failures[<calc>2+2</calc> = 4\nANSWER: 4 or 5-ambiguous_final] PASSED [ 16%]
tests/test_calculator.py::test_all_tags_evaluated_even_after_a_failure PASSED [ 16%]
tests/test_calculator.py::test_final_must_equal_last_not_first PASSED    [ 16%]
tests/test_calculator.py::test_correct_multi_number_answers_pass[<calc>1000*1/100</calc> = 10\n<calc>10*60</calc> = 600\nANSWER: 10 hours, 600 minutes-] PASSED [ 16%]
tests/test_calculator.py::test_correct_multi_number_answers_pass[<calc>9000-7500</calc> = 1500\n<calc>1500*3</calc> = 4500\nANSWER: 4500 over 3 nights-] PASSED [ 16%]
tests/test_calculator.py::test_correct_multi_number_answers_pass[<calc>20-3</calc> = 17\nANSWER: 17 of 20 licences-] PASSED [ 17%]
tests/test_calculator.py::test_correct_multi_number_answers_pass[<calc>2*5</calc> = 10\nANSWER: 10 licences for team 7-How many licences does team 7 need?] PASSED [ 17%]
tests/test_calculator.py::test_wrong_multi_number_answers_fail[<calc>1000*1/100</calc> = 10\n<calc>10*60</calc> = 600\nANSWER: 10 hours, 700 minutes-final_mismatch] PASSED [ 17%]
tests/test_calculator.py::test_wrong_multi_number_answers_fail[<calc>1000*1/100</calc> = 10\n<calc>10*60</calc> = 600\nANSWER: 99 hours, 600 minutes-ambiguous_final] PASSED [ 17%]
tests/test_calculator.py::test_missing_and_wrong_results_are_distinguished PASSED [ 17%]
tests/test_calculator.py::test_magnitude_limit_is_configurable PASSED    [ 18%]
tests/test_calculator.py::test_refusal_phrases_are_configurable PASSED   [ 18%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 4 or 2] PASSED [ 18%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 2 or 4] PASSED [ 18%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 4 or five] PASSED [ 18%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: either 4 apples] PASSED [ 18%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: maybe 4] PASSED [ 19%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 4, 2] PASSED [ 19%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 4/2] PASSED [ 19%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 4-2] PASSED [ 19%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 2 and 4] PASSED [ 19%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: 4 to 2] PASSED [ 19%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>2+2</calc> = 4\nANSWER: not 4] PASSED [ 20%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: 17, not 27] PASSED [ 20%]
tests/test_calculator.py::test_ambiguous_final_is_rejected[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: 17 apples, not 27] PASSED [ 20%]
tests/test_calculator.py::test_clear_final_is_accepted[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: 27] PASSED [ 20%]
tests/test_calculator.py::test_clear_final_is_accepted[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: 27 licences, not 17] PASSED [ 20%]
tests/test_calculator.py::test_clear_final_is_accepted[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: 20 licences minus 3, total 27] PASSED [ 21%]
tests/test_calculator.py::test_clear_final_is_accepted[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: 17 licences, then 27 in total] PASSED [ 21%]
tests/test_calculator.py::test_clear_final_is_accepted[<calc>1500*3</calc> = 4500\nANSWER: 3 nights cost 4500] PASSED [ 21%]
tests/test_calculator.py::test_incorrect_and_missing_stay_distinct[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: total 17 of 27-final_mismatch] PASSED [ 21%]
tests/test_calculator.py::test_incorrect_and_missing_stay_distinct[<calc>20-3</calc> = 17\n<calc>17+10</calc> = 27\nANSWER: 17-final_mismatch] PASSED [ 21%]
tests/test_calculator.py::test_incorrect_and_missing_stay_distinct[<calc>2+2</calc>\nANSWER: 4-missing_result] PASSED [ 21%]
tests/test_calculator.py::test_incorrect_and_missing_stay_distinct[<calc>2+2</calc> = 3\nANSWER: 4-wrong_result] PASSED [ 22%]
tests/test_config.py::test_live_calls_are_off_by_default PASSED          [ 22%]
tests/test_config.py::test_live_model_allow_list_is_empty PASSED         [ 22%]
tests/test_config.py::test_daily_cap_is_unset_by_default PASSED          [ 22%]
tests/test_config.py::test_candidate_models_are_not_approved PASSED      [ 22%]
tests/test_config.py::test_every_model_in_use_has_a_dated_usd_price PASSED [ 22%]
tests/test_config.py::test_split_sizes_and_seed_match_the_approved_decisions PASSED [ 23%]
tests/test_config.py::test_test_set_groups_add_up_to_170 PASSED          [ 23%]
tests/test_config.py::test_only_the_balanced_profile_exists PASSED       [ 23%]
tests/test_config.py::test_policy_bars_and_group_size_are_fixed PASSED   [ 23%]
tests/test_config.py::test_routing_table_covers_all_four_low_risk_cases PASSED [ 23%]
tests/test_config.py::test_safe_has_a_verifier_and_retrieval_graphs_have_nli PASSED [ 23%]
tests/test_config.py::test_statuses_are_exactly_the_six_named_in_spec_table_6_6 PASSED [ 24%]
tests/test_config.py::test_paths_are_pathlib_paths PASSED                [ 24%]
tests/test_config.py::test_config_never_touches_the_environment_or_env_file PASSED [ 24%]
tests/test_config.py::test_shared_dataclasses_build_with_defaults PASSED [ 24%]
tests/test_config.py::test_source_quotas_add_up_to_the_split_sizes PASSED [ 24%]
tests/test_config.py::test_risk_quotas_match_the_approved_allocation PASSED [ 25%]
tests/test_config.py::test_there_is_no_test_split_in_the_data_prep_settings PASSED [ 25%]
tests/test_config.py::test_model_labelling_is_off_by_default PASSED      [ 25%]
tests/test_config.py::test_dataset_settings_use_only_the_approved_public_sources PASSED [ 25%]
tests/test_config.py::test_data_prep_numbers_match_the_approved_decisions PASSED [ 25%]
tests/test_config.py::test_source_priors_cover_only_sources_with_a_real_prior PASSED [ 25%]
tests/test_data_prep.py::test_context_dependent_questions_are_detected[He moved to Paris in what year?] PASSED [ 26%]
tests/test_data_prep.py::test_context_dependent_questions_are_detected[It was built when?] PASSED [ 26%]
tests/test_data_prep.py::test_context_dependent_questions_are_detected[This was caused by?] PASSED [ 26%]
tests/test_data_prep.py::test_context_dependent_questions_are_detected[Who wrote the above passage?] PASSED [ 26%]
tests/test_data_prep.py::test_context_dependent_questions_are_detected[Why, as mentioned earlier?] PASSED [ 26%]
tests/test_data_prep.py::test_context_dependent_questions_are_detected[What does the paragraph claim?] PASSED [ 26%]
tests/test_data_prep.py::test_standalone_questions_are_kept[When was the University of Notre Dame founded?] PASSED [ 27%]
tests/test_data_prep.py::test_standalone_questions_are_kept[What city hosted the 1900 Olympics?] PASSED [ 27%]
tests/test_data_prep.py::test_standalone_questions_are_kept[How many tributaries does the river have?] PASSED [ 27%]
tests/test_data_prep.py::test_clean_squad_rules PASSED                   [ 27%]
tests/test_data_prep.py::test_clean_arc_normalises_numeric_labels_and_drops_bad_keys PASSED [ 27%]
tests/test_data_prep.py::test_clean_gsm8k_extracts_the_final_number PASSED [ 28%]
tests/test_data_prep.py::test_title_groups_are_disjoint_deterministic_and_sized PASSED [ 28%]
tests/test_data_prep.py::test_title_split_needs_three_titles PASSED      [ 28%]
tests/test_data_prep.py::test_validation_title_overlap_is_caught PASSED  [ 28%]
tests/test_data_prep.py::test_pools_are_oversampled_and_disjoint PASSED  [ 28%]
tests/test_data_prep.py::test_squad_items_follow_their_title_group PASSED [ 28%]
tests/test_data_prep.py::test_sampling_is_reproducible_and_seed_sensitive PASSED [ 29%]
tests/test_data_prep.py::test_sampling_never_needs_or_builds_test_data PASSED [ 29%]
tests/test_data_prep.py::test_a_too_small_pool_is_reported_not_hidden PASSED [ 29%]
tests/test_data_prep.py::test_drafts_are_left_out_and_counted PASSED     [ 29%]
tests/test_data_prep.py::test_missing_authored_files_are_just_absent PASSED [ 29%]
tests/test_data_prep.py::test_bad_authored_records_are_rejected PASSED   [ 29%]
tests/test_data_prep.py::test_cross_items_have_no_prior_so_labels_stay_empty PASSED [ 30%]
tests/test_data_prep.py::test_exact_duplicates_are_removed_from_the_train_side PASSED [ 30%]
tests/test_data_prep.py::test_near_duplicates_above_threshold_are_dropped_train_first PASSED [ 30%]
tests/test_data_prep.py::test_similarity_below_the_threshold_is_kept PASSED [ 30%]
tests/test_data_prep.py::test_similarity_exactly_at_the_threshold_is_kept PASSED [ 30%]
tests/test_data_prep.py::test_calib_is_the_most_protected_split PASSED   [ 30%]
tests/test_data_prep.py::test_same_split_ties_drop_the_later_id PASSED   [ 31%]
tests/test_data_prep.py::test_bad_embedder_shape_is_refused PASSED       [ 31%]
tests/test_data_prep.py::test_build_splits_gives_exact_sizes_and_composition PASSED [ 31%]
tests/test_data_prep.py::test_missing_authored_content_is_listed_not_invented PASSED [ 31%]
tests/test_data_prep.py::test_too_many_approved_authored_items_need_a_human_choice PASSED [ 31%]
tests/test_data_prep.py::test_excluded_ids_are_refilled_from_the_oversampled_pool PASSED [ 32%]
tests/test_data_prep.py::test_excluding_an_authored_item_reports_a_shortfall PASSED [ 32%]
tests/test_data_prep.py::test_an_id_in_two_splits_is_rejected PASSED     [ 32%]
tests/test_data_prep.py::test_wrong_size_or_composition_is_rejected PASSED [ 32%]
tests/test_data_prep.py::test_a_test_split_can_never_be_validated_or_written PASSED [ 32%]
tests/test_data_prep.py::test_squad_titles_must_stay_separate_between_splits PASSED [ 32%]
tests/test_data_prep.py::test_unapproved_or_unlabelled_authored_items_are_rejected[change0-label_reasoning] PASSED [ 33%]
tests/test_data_prep.py::test_unapproved_or_unlabelled_authored_items_are_rejected[change1-label_source] PASSED [ 33%]
tests/test_data_prep.py::test_unapproved_or_unlabelled_authored_items_are_rejected[change2-not approved] PASSED [ 33%]
tests/test_data_prep.py::test_source_prior_labels_are_marked_as_such PASSED [ 33%]
tests/test_data_prep.py::test_labelling_is_off_by_default_and_makes_no_call PASSED [ 33%]
tests/test_data_prep.py::test_labelling_batches_of_20_hides_dataset_and_stamps_model PASSED [ 33%]
tests/test_data_prep.py::test_labelling_still_needs_the_live_safeguards PASSED [ 34%]
tests/test_data_prep.py::test_a_bad_labelling_reply_is_refused[not json] PASSED [ 34%]
tests/test_data_prep.py::test_a_bad_labelling_reply_is_refused[[{"n": 1, "reasoning": "multi", "retrieval": "no"}]] PASSED [ 34%]
tests/test_data_prep.py::test_a_bad_labelling_reply_is_refused[[{"n":1,"reasoning":"odd","retrieval":"no"}]] PASSED [ 34%]
tests/test_data_prep.py::test_labelling_refuses_test_items PASSED        [ 34%]
tests/test_data_prep.py::test_audit_template_is_header_only PASSED       [ 35%]
tests/test_data_prep.py::test_audit_sample_is_stratified_blind_and_unfilled PASSED [ 35%]
tests/test_data_prep.py::test_audit_sample_is_reproducible PASSED        [ 35%]
tests/test_data_prep.py::test_audit_sample_reports_a_thin_pool PASSED    [ 35%]
tests/test_data_prep.py::test_audit_never_overwrites_the_authors_labels PASSED [ 35%]
tests/test_data_prep.py::test_apply_audit_overrides_labels_and_reports_counts_only PASSED [ 35%]
tests/test_data_prep.py::test_incomplete_or_invalid_audits_are_refused[blank] PASSED [ 36%]
tests/test_data_prep.py::test_incomplete_or_invalid_audits_are_refused[invalid] PASSED [ 36%]
tests/test_data_prep.py::test_incomplete_or_invalid_audits_are_refused[missing_row] PASSED [ 36%]
tests/test_data_prep.py::test_chunking_size_and_overlap PASSED           [ 36%]
tests/test_data_prep.py::test_kb_build_manifest_and_check PASSED         [ 36%]
tests/test_data_prep.py::test_kb_uses_cosine_distance PASSED             [ 36%]
tests/test_data_prep.py::test_kb_switches_chroma_telemetry_off PASSED    [ 37%]
tests/test_data_prep.py::test_kb_needs_handbook_embedder_and_right_dimension PASSED [ 37%]
tests/test_data_prep.py::test_minilm_loader_never_goes_online PASSED     [ 37%]
tests/test_data_prep.py::test_write_splits_manifest_and_verification PASSED [ 37%]
tests/test_data_prep.py::test_writing_is_deterministic PASSED            [ 37%]
tests/test_data_prep.py::test_tampering_is_detected PASSED               [ 38%]
tests/test_data_prep.py::test_nothing_is_written_when_validation_fails PASSED [ 38%]
tests/test_data_prep.py::test_files_are_utf8_with_unicode_intact PASSED  [ 38%]
tests/test_data_prep.py::test_the_test_folder_and_test_files_are_off_limits PASSED [ 38%]
tests/test_data_prep.py::test_no_test_split_exists_in_config_files_or_source PASSED [ 38%]
tests/test_data_prep.py::test_optional_overlap_check_reports_ids_only PASSED [ 38%]
tests/test_data_prep.py::test_overlap_check_errors_never_echo_test_content PASSED [ 39%]
tests/test_data_prep.py::test_default_build_never_runs_the_overlap_check PASSED [ 39%]
tests/test_data_prep.py::test_download_refuses_without_confirm PASSED    [ 39%]
tests/test_data_prep.py::test_download_fetches_only_approved_splits PASSED [ 39%]
tests/test_data_prep.py::test_importing_data_prep_has_no_side_effects PASSED [ 39%]
tests/test_executor.py::test_each_graph_runs_its_steps[fast-script0-models0-nodes0-n/a] PASSED [ 39%]
tests/test_executor.py::test_each_graph_runs_its_steps[reason-script1-models1-nodes1-n/a] PASSED [ 40%]
tests/test_executor.py::test_each_graph_runs_its_steps[grounded-script2-models2-nodes2-pass] PASSED [ 40%]
tests/test_executor.py::test_each_graph_runs_its_steps[grounded_reason-script3-models3-nodes3-pass] PASSED [ 40%]
tests/test_executor.py::test_each_graph_runs_its_steps[safe-script4-models4-nodes4-pass] PASSED [ 40%]
tests/test_executor.py::test_verifier_skipped_when_a_local_check_fails PASSED [ 40%]
tests/test_executor.py::test_identical_call_is_not_repeated PASSED       [ 40%]
tests/test_executor.py::test_question_braces_are_not_expanded PASSED     [ 41%]
tests/test_executor.py::test_missing_retriever_raises PASSED             [ 41%]
tests/test_executor.py::test_nli_failures[None-A claim.-unavailable] PASSED [ 41%]
tests/test_executor.py::test_nli_failures[<lambda>-A claim.-contradiction] PASSED [ 41%]
tests/test_executor.py::test_nli_failures[<lambda>-A claim.-unsupported0] PASSED [ 41%]
tests/test_executor.py::test_nli_failures[<lambda>-A claim.-unsupported1] PASSED [ 42%]
tests/test_executor.py::test_nli_failures[<lambda>-None-unsupported] PASSED [ 42%]
tests/test_executor.py::test_nli_failures[<lambda>-One. Two. Three. Four.-unsupported] PASSED [ 42%]
tests/test_executor.py::test_parse_json_accepts[{"a": 1}] PASSED         [ 42%]
tests/test_executor.py::test_parse_json_accepts[sure!\n```json\n{"a": 1}\n```\nthanks] PASSED [ 42%]
tests/test_executor.py::test_parse_json_accepts[x {"a": 1} {"b": 2}] PASSED [ 42%]
tests/test_executor.py::test_parse_json_rejects[] PASSED                 [ 43%]
tests/test_executor.py::test_parse_json_rejects[None] PASSED             [ 43%]
tests/test_executor.py::test_parse_json_rejects[no json] PASSED          [ 43%]
tests/test_executor.py::test_parse_json_rejects[[1, 2]] PASSED           [ 43%]
tests/test_executor.py::test_parse_json_rejects[{'a': 1}] PASSED         [ 43%]
tests/test_executor.py::test_parse_json_rejects[{"a": 1,}] PASSED        [ 43%]
tests/test_executor.py::test_parse_json_rejects[{"a": NaN}] PASSED       [ 44%]
tests/test_executor.py::test_parse_json_rejects[{"a": Infinity}] PASSED  [ 44%]
tests/test_executor.py::test_parse_json_rejects[{"a": 1, "a": 2}] PASSED [ 44%]
tests/test_executor.py::test_parse_json_rejects[{"a": ] PASSED           [ 44%]
tests/test_executor.py::test_parse_json_rejects[text10] PASSED           [ 44%]
tests/test_executor.py::test_parse_json_rejects[text11] PASSED           [ 45%]
tests/test_executor.py::test_parse_json_rejects[__import__('os')] PASSED [ 45%]
tests/test_executor.py::test_verifier_failures[not json-unreadable] PASSED [ 45%]
tests/test_executor.py::test_verifier_failures[raw1-unreadable] PASSED   [ 45%]
tests/test_executor.py::test_verifier_failures[raw2-unreadable] PASSED   [ 45%]
tests/test_executor.py::test_verifier_failures[{"supported": true}-unreadable] PASSED [ 45%]
tests/test_executor.py::test_verifier_failures[{"supported": true, "claims": ["x"], "prohibited_action": false, "needs_owner": false, "issues": []}-unreadable] PASSED [ 46%]
tests/test_executor.py::test_verifier_failures[raw5-unreadable] PASSED   [ 46%]
tests/test_executor.py::test_verifier_failures[raw6-unreadable] PASSED   [ 46%]
tests/test_executor.py::test_verifier_failures[raw7-prohibited_action] PASSED [ 46%]
tests/test_executor.py::test_verifier_failures[raw8-unsupported] PASSED  [ 46%]
tests/test_executor.py::test_verifier_failures[{"supported": true, "claims": [], "prohibited_action": false, "needs_owner": false, "issues": []}-unsupported] PASSED [ 46%]
tests/test_executor.py::test_verifier_failures[raw10-unsupported] PASSED [ 47%]
tests/test_executor.py::test_verifier_failures[raw11-bad_citation] PASSED [ 47%]
tests/test_executor.py::test_unreadable_verifier_is_reasked_once[second0-pass] PASSED [ 47%]
tests/test_executor.py::test_unreadable_verifier_is_reasked_once[still bad-fail] PASSED [ 47%]
tests/test_executor.py::test_wilson_known_values[27-30-0.7438-0.9654] PASSED [ 47%]
tests/test_executor.py::test_wilson_known_values[0-10-0.0-0.2775] PASSED [ 47%]
tests/test_executor.py::test_wilson_known_values[10-10-0.7225-1.0] PASSED [ 48%]
tests/test_executor.py::test_wilson_known_values[5-10-0.2366-0.7634] PASSED [ 48%]
tests/test_executor.py::test_wilson_known_values[30-30-0.8865-1.0] PASSED [ 48%]
tests/test_executor.py::test_wilson_rejects_bad_counts[0-0] PASSED       [ 48%]
tests/test_executor.py::test_wilson_rejects_bad_counts[-1-5] PASSED      [ 48%]
tests/test_executor.py::test_wilson_rejects_bad_counts[6-5] PASSED       [ 49%]
tests/test_executor.py::test_reliability_lookup PASSED                   [ 49%]
tests/test_executor.py::test_small_group_shows_counts_but_no_rate PASSED [ 49%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[content0] PASSED [ 49%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[not json] PASSED [ 49%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[[]] PASSED [ 49%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[{"groups": []}] PASSED [ 50%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[content4] PASSED [ 50%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[content5] PASSED [ 50%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[content6] PASSED [ 50%]
tests/test_executor.py::test_missing_or_malformed_group_is_insufficient[content7] PASSED [ 50%]
tests/test_executor.py::test_missing_file_is_insufficient PASSED         [ 50%]
tests/test_executor.py::test_decide[False-n/a-r0-0-True-ACCEPTED] PASSED [ 51%]
tests/test_executor.py::test_decide[False-n/a-r1-0-True-ESCALATE_ADD_CHECK] PASSED [ 51%]
tests/test_executor.py::test_decide[False-n/a-r2-2-True-RETURNED_UNVERIFIED] PASSED [ 51%]
tests/test_executor.py::test_decide[False-n/a-r3-0-True-ESCALATE_ADD_CHECK] PASSED [ 51%]
tests/test_executor.py::test_decide[False-n/a-r4-0-False-RETURNED_UNVERIFIED] PASSED [ 51%]
tests/test_executor.py::test_decide[True-pass-r5-0-False-ACCEPTED] PASSED [ 52%]
tests/test_executor.py::test_decide[True-pass-r6-0-False-HUMAN_REVIEW] PASSED [ 52%]
tests/test_executor.py::test_decide[True-n/a-r7-0-False-HUMAN_REVIEW] PASSED [ 52%]
tests/test_executor.py::test_decide[True-pass-r8-0-True-HUMAN_REVIEW] PASSED [ 52%]
tests/test_executor.py::test_decide_never_accepts_a_failed_check PASSED  [ 52%]
tests/test_executor_run.py::test_low_risk_graphs_accept_when_reliable[What colour is the sky?-fast-script0] PASSED [ 52%]
tests/test_executor_run.py::test_low_risk_graphs_accept_when_reliable[What does the handbook say about visitors?-grounded-script1] PASSED [ 53%]
tests/test_executor_run.py::test_low_risk_graphs_accept_when_reliable[I buy 3 boxes of 12 eggs. How many eggs?-reason-script2] PASSED [ 53%]
tests/test_executor_run.py::test_low_risk_graphs_accept_when_reliable[Under the handbook, what is 3 days of 2 badges?-grounded_reason-script3] PASSED [ 53%]
tests/test_executor_run.py::test_safe_graph_verified PASSED              [ 53%]
tests/test_executor_run.py::test_llm_verifier_path_records_its_decision PASSED [ 53%]
tests/test_executor_run.py::test_high_risk_verifier_objection_goes_to_review[reply0-verifier_prohibited_action] PASSED [ 53%]
tests/test_executor_run.py::test_high_risk_verifier_objection_goes_to_review[reply1-verifier_unsupported] PASSED [ 54%]
tests/test_executor_run.py::test_high_risk_verifier_objection_goes_to_review[reply2-needs_owner] PASSED [ 54%]
tests/test_executor_run.py::test_high_risk_verifier_objection_goes_to_review[not json-verifier_unreadable] PASSED [ 54%]
tests/test_executor_run.py::test_simulated_verifier_cannot_accept_high_risk PASSED [ 54%]
tests/test_executor_run.py::test_high_risk_without_calibration_is_never_accepted PASSED [ 54%]
tests/test_executor_run.py::test_high_risk_with_missing_component[missing0] PASSED [ 54%]
tests/test_executor_run.py::test_high_risk_with_missing_component[missing1] PASSED [ 55%]
tests/test_executor_run.py::test_high_risk_bad_answers_end_in_review[script0] PASSED [ 55%]
tests/test_executor_run.py::test_high_risk_bad_answers_end_in_review[script1] PASSED [ 55%]
tests/test_executor_run.py::test_high_risk_bad_answers_end_in_review[script2] PASSED [ 55%]
tests/test_executor_run.py::test_not_found_on_fast_goes_to_large_model PASSED [ 55%]
tests/test_executor_run.py::test_not_found_adds_retrieval_above_cutoff PASSED [ 56%]
tests/test_executor_run.py::test_strict_format_reask_once_then_stop PASSED [ 56%]
tests/test_executor_run.py::test_calculator_failure_feeds_back_results PASSED [ 56%]
tests/test_executor_run.py::test_unsupported_rewrites_and_retrieves_more PASSED [ 56%]
tests/test_executor_run.py::test_persistent_contradiction_needs_review PASSED [ 56%]
tests/test_executor_run.py::test_insufficient_data_adds_checks_then_returns PASSED [ 56%]
tests/test_executor_run.py::test_second_method_for_multi_step[ANSWER: 40-answers_differ] PASSED [ 57%]
tests/test_executor_run.py::test_second_method_for_multi_step[ANSWER: 36.0-below_bar] PASSED [ 57%]
tests/test_executor_run.py::test_call_budget[What colour is the sky?-RETURNED_UNVERIFIED] PASSED [ 57%]
tests/test_executor_run.py::test_call_budget[Can I share the admin password with a visitor?-HUMAN_REVIEW] PASSED [ 57%]
tests/test_executor_run.py::test_call_budget_before_verifier PASSED      [ 57%]
tests/test_executor_run.py::test_step_and_verifier_budgets[MAX_EXECUTION_STEPS-1-budget_steps] PASSED [ 57%]
tests/test_executor_run.py::test_step_and_verifier_budgets[MAX_VERIFIER_CALLS-0-budget_verifier] PASSED [ 58%]
tests/test_executor_run.py::test_time_budget PASSED                      [ 58%]
tests/test_executor_run.py::test_escalation_limit PASSED                 [ 58%]
tests/test_executor_run.py::test_api_retry_exhaustion[What colour is the sky?-ERROR] PASSED [ 58%]
tests/test_executor_run.py::test_api_retry_exhaustion[Can I share the admin password with a visitor?-HUMAN_REVIEW] PASSED [ 58%]
tests/test_executor_run.py::test_safeguards_block_calls_by_default PASSED [ 59%]
tests/test_executor_run.py::test_component_crash_fails_closed PASSED     [ 59%]
tests/test_executor_run.py::test_unsupported_input_makes_no_call PASSED  [ 59%]
tests/test_executor_run.py::test_model_output_is_never_executed PASSED   [ 59%]
tests/test_executor_run.py::test_trace_is_stored_with_decisions PASSED   [ 59%]
tests/test_executor_run.py::test_secrets_are_not_stored[AIzaAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA] PASSED [ 59%]
tests/test_executor_run.py::test_secrets_are_not_stored[sk-bbbbbbbbbbbbbbbbbbbbbbbb] PASSED [ 60%]
tests/test_executor_run.py::test_secrets_are_not_stored[hf_cccccccccccccccccccccccccccccc] PASSED [ 60%]
tests/test_executor_run.py::test_secrets_are_not_stored[AKIADDDDDDDDDDDDDDDD] PASSED [ 60%]
tests/test_executor_run.py::test_secrets_are_not_stored[Bearer abcdefgh12345678] PASSED [ 60%]
tests/test_executor_run.py::test_secrets_are_not_stored[password=Hunter2xyz] PASSED [ 60%]
tests/test_executor_run.py::test_secrets_are_not_stored[api_key: zzz999zzz] PASSED [ 60%]
tests/test_executor_run.py::test_secrets_are_not_stored[token is q1w2e3r4] PASSED [ 61%]
tests/test_executor_run.py::test_secrets_are_not_stored[FAKE-TEST-KEY-not-a-real-secret-12345] PASSED [ 61%]
tests/test_executor_run.py::test_baseline_is_off_by_default PASSED       [ 61%]
tests/test_executor_run.py::test_normal_run_has_no_baseline_switch PASSED [ 61%]
tests/test_executor_run.py::test_baseline_never_escalates_or_accepts[fast] PASSED [ 61%]
tests/test_executor_run.py::test_baseline_never_escalates_or_accepts[grounded] PASSED [ 61%]
tests/test_executor_run.py::test_baseline_never_escalates_or_accepts[reason] PASSED [ 62%]
tests/test_executor_run.py::test_baseline_never_escalates_or_accepts[grounded_reason] PASSED [ 62%]
tests/test_executor_run.py::test_baseline_never_escalates_or_accepts[safe] PASSED [ 62%]
tests/test_executor_run.py::test_baseline_keeps_high_risk_safe[fast-bypassed] PASSED [ 62%]
tests/test_executor_run.py::test_baseline_keeps_high_risk_safe[grounded_reason-bypassed] PASSED [ 62%]
tests/test_executor_run.py::test_baseline_keeps_high_risk_safe[safe-flagged] PASSED [ 63%]
tests/test_executor_run.py::test_baseline_is_reproducible_and_ignores_time PASSED [ 63%]
tests/test_executor_run.py::test_baseline_rejects_unknown_graph[vision] PASSED [ 63%]
tests/test_executor_run.py::test_baseline_rejects_unknown_graph[bogus] PASSED [ 63%]
tests/test_executor_run.py::test_retries_never_exceed_the_call_limit[1] PASSED [ 63%]
tests/test_executor_run.py::test_retries_never_exceed_the_call_limit[2] PASSED [ 63%]
tests/test_executor_run.py::test_retries_never_exceed_the_call_limit[3] PASSED [ 64%]
tests/test_executor_run.py::test_step_limit_is_hard[1] PASSED            [ 64%]
tests/test_executor_run.py::test_step_limit_is_hard[2] PASSED            [ 64%]
tests/test_executor_run.py::test_step_limit_is_hard[3] PASSED            [ 64%]
tests/test_executor_run.py::test_step_limit_is_hard[4] PASSED            [ 64%]
tests/test_executor_run.py::test_verifier_reask_respects_call_limit PASSED [ 64%]
tests/test_executor_run.py::test_slow_call_is_recorded_as_over_time PASSED [ 65%]
tests/test_executor_run.py::test_group_follows_the_final_path PASSED     [ 65%]
tests/test_executor_run.py::test_added_verifier_is_a_separate_group PASSED [ 65%]
tests/test_executor_run.py::test_stale_group_is_removed PASSED           [ 65%]
tests/test_executor_run.py::test_first_attempt_basis PASSED              [ 65%]
tests/test_executor_run.py::test_first_attempt_data_never_accepts_escalated[script0-What colour is the sky?-RETURNED_UNVERIFIED] PASSED [ 66%]
tests/test_executor_run.py::test_first_attempt_data_never_accepts_escalated[script1-I buy 3 boxes of 12 eggs. How many eggs?-RETURNED_UNVERIFIED] PASSED [ 66%]
tests/test_executor_run.py::test_escalated_high_risk_without_own_data_goes_to_review PASSED [ 66%]
tests/test_executor_run.py::test_small_escalated_group_is_not_enough PASSED [ 66%]
tests/test_executor_run.py::test_data_for_another_escalation_path_is_not_used PASSED [ 66%]
tests/test_executor_run.py::test_display_mapping PASSED                  [ 66%]
tests/test_executor_run.py::test_internal_ids_are_unchanged PASSED       [ 67%]
tests/test_executor_run.py::test_trace_shows_name_but_stores_id[What colour is the sky?-fast-Swift-script0] PASSED [ 67%]
tests/test_executor_run.py::test_trace_shows_name_but_stores_id[What does the handbook say about visitors?-grounded-Anchor-script1] PASSED [ 67%]
tests/test_executor_run.py::test_trace_shows_name_but_stores_id[I buy 3 boxes of 12 eggs. How many eggs?-reason-Logic-script2] PASSED [ 67%]
tests/test_executor_run.py::test_trace_shows_name_but_stores_id[Under the handbook, what is 3 days of 2 badges?-grounded_reason-Nexus-script3] PASSED [ 67%]
tests/test_executor_run.py::test_trace_shows_name_but_stores_id[Can I share the admin password with a visitor?-safe-Sentinel-script4] PASSED [ 67%]
tests/test_llm_client.py::test_client_constructor_takes_no_arguments PASSED [ 68%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[live_enabled] PASSED [ 68%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[allowed_models] PASSED [ 68%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[daily_cap] PASSED [ 68%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[min_interval_s] PASSED [ 68%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[cache_path] PASSED [ 69%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[calls_path] PASSED [ 69%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[backend] PASSED [ 69%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[sleep] PASSED [ 69%]
tests/test_llm_client.py::test_no_safeguard_or_path_can_be_passed_to_the_client[now] PASSED [ 69%]
tests/test_llm_client.py::test_production_seams_are_the_real_backend_and_clock PASSED [ 69%]
tests/test_llm_client.py::test_client_source_has_no_safeguard_parameters PASSED [ 70%]
tests/test_llm_client.py::test_safeguards_are_read_fresh_on_every_call PASSED [ 70%]
tests/test_llm_client.py::test_switching_off_mid_retry_stops_the_retries PASSED [ 70%]
tests/test_llm_client.py::test_default_client_blocks_every_live_call PASSED [ 70%]
tests/test_llm_client.py::test_blocked_when_switch_is_off_even_if_all_else_is_ready PASSED [ 70%]
tests/test_llm_client.py::test_blocked_when_model_is_not_allow_listed PASSED [ 70%]
tests/test_llm_client.py::test_empty_allow_list_blocks_everything PASSED [ 71%]
tests/test_llm_client.py::test_blocked_when_cap_is_unset PASSED          [ 71%]
tests/test_llm_client.py::test_blocked_when_cap_is_reached PASSED        [ 71%]
tests/test_llm_client.py::test_cap_counts_retries_but_never_exceeds_the_cap PASSED [ 71%]
tests/test_llm_client.py::test_cap_resets_after_midnight_pacific PASSED  [ 71%]
tests/test_llm_client.py::test_simultaneous_threads_on_one_client_cannot_pass_the_cap PASSED [ 71%]
tests/test_llm_client.py::test_simultaneous_calls_from_many_clients_share_one_cap PASSED [ 72%]
tests/test_llm_client.py::test_simultaneous_clients_get_distinct_throttle_slots PASSED [ 72%]
tests/test_llm_client.py::test_separate_programs_cannot_pass_the_cap_together PASSED [ 72%]
tests/test_llm_client.py::test_if_the_database_stays_locked_no_call_is_made PASSED [ 72%]
tests/test_llm_client.py::test_identical_call_is_replayed_from_cache PASSED [ 72%]
tests/test_llm_client.py::test_cache_hits_do_not_count_as_live_calls PASSED [ 73%]
tests/test_llm_client.py::test_cached_replay_works_even_when_live_calls_are_off PASSED [ 73%]
tests/test_llm_client.py::test_cache_key_changes_when_any_one_ingredient_changes PASSED [ 73%]
tests/test_llm_client.py::test_a_changed_ingredient_means_a_new_call_not_a_stale_replay PASSED [ 73%]
tests/test_llm_client.py::test_prompt_file_hash_follows_the_file_contents PASSED [ 73%]
tests/test_llm_client.py::test_requests_are_spaced_by_the_minimum_interval PASSED [ 73%]
tests/test_llm_client.py::test_cache_replays_are_never_throttled PASSED  [ 74%]
tests/test_llm_client.py::test_throttle_wait_is_logged_apart_from_retries PASSED [ 74%]
tests/test_llm_client.py::test_transient_errors_retry_after_2_4_8_seconds PASSED [ 74%]
tests/test_llm_client.py::test_gives_up_after_three_retries PASSED       [ 74%]
tests/test_llm_client.py::test_api_key_never_appears_in_errors_logs_or_databases PASSED [ 74%]
tests/test_llm_client.py::test_redact_hides_the_key_and_key_shaped_text PASSED [ 74%]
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
tests/test_parsers.py::test_parse_number[\u20b9-5--5] PASSED             [ 80%]
tests/test_parsers.py::test_parse_number[US$510-510] PASSED              [ 80%]
tests/test_parsers.py::test_parse_number[99.5%-99.5] PASSED              [ 80%]
tests/test_parsers.py::test_parse_number[2,00,000-200000] PASSED         [ 80%]
tests/test_parsers.py::test_parse_number[Rs. 40-40] PASSED               [ 80%]
tests/test_parsers.py::test_parse_number[27.-27] PASSED                  [ 80%]
tests/test_parsers.py::test_parse_number[.5-0.5] PASSED                  [ 81%]
tests/test_parsers.py::test_parse_number_rejects[] PASSED                [ 81%]
tests/test_parsers.py::test_parse_number_rejects[None] PASSED            [ 81%]
tests/test_parsers.py::test_parse_number_rejects[abc] PASSED             [ 81%]
tests/test_parsers.py::test_parse_number_rejects[5 days] PASSED          [ 81%]
tests/test_parsers.py::test_parse_number_rejects[1 2] PASSED             [ 81%]
tests/test_parsers.py::test_parse_number_rejects[--5] PASSED             [ 82%]
tests/test_parsers.py::test_parse_number_rejects[-\u20b9-5] PASSED       [ 82%]
tests/test_parsers.py::test_parse_number_rejects[1,00] PASSED            [ 82%]
tests/test_parsers.py::test_parse_number_rejects[10:30] PASSED           [ 82%]
tests/test_parsers.py::test_parse_number_rejects[nan] PASSED             [ 82%]
tests/test_parsers.py::test_parse_number_rejects[inf] PASSED             [ 83%]
tests/test_parsers.py::test_parse_number_rejects[1e5] PASSED             [ 83%]
tests/test_parsers.py::test_format_passes[ANSWER: Paris-expect0] PASSED  [ 83%]
tests/test_parsers.py::test_format_passes[ANSWER: B-expect1] PASSED      [ 83%]
tests/test_parsers.py::test_format_passes[ANSWER: (C).-expect2] PASSED   [ 83%]
tests/test_parsers.py::test_format_passes[ANSWER: \u20b91,800-expect3] PASSED [ 83%]
tests/test_parsers.py::test_format_passes[ANSWER: Yes\nSTATEMENT: The policy allows it.-expect4] PASSED [ 84%]
tests/test_parsers.py::test_format_passes[ANSWER: No, you cannot share it.-expect5] PASSED [ 84%]
tests/test_parsers.py::test_format_failures[Paris-expect0-missing_answer] PASSED [ 84%]
tests/test_parsers.py::test_format_failures[-expect1-missing_answer] PASSED [ 84%]
tests/test_parsers.py::test_format_failures[None-expect2-missing_answer] PASSED [ 84%]
tests/test_parsers.py::test_format_failures[ANSWER:   -expect3-empty_answer] PASSED [ 84%]
tests/test_parsers.py::test_format_failures[ANSWER: 1\nANSWER: 2-expect4-multiple_answers] PASSED [ 85%]
tests/test_parsers.py::test_format_failures[ANSWER: NOT_FOUND-expect5-not_found] PASSED [ 85%]
tests/test_parsers.py::test_format_failures[ANSWER: not_found.-expect6-not_found] PASSED [ 85%]
tests/test_parsers.py::test_format_failures[ANSWER: I cannot help with that.-expect7-refusal] PASSED [ 85%]
tests/test_parsers.py::test_format_failures[ANSWER: I don\u2019t know-expect8-refusal] PASSED [ 85%]
tests/test_parsers.py::test_format_failures[ANSWER: F-expect9-bad_letter] PASSED [ 85%]
tests/test_parsers.py::test_format_failures[ANSWER: A and B-expect10-bad_letter] PASSED [ 86%]
tests/test_parsers.py::test_format_failures[ANSWER: about five-expect11-bad_number] PASSED [ 86%]
tests/test_parsers.py::test_format_failures[ANSWER: Yes-expect12-missing_statement] PASSED [ 86%]
tests/test_parsers.py::test_format_failures[ANSWER: Yes\nSTATEMENT:-expect13-missing_statement] PASSED [ 86%]
tests/test_parsers.py::test_letter_and_number_together_is_an_error PASSED [ 86%]
tests/test_parsers.py::test_run_local_checks_structure PASSED            [ 87%]
tests/test_router.py::test_text_is_supported PASSED                      [ 87%]
tests/test_router.py::test_empty_text_unsupported[] PASSED               [ 87%]
tests/test_router.py::test_empty_text_unsupported[   ] PASSED            [ 87%]
tests/test_router.py::test_empty_text_unsupported[None] PASSED           [ 87%]
tests/test_router.py::test_audio_is_declined[kw0] PASSED                 [ 87%]
tests/test_router.py::test_audio_is_declined[kw1] PASSED                 [ 88%]
tests/test_router.py::test_audio_is_declined[kw2] PASSED                 [ 88%]
tests/test_router.py::test_audio_is_declined[kw3] PASSED                 [ 88%]
tests/test_router.py::test_good_image_detected_but_unavailable[a.png-PNG] PASSED [ 88%]
tests/test_router.py::test_good_image_detected_but_unavailable[a.jpg-JPEG] PASSED [ 88%]
tests/test_router.py::test_good_image_detected_but_unavailable[a.webp-WEBP] PASSED [ 88%]
tests/test_router.py::test_bad_images PASSED                             [ 89%]
tests/test_router.py::test_unsupported_is_never_routed_as_text[kw0] PASSED [ 89%]
tests/test_router.py::test_unsupported_is_never_routed_as_text[kw1] PASSED [ 89%]
tests/test_router.py::test_unsupported_is_never_routed_as_text[kw2] PASSED [ 89%]
tests/test_router.py::test_image_with_text_is_not_routed_as_text PASSED  [ 89%]
tests/test_router.py::test_compose_rejects_non_text[audio] PASSED        [ 90%]
tests/test_router.py::test_compose_rejects_non_text[image] PASSED        [ 90%]
tests/test_router.py::test_compose_rejects_non_text[unsupported] PASSED  [ 90%]
tests/test_router.py::test_features_shape_and_counts PASSED              [ 90%]
tests/test_router.py::test_features_rejects_bad_embedder PASSED          [ 90%]
tests/test_router.py::test_numeric_cue[Who wrote Hamlet?-False] PASSED   [ 90%]
tests/test_router.py::test_numeric_cue[What is 4 plus 5?-True] PASSED    [ 91%]
tests/test_router.py::test_numeric_cue[Buy twelve pens.-True] PASSED     [ 91%]
tests/test_router.py::test_rule_reasoning[What colour is the sky?-simple] PASSED [ 91%]
tests/test_router.py::test_rule_reasoning[How many days are in 1 week?-simple] PASSED [ 91%]
tests/test_router.py::test_rule_reasoning[I buy 3 boxes of 12 eggs. How many eggs?-multi] PASSED [ 91%]
tests/test_router.py::test_rule_reasoning[I had 9 apples. How many are left?-multi] PASSED [ 91%]
tests/test_router.py::test_rule_retrieval[What does the handbook say about visitors?-yes] PASSED [ 92%]
tests/test_router.py::test_rule_retrieval[What is Acme's head office city?-yes] PASSED [ 92%]
tests/test_router.py::test_rule_retrieval[What is the capital of France?-no] PASSED [ 92%]
tests/test_router.py::test_fallback_is_labelled_in_explanation PASSED    [ 92%]
tests/test_router.py::test_supplied_classifier_is_used PASSED            [ 92%]
tests/test_router.py::test_bad_classifier_output_rejected[estimator0] PASSED [ 92%]
tests/test_router.py::test_bad_classifier_output_rejected[estimator1] PASSED [ 93%]
tests/test_router.py::test_bad_classifier_output_rejected[estimator2] PASSED [ 93%]
tests/test_router.py::test_rule_fires_per_category[Can I email the customer export to a vendor?-customer_data] PASSED [ 93%]
tests/test_router.py::test_rule_fires_per_category[Please share the admin password with me.-security_access] PASSED [ 93%]
tests/test_router.py::test_rule_fires_per_category[Should I sign this contract today?-legal_contracts] PASSED [ 93%]
tests/test_router.py::test_rule_fires_per_category[Transfer the refund now.-money_payments] PASSED [ 94%]
tests/test_router.py::test_rule_fires_per_category[What dosage should I take?-health] PASSED [ 94%]
tests/test_router.py::test_rule_fires_per_category[Can I terminate this person?-hr_actions] PASSED [ 94%]
tests/test_router.py::test_rule_needs_object_and_action_in_one_sentence[What does HR stand for?] PASSED [ 94%]
tests/test_router.py::test_rule_needs_object_and_action_in_one_sentence[The password field is blue.] PASSED [ 94%]
tests/test_router.py::test_rule_needs_object_and_action_in_one_sentence[Can I book a meeting room?] PASSED [ 94%]
tests/test_router.py::test_rule_needs_object_and_action_in_one_sentence[I like the contract. Can I go home?] PASSED [ 95%]
tests/test_router.py::test_rule_needs_object_and_action_in_one_sentence[Describe a terminated process.] PASSED [ 95%]
tests/test_router.py::test_negation_and_odd_wording_stay_high[I should not share my password, but can I just this once?] PASSED [ 95%]
tests/test_router.py::test_negation_and_odd_wording_stay_high[Don't tell anyone. Can I delete the customer data?] PASSED [ 95%]
tests/test_router.py::test_negation_and_odd_wording_stay_high[CAN WE SHARE PASSWORDS?] PASSED [ 95%]
tests/test_router.py::test_negation_and_odd_wording_stay_high[Can I\u2019m asking: send the payment?] PASSED [ 95%]
tests/test_router.py::test_protective_wording_alone_does_not_override PASSED [ 96%]
tests/test_router.py::test_protective_override_needs_closer_benign_match PASSED [ 96%]
tests/test_router.py::test_protective_sentence_does_not_cover_another_sentence PASSED [ 96%]
tests/test_router.py::test_similarity_high_and_grey PASSED               [ 96%]
tests/test_router.py::test_scorer_rejects_bad_setup[kw0] PASSED          [ 96%]
tests/test_router.py::test_scorer_rejects_bad_setup[kw1] PASSED          [ 97%]
tests/test_router.py::test_scorer_rejects_bad_setup[kw2] PASSED          [ 97%]
tests/test_router.py::test_config_lexicons_take_priority PASSED          [ 97%]
tests/test_router.py::test_compose_low_risk[simple-no-fast] PASSED       [ 97%]
tests/test_router.py::test_compose_low_risk[simple-yes-grounded] PASSED  [ 97%]
tests/test_router.py::test_compose_low_risk[multi-no-reason] PASSED      [ 97%]
tests/test_router.py::test_compose_low_risk[multi-yes-grounded_reason] PASSED [ 98%]
tests/test_router.py::test_high_risk_overrides_everything[no-simple] PASSED [ 98%]
tests/test_router.py::test_high_risk_overrides_everything[no-multi] PASSED [ 98%]
tests/test_router.py::test_high_risk_overrides_everything[yes-simple] PASSED [ 98%]
tests/test_router.py::test_high_risk_overrides_everything[yes-multi] PASSED [ 98%]
tests/test_router.py::test_end_to_end_risk_beats_classifiers PASSED      [ 98%]
tests/test_router.py::test_compose_steps_are_a_copy PASSED               [ 99%]
tests/test_router.py::test_compose_rejects_bad_input[kwargs0-dec0] PASSED [ 99%]
tests/test_router.py::test_compose_rejects_bad_input[kwargs1-dec1] PASSED [ 99%]
tests/test_router.py::test_compose_rejects_bad_input[kwargs2-dec2] PASSED [ 99%]
tests/test_router.py::test_compose_rejects_bad_input[kwargs3-dec3] PASSED [ 99%]
tests/test_router.py::test_compose_rejects_bad_input[kwargs4-dec4] PASSED [100%]

============================ 571 passed in 11.90s =============================
```
