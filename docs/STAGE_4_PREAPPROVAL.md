# Stage 4: items awaiting approval

3 December 2026. Drafted by Claude. Nothing below has been run or built.

## A. Dataset downloads

**Code fixed, never run.** `data_prep.download()` used `load_dataset`, which
downloads every file of a configuration, including the public ARC and GSM8K
test splits. It now fetches only the pinned files below and rejects a wrong
size. After approval, `python data_prep.py download --confirm` and the `curl`
commands below fetch the same files; use one or the other.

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

## B. Preparatory steps 1 to 4 (implemented 3 December 2026)

All tests use synthetic data and fake components.

**Step 1: human review gate and safe download (`data_prep.py`, `config.py`)**
- `download()` fetches only the files above, at the pinned revisions.
- A `review-sheet` command writes candidates to `data/review/` with an empty
  decision column. The high-risk and benign sheet omits Claude's labels.
- Calibration admits a public item only with the author's `approve` and a
  matching content hash. Rejected items are replaced in seeded order.
- The exact 150 requirement stays: a shortfall stops the build and is reported.
- Tests: unapproved, rejected and edited items are refused.

**Step 2: records with provenance (`executor.py`, `config.py`)**
- `reliability.json` carries model IDs, prompt hashes, a settings hash,
  knowledge-base and classifier hashes, an items hash and the date.
- Missing or mismatched provenance counts as insufficient data.
- Existing tests that write bare records must be updated to add provenance.
- Tests: each kind of mismatch blocks acceptance.

**Step 3: calibration run (`executor.py`, `config.py`)**
- A separate function, off by default (`CALIBRATION_MODE_ENABLED = False`).
- Excludes the current item from the records that steer its path.
- Saves an answer at every stage where all checks pass.
- Never returns `ACCEPTED`. High risk always ends in `HUMAN_REVIEW`.
- Tests: leave-one-out arithmetic, every stage recorded, normal `run()`
  unchanged.

**Step 4: `evaluate.py` (new; the seventh module)**
- `calibrate-run`, `grading-sheet` (blind: no graph or path, shuffled) and
  `build-records`.
- Reads only the calibration split and refuses any path under `data/test/`.
- No `--final` command in this step.
- Automatic grading rules are checked against the specification and shown to
  the author before they are coded.
- Tests: counts and Wilson intervals from synthetic grades; test path refused.

## C. The high-risk 90% rule

The code compares **observed accuracy** (k/n) with 0.90. The Wilson interval
is shown but does not decide.

| Correct of n | Observed | 95% Wilson lower bound | Meets the current rule |
|---|---|---|---|
| 18 of 20 | 90% | 69.9% | yes |
| 19 of 20 | 95% | 76.4% | yes |
| 20 of 20 | 100% | 83.9% | yes |
| 27 of 30 | 90% | 74.4% | yes |
| 30 of 30 | 100% | 88.7% | yes |
| 35 of 35 | 100% | 90.1% | yes |

Observed accuracy is what happened on the sample. The lower bound is the low
end of the range of true rates reasonably consistent with that sample.
Requiring the lower bound to reach 90% needs at least 35 of 35. There are only
30 high-risk calibration items, so under that rule Sentinel could never
auto-accept.

Unchanged either way: Sentinel needs a real verifier pass, at least 20 cases
and no failed check; otherwise a person reviews. A record meeting the rule does
let a verified high-risk answer be accepted without a person.
