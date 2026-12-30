# Evaluation harness

A controlled re-evaluation of the training-free pipeline in `notebooks/`. It runs the
pipeline's own code (cells 6–9 of
`notebooks/03_component_ablation_5seed/ablation_5seed_full_pipeline.ipynb`, extracted
verbatim into `notebook_cells.json`) under a protocol designed to separate real effects
from sampling noise and label noise.

## What it does differently from the notebooks

- **One sampling pass, all arms.** For each question and seed it draws `n=8` samples once.
  Voting width `k ∈ {1,2,4,8}` uses the first `k`, and fuzzy repair on/off × self-correction
  on/off are all scored from those same samples. Every component comparison is therefore
  paired question by question.
- **Non-overlapping seeds.** vLLM gives the i-th of `n` children seed `s+i`, so the notebook's
  seeds 3407…3411 shared most child seeds. The harness uses 3407, 4407, …, 7407.
- **Question-level statistics.** Mean ± std across seeds, a 95% bootstrap interval over
  questions, and an exact sign test on per-question, seed-averaged differences.
- **Several gold versions for the same predictions.** System behaviour (voting,
  self-correction triggers) always uses the evaluation set's own database. With `--gold`,
  only the scoring re-executes the chosen SQL against another gold:
  - corrected subsets (`c142` = `c100` + `c42`): `default` = corrected gold,
    `orig` = BIRD dev (`dev.json`) gold on the original databases;
  - Arcwise (`aw498`): `default` = Arcwise-corrected SQL, `mini` = the SQL it replaced
    (same wording, so a label-only contrast), `orig` = `dev.json` SQL (an earlier release;
    wording differs on some questions).
- **Execution.** Same 5 s budget and error strings as the notebook, enforced with a SQLite
  progress handler on a read-only connection.

## Files

| File | Role |
|---|---|
| `pipeline_lib.py`, `notebook_cells.json` | the notebook's helpers and prompts, `exec`'d as-is |
| `data.py` | evaluation sets: `c142`/`c100`/`c42`, `heldout` (1,394 BIRD dev questions not in the corrected subset), `aw498` |
| `gen.py` | GPU sampling (`--phase gen`) and self-correction (`--phase sc`) with vLLM |
| `evaluate.py` | CPU execution, voting, fuzzy repair, scoring (`--stage a` before SC, `--stage b` after) |
| `job.sh`, `queue.sh` | one configuration end to end; a resumable per-GPU job queue |
| `analyze.py` | aggregates runs into `analysis.json` (arms, voting curve, paired tests, label table) |
| `make_tex.py` | LaTeX tables and figures from `analysis.json`, the RSI trajectories and `rsi/reeval.jsonl` |
| `rsi_loop.py` | error-driven self-improvement of the instruction block, one loop per feedback gold |
| `rsi_reeval.py` | re-scores initial and final instruction blocks with fresh seeds (removes the loop's selection bias) |
| `fuzzy_gold_probe.py` | applies value repair to the gold SQL to measure how often it breaks a correct query |
| `label_provenance.py`, `arcwise_strata.py` | Arcwise gold versions: result differences and accuracy by stratum |
| `directive_by_gold.py`, `directive_interaction.py` | directive effect under each gold, and its interaction test |
| `model_by_gold.py` | model comparisons (8B/14B/32B, OmniSQL) under each gold, and the gold × model interaction |

## Setup

```bash
pip install -r harness/requirements.txt   # tested: Python 3.10, vLLM 0.19.1, one 32 GB GPU
```

Data goes under `data/` (see `data/README.md`), or point `TFSQL_DATA` elsewhere:

```
data/dev/dev_20240627/dev.json
data/dev/dev_20240627/dev_databases/dev_databases/<db_id>/<db_id>.sqlite
data/dev_corrected/dev_dataset_indexed.json, gold_results.json, bird_schema_cache.json
data/dev_corrected/dev_databases/<db_id>/<db_id>.sqlite     # or set CORR_DB_ROOT
data/arcwise/arcwise_plat_sql_only_with_diff.json            # Arcwise-Plat-SQL release
data/arcwise/arcwise_plat_full_with_diff.json                # (Jin et al., 2026)
```

Outputs go to `work/` (override with `TFSQL_WORK`). Set `PY` to choose the interpreter. The outputs behind the paper are in `../harness_results/`.

## Running

```bash
# job.sh RUN_PREFIX EVAL_SET PROMPT SEEDS N GPU MODEL QUANT TOKENIZER [gen.py args]
harness/job.sh q14_call_c142 c142 C_all 3407,4407,5407,6407,7407 8 0 \
  unsloth/Qwen3-14B-bnb-4bit bitsandbytes unsloth/Qwen3-14B-bnb-4bit --chunk 142
harness/job.sh q14_cbase_c142 c142 C_base 3407,4407,5407,6407,7407 8 0 \
  unsloth/Qwen3-14B-bnb-4bit bitsandbytes unsloth/Qwen3-14B-bnb-4bit --chunk 142
python harness/analyze.py            # -> work/analysis.json

# self-improvement loops (one per feedback gold), then the unbiased re-evaluation
python harness/rsi_loop.py --feedback corr --rounds 8
python harness/rsi_loop.py --feedback mini --rounds 8
python harness/rsi_reeval.py --loops corr,mini
```

`C_all` is the full 19-instruction prompt; `C_base` keeps only the three base instructions.
Run names encode the model, prompt and set: the analysis scripts expect the prefixes above
(`q14_*`, `q8_*`, `q32_*`, `om14_*`; suffix `_c142`, `_ho`, `_aw`).

## Reproducibility notes

- Generation is deterministic given the model, vLLM version, seed and prompt; scoring of a
  given `gen.jsonl` is deterministic **except** for the 5 s execution timeout, which is wall
  clock. Re-scoring two finished runs on the same machine changed one question in each: a
  candidate that had timed out under heavy load now finished. In one run this changed only
  a vote count; in the other it changed that question's score at voting widths 1 and 2.
- `rsi_loop.py` filters proposed directives that name a table of any BIRD dev database. It
  does not filter column values, and accepted proposals can quote values seen in the
  failures shown to the model.
