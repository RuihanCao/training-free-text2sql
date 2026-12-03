# Results

Per-question outputs of every harness run in the paper, and the aggregates computed from them.
Everything here was produced by `harness/`. Raw generations (`gen.jsonl`, about 230 MB)
are not included.

| Path | Content |
|---|---|
| `analysis.json` | `harness/analyze.py` output: per-arm accuracy, voting curves, paired tests, directive comparison, label table |
| `model_by_gold.json` | `harness/model_by_gold.py` output: model comparisons under corrected and original gold, with the interaction |
| `runs/<run>_s<seed>/results.csv` | one row per question: correctness of every arm (`fz`/`raw` × `k1,k2,k4,k8` × `sc`/`nosc`), scored against the set's default gold |
| `runs/.../results_orig.csv` | same predictions scored against BIRD `dev.json` gold (`c142`, `aw498`) |
| `runs/.../results_mini.csv` | `aw498` only: scored against the SQL that the Arcwise correction replaced |
| `runs/.../summary*.json`, `meta_*.json` | per-run accuracy summary and the exact generation settings |
| `rsi/rsi_<gold>_s3407/` | self-improvement loops: `trajectory.jsonl` (every proposal, acceptance and score), `per_question.jsonl` (SQL and correct keys per round), `split.json` (D/E halves), `final.json` |
| `rsi/reeval.jsonl` | fresh-seed re-evaluation on E: one line per question × sample, correctness under each gold |

## Run names

`<model>_<prompt>_<set>`: `q8`/`q14`/`q32` = Qwen3-8B/14B/32B, `om14` = OmniSQL-14B;
`call` = all 19 instructions, `cbase` = the three base instructions;
`c142` = corrected subsets (keys `c0`–`c41` are Corr-42, `c42`–`c141` Corr-100),
`ho` = held-out BIRD dev, `aw` = Arcwise.

The loop `rsi_orig_s3407` predates the three-gold split: its feedback gold was `dev.json`,
and its trajectory reports `*_orig` (= `dev.json`) and `*_corr` scores only. In
`reeval.jsonl` its final block is `"block": "orig"`.
