# Paper sources

| Folder | What it is | PDF |
|---|---|---|
| `pvldb/` | **Current manuscript**, prepared for PVLDB (Experiment, Analysis & Benchmark track): *What Do Inference-Time Components and Self-Derived Prompts Really Buy in Text-to-SQL? A Label- and Variance-Aware Study* | [`pvldb/main.pdf`](pvldb/main.pdf) (9 pages) |
| `eswa_v4/` | Earlier intermediate revision of the ESWA submission. Kept for reference only; superseded by `pvldb/` | [`eswa_v4/main_v4.pdf`](eswa_v4/main_v4.pdf) (25 pages) |

## `pvldb/`

- `main.tex`: the manuscript (`acmart` `sigconf`, with `pvldb.sty`); `refs.bib`: references.
- `generated/`: every result table and figure in §5, written by `harness/make_tex.py` from the
  harness outputs. Do not edit these by hand. Regenerate them instead:

  ```bash
  python harness/make_tex.py harness_results/analysis.json harness_results/rsi paper/pvldb/generated
  ```

  Some numbers quoted in the running text come from `harness_results/model_by_gold.json` and
  `harness/arcwise_strata.py` (see `harness/README.md`).
- `paper_figures/fig1_pipeline.pdf`: the pipeline overview figure.

**Build.** Overleaf: upload the `pvldb/` folder as a project (New Project → Upload Project) and
compile with pdfLaTeX + BibTeX. Locally: `cd paper/pvldb && bash build.sh`. `build.sh` turns off
microtype font expansion because some TeX installs lack scalable versions of the ACM fonts. A full
TeX Live / Overleaf build does not need this, and its line breaks may differ slightly.

## `eswa_v4/`

A self-contained `article` document: TikZ/pgfplots figures inline and an inline bibliography. It
builds with `pdflatex main_v4.tex` run twice. It is a work-in-progress draft. Two table
references (`tab:reest`, `tab:scale`) point to tables that were moved into the PVLDB manuscript,
and they print as "??".
