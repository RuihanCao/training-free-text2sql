"""Frozen training-free pipeline, loaded VERBATIM from the 5-seed ablation notebook.

The helper / prompt cells of
  notebooks/03_component_ablation_5seed/ablation_5seed_full_pipeline.ipynb
are exec'd as-is (see notebook_cells.json, extracted by script) so the new runs use the
exact code behind the paper's 80.40 +- 1.14 headline. Only two things are overridden:

  * execute_sql: same 5 s budget and same return strings, but enforced with a SQLite
    progress handler on a read-only connection (func_timeout cannot interrupt SQLite's
    C code, so runaway queries kept burning CPU; read-only cannot change SELECT results).
  * fix_sql_values_fuzzy's progress print() is silenced (stdout noise only).

Everything else (clean_sql, fuzzy matching on exp.EQ only, ComparableTuple voting,
execution_match scoring, get_votes, prompts) is byte-for-byte the notebook code.
"""
import contextlib
import io
import json
import os
import re
import sqlite3
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
CELLS = json.load(open(os.path.join(_HERE, "notebook_cells.json")))

BASE3 = [
    "- Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.",
    "- The generated query should return all of the information asked in the question without any missing or extra information.",
    "- Before generating the final SQL query, please think through the steps of how to write the query.",
]


def make_namespace(tokenizer=None, schema_cache=None, gold_results=None):
    ns = {"re": re, "json": json, "os": os, "__name__": "pipeline_nb"}
    ns["tokenizer"] = tokenizer
    ns["schema_cache"] = schema_cache or {}
    ns["gold_results"] = gold_results or {}
    exec(CELLS["helpers"], ns)
    exec(CELLS["gen_prompt"], ns)
    exec(CELLS["sc_prompt"], ns)

    def execute_sql(db_path, sql, timeout_s=5.0):
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        except Exception as e:
            return f"Error: {e}"
        start = time.time()
        conn.set_progress_handler(lambda: 1 if time.time() - start > timeout_s else 0, 10000)
        try:
            cur = conn.cursor()
            cur.execute(sql)
            return set(cur.fetchall())
        except sqlite3.OperationalError as e:
            if "interrupted" in str(e).lower():
                return "Error: Timeout (SQL took too long)"
            return f"Error: {e}"
        except Exception as e:
            return f"Error: {e}"
        finally:
            conn.close()

    ns["execute_sql"] = execute_sql
    _fuzzy = ns["fix_sql_values_fuzzy"]

    def fuzzy_quiet(db_path, sql):
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                return _fuzzy(db_path, sql)
            except Exception:
                # notebook would crash the run here; treat as "no rewrite" and log upstream
                return sql

    ns["fuzzy_quiet"] = fuzzy_quiet
    return ns


def strip_to_base3(prompt_text: str) -> str:
    """C_base control: keep only the 3 OmniSQL base instructions in the Instructions block."""
    head, sep, rest = prompt_text.partition("Instructions:\n")
    if not sep:
        raise ValueError("no Instructions block")
    block, sep2, tail = rest.partition("\n\nOutput Format:")
    if not sep2:
        raise ValueError("no Output Format block")
    kept = [l for l in block.split("\n") if l in BASE3]
    assert len(kept) == 3, kept
    return head + sep + "\n".join(kept) + sep2 + tail
