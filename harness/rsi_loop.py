"""Controlled error-driven self-improvement loop (training-free 'RSI' on the instruction block).

The model improves its OWN prompt from its OWN failures; no weights change. Two arms differ
only in which gold labels provide the feedback:
    --feedback corr : Arcwise-Plat-SQL expert-corrected gold SQL (Jin et al., 2026)
    --feedback mini : the SQL those corrections replaced (label-only "before", same wording)
    --feedback dev  : dev_20240627 dev.json SQL (an earlier release; wording may differ)
(The first run, rsi_orig_s3407, predates this split and used the dev.json SQL.)
Data: the 498 Arcwise questions, split in two halves stratified by database:
    D (derivation): failures are shown to the model; acceptance is decided here
    E (evaluation): never shown; scored under BOTH golds every round (logging only)

Round r:  sample K failures of the incumbent block I on D (under the feedback gold) ->
          the same model proposes 1-3 schema-agnostic directives -> candidate I' = I + new ->
          generate on D u E -> accept I' iff EX_D(I') > EX_D(I) under the feedback gold.
Generation = bare n=1 sampling (T=0.6, top_p=0.8, top_k=20, fixed seed), no voting /
fuzzy / self-correction, so each round is cheap and deterministic given the prompt.
"""
import argparse
import json
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import pipeline_lib  # noqa: E402

GOLDCOL = {"corr": "SQL", "mini": "SQL_mini", "dev": "SQL_dev"}
GOLDS = tuple(GOLDCOL)

REFLECT = """You are improving the instruction list of a Text-to-SQL system that answers questions over SQLite databases.
Below are the CURRENT INSTRUCTIONS, followed by {k} questions the system answered INCORRECTLY. For each failure you see the question, the system's SQL and a preview of its result, and the REFERENCE SQL with a preview of its result.

CURRENT INSTRUCTIONS:
{instr}

FAILURES:
{failures}

Task: propose between 1 and 3 NEW instructions that would prevent the most common, recurring kinds of mistakes above in FUTURE questions on OTHER databases.
Rules:
- Each instruction must be general: do NOT mention any specific table, column, value, or database.
- Do not repeat or paraphrase an existing instruction.
- Each instruction is a single line starting with "- ".
Output ONLY the new instruction lines inside a code block:
```
- ...
```"""


def split_halves(rows, seed=3407):
    by_db = {}
    for r in rows:
        by_db.setdefault(r["db_id"], []).append(r)
    D, E = [], []
    rng = random.Random(seed)
    for db in sorted(by_db):
        qs = sorted(by_db[db], key=lambda r: r["question_id"])
        rng.shuffle(qs)
        for i, r in enumerate(qs):
            (D if i % 2 == 0 else E).append(r)
    return D, E


def build_prompt(ns, row, instr_lines):
    p = ns["omni_style_prompt"](row)
    head, sep, rest = p.partition("Instructions:\n")
    _, sep2, tail = rest.partition("\n\nOutput Format:")
    return head + sep + "\n".join(instr_lines) + sep2 + tail


def preview(res, n=3):
    if isinstance(res, str):
        return res[:160]
    rows = list(res)[:n]
    s = repr(rows)
    return (s[:200] + " ...") if len(s) > 200 else s + f" ({len(res)} rows)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feedback", choices=["corr", "mini", "dev"], required=True)
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--model", default="unsloth/Qwen3-14B-bnb-4bit")
    ap.add_argument("--quant", default="bitsandbytes")
    ap.add_argument("--max-model-len", type=int, default=12288)
    a = ap.parse_args()
    out_dir = os.path.join(data.WORK, "rsi", f"rsi_{a.feedback}_s{a.seed}")
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "trajectory.jsonl"), "a")

    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, quantization=a.quant if a.quant != "none" else None,
              max_model_len=a.max_model_len, gpu_memory_utilization=0.90, seed=0)
    tok = llm.get_tokenizer()
    ns = pipeline_lib.make_namespace(tokenizer=tok, schema_cache=data.schema_cache())
    rows = data.load_eval_set("aw498")
    D, E = split_halves(rows)
    json.dump({"D": [r["key"] for r in D], "E": [r["key"] for r in E]},
              open(os.path.join(out_dir, "split.json"), "w"))
    tables = set()
    for ddl in data.schema_cache().values():
        tables |= {t.lower() for t in re.findall(r"CREATE TABLE\s+(?:main\.)?[`\"]?(\w+)", ddl)}

    # gold under both conventions (executed on the original dev DBs)
    golds = {}
    for g in GOLDS:
        golds[g] = {}
        for r in rows:
            sql = r[GOLDCOL[g]]
            golds[g][r["key"]] = ns["execute_sql"](r["db"], sql, timeout_s=120)
    gsql = {g: {r["key"]: r[GOLDCOL[g]] for r in rows} for g in GOLDS}

    sp = SamplingParams(n=1, max_tokens=6144, temperature=0.6, top_p=0.8, top_k=20, seed=a.seed,
                        stop=[tok.eos_token], include_stop_str_in_output=True)

    def run_block(instr):
        prompts = [build_prompt(ns, r, instr) for r in D + E]
        outs = llm.generate(prompts, sp, use_tqdm=False)
        per = {}
        for r, o in zip(D + E, outs):
            sql = ns["clean_sql"](o.outputs[0].text)
            res = ns["execute_sql"](r["db"], sql)
            per[r["key"]] = {"sql": sql, "res": res,
                             **{g: (not isinstance(golds[g][r["key"]], str)) and bool(ns["execution_match"](res, golds[g][r["key"]]))
                                for g in GOLDS}}
        def ex(split, g):
            return sum(per[r["key"]][g] for r in split) / len(split)
        return per, {f"{s}_{g}": ex(split, g) for s, split in (("D", D), ("E", E)) for g in GOLDS}

    def dump_per(rd, per):
        with open(os.path.join(out_dir, "per_question.jsonl"), "a") as f:
            f.write(json.dumps({"round": rd, "sql": {k: v["sql"] for k, v in per.items()},
                                "ok": {g: [k for k, v in per.items() if v[g]] for g in GOLDS}}) + "\n")

    incumbent = list(pipeline_lib.BASE3)
    t0 = time.time()
    per, sc = run_block(incumbent)
    dump_per(0, per)
    log.write(json.dumps({"round": 0, "accepted": True, "instr": incumbent, "scores": sc, "t": time.time() - t0}) + "\n")
    log.flush()
    print(f"[rsi {a.feedback}] round 0 {sc}", flush=True)
    rng = random.Random(a.seed)
    fb = a.feedback
    for rd in range(1, a.rounds + 1):
        fails = [r for r in D if not per[r["key"]][fb]]
        pick = rng.sample(fails, min(a.k, len(fails)))
        ftxt = "\n\n".join(
            f"[{i+1}] Question: {r['question']}\nEvidence: {r['evidence']}\n"
            f"System SQL: {per[r['key']]['sql']}\nSystem result: {preview(per[r['key']]['res'])}\n"
            f"Reference SQL: {gsql[fb][r['key']]}\nReference result: {preview(golds[fb][r['key']])}"
            for i, r in enumerate(pick))
        msg = REFLECT.format(k=len(pick), instr="\n".join(incumbent), failures=ftxt)
        rp = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
        ro = llm.generate([rp], SamplingParams(n=1, max_tokens=6144, temperature=0.6, top_p=0.8, top_k=20,
                                                seed=a.seed + rd, stop=[tok.eos_token]), use_tqdm=False)
        text = ns["clean_sql"](ro[0].outputs[0].text)  # strips <think> and extracts the code block
        new = [l.strip() for l in text.splitlines() if l.strip().startswith("- ")][:3]
        new = [l for l in new if not any(re.search(rf"\b{re.escape(t)}\b", l.lower()) for t in tables)
               and l not in incumbent]
        if not new:
            log.write(json.dumps({"round": rd, "accepted": False, "reason": "no valid proposal",
                                  "raw": ro[0].outputs[0].text[-1500:]}) + "\n")
            log.flush()
            continue
        cand = incumbent + new
        t0 = time.time()
        cper, csc = run_block(cand)
        dump_per(rd, cper)
        acc = csc[f"D_{fb}"] > sc[f"D_{fb}"]
        log.write(json.dumps({"round": rd, "accepted": acc, "proposal": new, "instr": cand, "scores": csc,
                              "incumbent_scores": sc, "failures_shown": [r["key"] for r in pick],
                              "t": time.time() - t0}) + "\n")
        log.flush()
        print(f"[rsi {fb}] round {rd} {'ACCEPT' if acc else 'reject'} {csc}", flush=True)
        if acc:
            incumbent, per, sc = cand, cper, csc
    json.dump({"final_instr": incumbent, "final_scores": sc}, open(os.path.join(out_dir, "final.json"), "w"), indent=1)
    open(os.path.join(out_dir, "DONE"), "w").write(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
