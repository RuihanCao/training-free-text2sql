"""Unbiased re-evaluation of self-improvement loops on the evaluation half E.

The loop accepts candidates on ONE sample per question, so its own trajectory is biased
upwards (winner's curse). Here the initial instruction block (BASE3) and every loop's final
block are sampled afresh, with seeds never used in the loop, n samples per question, and
scored under all three gold versions. Writes per-question sample outcomes.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import pipeline_lib  # noqa: E402
from rsi_loop import GOLDCOL, GOLDS, build_prompt, split_halves  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loops", default="orig,corr,mini")  # dirs rsi/rsi_<loop>_s3407
    ap.add_argument("--seeds", default="8407,9407")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--model", default="unsloth/Qwen3-14B-bnb-4bit")
    ap.add_argument("--quant", default="bitsandbytes")
    a = ap.parse_args()
    blocks = {"base3": list(pipeline_lib.BASE3)}
    for lp in a.loops.split(","):
        p = os.path.join(data.WORK, "rsi", f"rsi_{lp}_s3407", "final.json")
        if not os.path.exists(p):
            print("missing", p); continue
        blocks[lp] = json.load(open(p))["final_instr"]
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, quantization=a.quant if a.quant != "none" else None,
              max_model_len=12288, gpu_memory_utilization=0.90, seed=0)
    tok = llm.get_tokenizer()
    ns = pipeline_lib.make_namespace(tokenizer=tok, schema_cache=data.schema_cache())
    rows = data.load_eval_set("aw498")
    _, E = split_halves(rows)
    golds = {g: {r["key"]: ns["execute_sql"](r["db"], r[GOLDCOL[g]], timeout_s=120) for r in E} for g in GOLDS}
    path = os.path.join(data.WORK, "rsi", "reeval.jsonl")
    seeds = [int(x) for x in a.seeds.split(",")]
    have = {}
    if os.path.exists(path):  # resumable / shareable across processes: skip complete blocks
        for l in open(path):
            try:
                x = json.loads(l)
            except Exception:
                continue
            have[x["block"]] = have.get(x["block"], 0) + 1
    out = open(path, "a")
    for name, instr in blocks.items():
        if have.get(name, 0) >= len(E) * a.n * len(seeds):
            print("[reeval]", name, "already done", flush=True)
            continue
        if have.get(name):
            print("[reeval]", name, "partial; refusing to mix", flush=True)
            continue
        try:  # claim the block so concurrent processes (different GPUs) split the work
            os.close(os.open(os.path.join(data.WORK, "rsi", f"reeval_claim_{name}"), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            print("[reeval]", name, "claimed by another process", flush=True)
            continue
        rec = []
        prompts = [build_prompt(ns, r, instr) for r in E]
        for seed in seeds:
            sp = SamplingParams(n=a.n, max_tokens=6144, temperature=0.6, top_p=0.8, top_k=20, seed=seed,
                                stop=[tok.eos_token], include_stop_str_in_output=True)
            for r, o in zip(E, llm.generate(prompts, sp, use_tqdm=False)):
                for j, c in enumerate(o.outputs):
                    sql = ns["clean_sql"](c.text)
                    res = ns["execute_sql"](r["db"], sql)
                    ok = {g: (not isinstance(golds[g][r["key"]], str)) and bool(ns["execution_match"](res, golds[g][r["key"]])) for g in GOLDS}
                    rec.append(json.dumps({"block": name, "seed": seed, "j": j, "key": r["key"], "sql": sql, "ok": ok}))
        out.write("\n".join(rec) + "\n")  # one write per complete block
        out.flush()
        print("[reeval]", name, "done", flush=True)
    out.close()


if __name__ == "__main__":
    main()
