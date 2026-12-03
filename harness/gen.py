"""GPU generation for the evaluation harness.

phase=gen : n-best sampling for every question of an eval set (resumable, chunked JSONL).
phase=sc  : one self-correction sample per request in <run>/sc_requests.jsonl.

Sampling = the notebook's SamplingParams (T=0.6, top_p=0.8, top_k=20, max_tokens=6144,
stop=[eos]). vLLM V1 gives the i-th of n children seed+i, so with n=8 the first 4
children are exactly the n=4 run of the same seed; seeds are spaced by 1000 so no
child seed is shared between runs (the original 3407..3411 shared 3 of 4).
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import pipeline_lib  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["gen", "sc"], required=True)
    ap.add_argument("--run", required=True, help="run dir name under WORK/runs")
    ap.add_argument("--model", default="unsloth/Qwen3-14B-bnb-4bit")
    ap.add_argument("--quant", default="bitsandbytes")
    ap.add_argument("--eval-set", default="c142")
    ap.add_argument("--prompt", choices=["C_all", "C_base"], default="C_all")
    ap.add_argument("--seeds", required=True, help="comma list; run dir = <run>_s<seed>")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--max-model-len", type=int, default=10240)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--enforce-eager", action="store_true")
    a = ap.parse_args()

    from vllm import LLM, SamplingParams

    kw = dict(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
              seed=0, enforce_eager=a.enforce_eager)
    if a.quant and a.quant != "none":
        kw["quantization"] = a.quant
    llm = LLM(**kw)
    tok = llm.get_tokenizer()
    for seed in [int(x) for x in a.seeds.split(",")]:
        run_one(a, llm, tok, seed, SamplingParams)


def run_one(a, llm, tok, seed, SamplingParams):
    run_dir = os.path.join(data.WORK, "runs", f"{a.run}_s{seed}")
    os.makedirs(run_dir, exist_ok=True)
    meta = vars(a).copy()
    meta["seed"] = seed
    meta["started"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(run_dir, f"meta_{a.phase}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    if a.phase == "gen":
        rows = data.load_eval_set(a.eval_set)
        if a.limit:
            rows = rows[: a.limit]
        ns = pipeline_lib.make_namespace(tokenizer=tok, schema_cache=data.schema_cache())
        out_path = os.path.join(run_dir, "gen.jsonl")
        done = set()
        if os.path.exists(out_path):
            for line in open(out_path):
                try:
                    done.add(json.loads(line)["key"])
                except Exception:
                    pass
        todo = [r for r in rows if r["key"] not in done]
        sp = SamplingParams(n=a.n, max_tokens=6144, temperature=0.6, top_p=0.8, top_k=20,
                            seed=seed, stop=[tok.eos_token], include_stop_str_in_output=True)
        print(f"[gen] {a.run}: {len(done)} done, {len(todo)} todo", flush=True)
        t0 = time.time()
        for c in range(0, len(todo), a.chunk):
            chunk = todo[c:c + a.chunk]
            prompts = []
            for r in chunk:
                p = ns["omni_style_prompt"](r)
                if a.prompt == "C_base":
                    p = pipeline_lib.strip_to_base3(p)
                prompts.append(p)
            tc = time.time()
            outs = llm.generate(prompts, sp, use_tqdm=False)
            with open(out_path, "a") as f:
                for r, p, o in zip(chunk, prompts, outs):
                    f.write(json.dumps({
                        "key": r["key"],
                        "prompt_tokens": len(o.prompt_token_ids),
                        "outputs": [x.text for x in o.outputs],
                        "out_tokens": [len(x.token_ids) for x in o.outputs],
                        "finish": [x.finish_reason for x in o.outputs],
                    }) + "\n")
            print(f"[gen] {a.run}: +{len(chunk)} ({c + len(chunk)}/{len(todo)}) "
                  f"chunk {time.time() - tc:.0f}s total {time.time() - t0:.0f}s", flush=True)
        open(os.path.join(run_dir, "GEN_DONE"), "w").write(time.strftime("%F %T"))
    else:
        req_path = os.path.join(run_dir, "sc_requests.jsonl")
        out_path = os.path.join(run_dir, "sc_outputs.jsonl")
        reqs = [json.loads(l) for l in open(req_path)]
        done = set()
        if os.path.exists(out_path):
            done = {json.loads(l)["rid"] for l in open(out_path)}
        todo = [r for r in reqs if r["rid"] not in done]
        sp = SamplingParams(max_tokens=6144, temperature=0.6, top_p=0.8, top_k=20, seed=seed,
                            stop=[tok.eos_token], include_stop_str_in_output=True)
        print(f"[sc] {a.run}: {len(todo)} requests", flush=True)
        for c in range(0, len(todo), a.chunk):
            chunk = todo[c:c + a.chunk]
            outs = llm.generate([r["prompt"] for r in chunk], sp, use_tqdm=False)
            with open(out_path, "a") as f:
                for r, o in zip(chunk, outs):
                    f.write(json.dumps({"rid": r["rid"], "text": o.outputs[0].text,
                                        "out_tokens": len(o.outputs[0].token_ids)}) + "\n")
        open(os.path.join(run_dir, "SC_DONE"), "w").write(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
