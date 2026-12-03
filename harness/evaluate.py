"""CPU evaluation for harness runs (notebook semantics, all arms from one sampling pass).

stage a : clean -> (raw | fuzzy) -> execute every candidate; replicate the notebook's
          dedupe + error filtering + result-based voting for k in {1,2,4,8} and for
          fuzzy ON/OFF; write sc_requests.jsonl for every winner that errored / was empty.
stage b : execute the self-correction outputs and score all arms -> results.csv, summary.json

Arms (k = number of the n sampled candidates that are voted on, in sampling order):
  fz_k{k}_sc   : full pipeline (fuzzy + voting + SC + fuzzy after SC)      == "Self Correction Fuzzy Correct"
  fz_k{k}_nosc : no self-correction                                        == "Fuzzy Correct"
  raw_k{k}_sc  : no fuzzy (vote raw, SC, no fuzzy after)                   == no-fuzzy nb "Self Correction Correct"
  raw_k{k}_nosc: neither                                                   == no-fuzzy nb "Raw Correct"
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402
import pipeline_lib  # noqa: E402

KS = (1, 2, 4, 8)
_NS = None


def _init():
    global _NS
    _NS = pipeline_lib.make_namespace()


def _status(res):
    if isinstance(res, str):
        return "err"
    return "empty" if len(res) == 0 else "ok"


def _cand_task(args):
    key, db, outputs, gold, sdb = args
    ns = _NS
    raws = [ns["clean_sql"](t) for t in outputs]
    info = {"key": key, "raw": [], "fz": []}
    t0 = time.time()
    for variant in ("raw", "fz"):
        cache, res_list = {}, []
        for r in raws:
            sql = r if variant == "raw" else ns["fuzzy_quiet"](db, r)
            if sql not in cache:
                cache[sql] = ns["execute_sql"](db, sql)
            res_list.append((sql, cache[sql]))
        n = len(res_list)
        eq = [[False] * n for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i <= j:
                    v = ns["execution_match"](res_list[i][1], res_list[j][1])
                    eq[i][j] = eq[j][i] = bool(v)
        for (sql, res) in res_list:
            st = _status(res)
            info[variant].append({
                "sql": sql, "st": st,
                "err": res if st == "err" else None,
                "correct": (not isinstance(gold, str)) and bool(ns["execution_match"](_sres(ns, sdb, db, sql, res), gold)),
                "strict": (not isinstance(gold, str)) and (lambda r_: (not isinstance(r_, str)) and r_ == gold)(_sres(ns, sdb, db, sql, res)),
            })
        info[variant + "_eq"] = eq
    # value rewrites only: compare fuzzy output to sqlglot round-trip of the raw SQL
    import sqlglot
    n_ch = 0
    for a_, b_ in zip(info["raw"], info["fz"]):
        try:
            rt = sqlglot.parse_one(a_["sql"], read="sqlite").sql(dialect="sqlite")
        except Exception:
            rt = a_["sql"]
        n_ch += int(b_["sql"] != rt and b_["sql"] != a_["sql"])
    info["n_fuzzy_changed"] = n_ch
    info["exec_s"] = time.time() - t0
    return info


def vote(cands, eq, k):
    """Replicates the notebook: dedupe by pred_sql (copies share result), drop errors,
    cluster by execution_match against each cluster's first member, stable sort by size,
    winner = first member of largest cluster; if all error -> candidates[0]."""
    idx = list(range(k))
    pool = [i for i in idx if cands[i]["st"] != "err"]
    if not pool:
        return idx[0], "All Error"
    clusters = []
    for i in pool:
        for c in clusters:
            if eq[i][c[0]]:
                c.append(i)
                break
        else:
            clusters.append([i])
    clusters.sort(key=len, reverse=True)
    return clusters[0][0], "Votes: " + ", ".join(str(len(c)) for c in clusters)


def _sres(ns, sdb, db, sql, res, _cache={}):
    """result used for scoring: same as the system's result unless scoring on another DB."""
    if sdb == db:
        return res
    k = (sdb, sql)
    if k not in _cache:
        _cache[k] = ns["execute_sql"](sdb, sql)
    return _cache[k]


def _sc_task(args):
    rid, db, text, gold, sdb = args
    ns = _NS
    corr = ns["clean_sql"](text)
    fz = ns["fuzzy_quiet"](db, corr)
    r_raw = _sres(ns, sdb, db, corr, ns["execute_sql"](db, corr))
    r_fz = _sres(ns, sdb, db, fz, ns["execute_sql"](db, fz))
    if isinstance(gold, str):  # gold SQL itself failed: never count as correct
        return {"rid": rid, "raw_strict": False, "fz_strict": False,
                "raw_correct": False, "raw_st": _status(r_raw), "fz_correct": False,
                "fz_st": _status(r_fz), "fz_changed": fz != corr}
    return {"rid": rid,
            "raw_strict": (not isinstance(r_raw, str)) and r_raw == gold,
            "fz_strict": (not isinstance(r_fz, str)) and r_fz == gold,
            "raw_correct": bool(ns["execution_match"](r_raw, gold)), "raw_st": _status(r_raw),
            "fz_correct": bool(ns["execution_match"](r_fz, gold)), "fz_st": _status(r_fz),
            "fz_changed": fz != corr}


def gold_sets(rows, eval_set, variant="default"):
    """variant=default: the eval set's own gold. variant=orig: original BIRD dev gold SQL
    executed on the ORIGINAL dev databases (for c142 the predictions are then also executed
    on the original DBs; see _db_for)."""
    ns = pipeline_lib.make_namespace()
    gold = {}
    if variant in ("orig", "mini") or eval_set == "aw498":
        dev = {int(d["question_id"]): d for d in json.load(open(data.DEV_JSON))}
        tag = f"{eval_set}_{variant}"
        cache = os.path.join(data.WORK, f"gold_{tag}.pkl")
        if os.path.exists(cache):
            return pickle.load(open(cache, "rb"))
        errs = {}
        for r in rows:
            if variant == "mini":
                sql, db = r["SQL_mini"], r["db"]
            elif variant == "orig":
                sql, db = dev[int(r["question_id"])]["SQL"], data.db_path(data.DEV_DB_ROOT, r["db_id"])
            else:
                sql, db = r["SQL"], r["db"]
            res = ns["execute_sql"](db, sql, timeout_s=120)
            if isinstance(res, str):
                errs[r["key"]] = res
            gold[r["key"]] = res
        pickle.dump((gold, errs), open(cache, "wb"))
        return gold, errs
    if eval_set.startswith("c"):
        gr = json.load(open(f"{data.CORR}/gold_results.json"))
        for r in rows:
            s = gr.get(str(r["global_index"]), {}).get("gold_result", "[]")
            try:
                gold[r["key"]] = set(tuple(x) for x in json.loads(s))
            except Exception:
                gold[r["key"]] = set()
        return gold, {}
    cache = os.path.join(data.WORK, "gold_heldout.pkl")
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    errs = {}
    for r in rows:
        res = ns["execute_sql"](r["db"], r["SQL"], timeout_s=120)
        if isinstance(res, str):
            errs[r["key"]] = res
        gold[r["key"]] = res
    pickle.dump((gold, errs), open(cache, "wb"))
    return gold, errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="full run dir name, e.g. q14_call_c142_s3407")
    ap.add_argument("--eval-set", default="c142")
    ap.add_argument("--stage", choices=["a", "b"], required=True)
    ap.add_argument("--tokenizer", default="unsloth/Qwen3-14B-bnb-4bit")
    ap.add_argument("--prompt", choices=["C_all", "C_base"], default="C_all")
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--gold", choices=["default", "orig", "mini"], default="default")
    a = ap.parse_args()
    run_dir = os.path.join(data.WORK, "runs", a.run)
    rows = {r["key"]: r for r in data.load_eval_set(a.eval_set)}
    gold, gold_errs = gold_sets(list(rows.values()), a.eval_set, a.gold)
    sfx = "" if a.gold == "default" else "_" + a.gold
    # system behaviour (voting, SC trigger) always uses the eval set's own DB; with --gold orig
    # only the *scoring* re-executes the chosen SQL on the original BIRD DB.
    score_db = {k: (data.db_path(data.DEV_DB_ROOT, r["db_id"]) if a.gold == "orig" else r["db"])
                for k, r in rows.items()}

    if a.stage == "a":
        gen = [json.loads(l) for l in open(os.path.join(run_dir, "gen.jsonl"))]
        tasks = [(g["key"], rows[g["key"]]["db"], g["outputs"], gold[g["key"]], score_db[g["key"]]) for g in gen]
        t0 = time.time()
        with Pool(a.procs, initializer=_init) as p:
            infos = list(p.imap(_cand_task, tasks, chunksize=1))
        print(f"[eval a] {a.run}: executed {len(infos)} q in {time.time() - t0:.0f}s", flush=True)

        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        ns = pipeline_lib.make_namespace(tokenizer=tok, schema_cache=data.schema_cache())
        winners, reqs = {}, {}
        for info in infos:
            row = rows[info["key"]]
            for variant in ("raw", "fz"):
                cands, eq = info[variant], info[variant + "_eq"]
                for k in KS:
                    if k > len(cands):
                        continue
                    w, msg = vote(cands, eq, k)
                    wc = cands[w]
                    rec = {"w": w, "msg": msg, "st": wc["st"], "correct": wc["correct"],
                           "strict": wc.get("strict"), "rid": None}
                    if wc["st"] in ("err", "empty"):
                        if wc["st"] == "empty":
                            fb = "The SQL executed successfully but returned an EMPTY result set."
                        else:
                            fb = f"The SQL failed with the following error: {wc['err']}"
                        prompt = ns["self_correction_prompt"](row, wc["sql"], fb)
                        if a.prompt == "C_base":
                            prompt = pipeline_lib.strip_to_base3(prompt)
                        rid = hashlib.sha1(prompt.encode()).hexdigest()
                        reqs[rid] = {"rid": rid, "key": info["key"], "prompt": prompt}
                        rec["rid"] = rid
                    winners[(info["key"], variant, k)] = rec
        req_path = os.path.join(run_dir, "sc_requests.jsonl" if a.gold == "default" else f"sc_requests{sfx}.jsonl")
        with open(req_path, "w") as f:
            for r in reqs.values():
                f.write(json.dumps(r) + "\n")
        slim = [{k2: v for k2, v in i.items() if not k2.endswith("_eq")} for i in infos]
        pickle.dump({"infos": slim, "winners": winners}, open(os.path.join(run_dir, f"stage_a{sfx}.pkl"), "wb"))
        print(f"[eval a] {a.run}: {len(reqs)} SC requests", flush=True)
        open(os.path.join(run_dir, f"EVAL_A_DONE{sfx}"), "w").write(time.strftime("%F %T"))
        return

    st = pickle.load(open(os.path.join(run_dir, f"stage_a{sfx}.pkl"), "rb"))
    infos, winners = st["infos"], st["winners"]
    sc_out = {}
    p_out = os.path.join(run_dir, "sc_outputs.jsonl")
    if os.path.exists(p_out):
        sc_out = {json.loads(l)["rid"]: json.loads(l) for l in open(p_out)}
    reqs = {json.loads(l)["rid"]: json.loads(l) for l in open(os.path.join(run_dir, "sc_requests.jsonl"))}
    missing = set(reqs) - set(sc_out)
    assert not missing, f"{len(missing)} SC outputs missing"
    tasks = [(rid, rows[reqs[rid]["key"]]["db"], sc_out[rid]["text"], gold[reqs[rid]["key"]],
              score_db[reqs[rid]["key"]]) for rid in reqs]
    with Pool(a.procs, initializer=_init) as p:
        sc_res = {r["rid"]: r for r in p.imap(_sc_task, tasks, chunksize=1)}

    gen = {json.loads(l)["key"]: json.loads(l) for l in open(os.path.join(run_dir, "gen.jsonl"))}
    import csv
    cols = None
    out_rows = []
    for info in infos:
        key = info["key"]
        row = rows[key]
        o = {"key": key, "question_id": row["question_id"], "difficulty": row.get("difficulty"),
             "db_id": row["db_id"], "gold_error": key in gold_errs,
             "n_fuzzy_changed": info["n_fuzzy_changed"],
             "prompt_tokens": gen[key]["prompt_tokens"],
             "out_tokens_mean": sum(gen[key]["out_tokens"]) / len(gen[key]["out_tokens"]),
             "n_len_capped": sum(1 for x in gen[key]["finish"] if x == "length")}
        for variant in ("raw", "fz"):
            for k in KS:
                w = winners.get((key, variant, k))
                if w is None:
                    continue
                o[f"{variant}_k{k}_nosc"] = int(w["correct"])
                o[f"{variant}_k{k}_nosc_strict"] = int(bool(w.get("strict")))
                if w["rid"]:
                    s = sc_res[w["rid"]]
                    o[f"{variant}_k{k}_sc"] = int(s["fz_correct"] if variant == "fz" else s["raw_correct"])
                    o[f"{variant}_k{k}_sc_strict"] = int(s["fz_strict"] if variant == "fz" else s["raw_strict"])
                    o[f"{variant}_k{k}_sctrig"] = 1
                else:
                    o[f"{variant}_k{k}_sc"] = int(w["correct"])
                    o[f"{variant}_k{k}_sc_strict"] = int(bool(w.get("strict")))
                    o[f"{variant}_k{k}_sctrig"] = 0
                o[f"{variant}_k{k}_votes"] = w["msg"]
        cols = cols or list(o.keys())
        out_rows.append(o)
    with open(os.path.join(run_dir, f"results{sfx}.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(out_rows)
    n = len(out_rows)
    summ = {"run": a.run, "n": n, "n_gold_error": len(gold_errs)}
    for c in cols:
        if c.startswith(("raw_k", "fz_k")) and not c.endswith("_votes"):
            summ[c] = sum(r[c] for r in out_rows) / n
    json.dump(summ, open(os.path.join(run_dir, f"summary{sfx}.json"), "w"), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ.items()
                      if k in ("run", "n", "fz_k4_sc", "fz_k4_nosc", "raw_k4_sc", "raw_k4_nosc", "fz_k8_sc", "fz_k1_sc")}), flush=True)
    open(os.path.join(run_dir, f"EVAL_B_DONE{sfx}"), "w").write(time.strftime("%F %T"))


if __name__ == "__main__":
    main()
