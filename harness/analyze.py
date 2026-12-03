"""Aggregate harness runs into paper tables (JSON + markdown).

For every config group (run prefix) and subset:
  * per-seed EX for each arm/k, mean +- sample std across seeds
  * question-bootstrap 95% CI of the seed-averaged EX (10k resamples)
  * paired comparisons: question-level exact sign test on seed-averaged differences
    (cluster-robust; questions are the unit) and pooled exact McNemar (reported only for
    comparability with the original paper; it treats seed repeats as independent).
"""
import glob
import json
import math
import os
import sys
from math import comb

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data  # noqa: E402

W = data.WORK
RNG = np.random.default_rng(0)


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    k = min(k, n - k)
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n)


def load_group(prefix):
    dfs = []
    for d in sorted(glob.glob(f"{W}/runs/{prefix}_s*")):
        p = os.path.join(d, "results.csv")
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        df["seed"] = int(d.rsplit("_s", 1)[1])
        dfs.append(df)
    return pd.concat(dfs) if dfs else None


def subset(df, name):
    if name == "all":
        return df
    idx = df["key"].str[1:].astype(int)
    if name == "c100":
        return df[idx >= 42]
    if name == "c42":
        return df[idx < 42]
    raise ValueError(name)


def summarize(df, col):
    per_seed = df.groupby("seed")[col].mean() * 100
    qmean = df.groupby("key")[col].mean().values
    boots = RNG.choice(qmean, size=(10000, len(qmean)), replace=True).mean(1) * 100
    return {"mean": float(per_seed.mean()), "std": float(per_seed.std(ddof=1)) if len(per_seed) > 1 else 0.0,
            "per_seed": {int(k): float(v) for k, v in per_seed.items()},
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n_q": int(df["key"].nunique()), "n_seeds": int(df["seed"].nunique())}


def paired(dfa, cola, dfb, colb):
    """b vs a. Returns pooled McNemar and question-level sign test (b - a)."""
    a = dfa.set_index(["seed", "key"])[cola]
    b = dfb.set_index(["seed", "key"])[colb]
    a, b = a.align(b, join="inner")
    b01 = int(((a == 0) & (b == 1)).sum())
    b10 = int(((a == 1) & (b == 0)).sum())
    d = b.groupby(level="key").mean() - a.groupby(level="key").mean()
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    return {"diff_pp": float(d.mean() * 100), "pooled_b01_fix": b01, "pooled_b10_break": b10,
            "pooled_p": binom_two_sided(min(b01, b10), b01 + b10),
            "q_pos": pos, "q_neg": neg, "sign_p": binom_two_sided(min(pos, neg), pos + neg),
            "n_pairs": int(len(a))}


ARMS = {"full": "fz_k4_sc", "no_sc": "fz_k4_nosc", "no_fuzzy": "raw_k4_sc", "neither": "raw_k4_nosc"}


def group_report(prefix, subsets):
    df = load_group(prefix)
    if df is None:
        return None
    rep = {"prefix": prefix, "seeds": sorted(df["seed"].unique().tolist())}
    for s in subsets:
        x = subset(df, s)
        r = {}
        for arm, col in ARMS.items():
            if col in x:
                r[arm] = summarize(x, col)
        r["k_curve"] = {}
        for k in (1, 2, 4, 8):
            for v in ("fz", "raw"):
                for sc in ("sc", "nosc"):
                    col = f"{v}_k{k}_{sc}"
                    if col in x:
                        r["k_curve"][col] = summarize(x, col)
        if all(c in x for c in ARMS.values()):
            r["tests"] = {
                "SC | fuzzy on": paired(x, "fz_k4_nosc", x, "fz_k4_sc"),
                "SC | fuzzy off": paired(x, "raw_k4_nosc", x, "raw_k4_sc"),
                "fuzzy | SC off": paired(x, "raw_k4_nosc", x, "fz_k4_nosc"),
                "fuzzy | SC on": paired(x, "raw_k4_sc", x, "fz_k4_sc"),
                "joint (none->full)": paired(x, "raw_k4_nosc", x, "fz_k4_sc"),
                "k8 vs k4 (full)": paired(x, "fz_k4_sc", x, "fz_k8_sc") if "fz_k8_sc" in x else None,
                "k4 vs k1 (full)": paired(x, "fz_k1_sc", x, "fz_k4_sc"),
            }
        r["sc_trigger_rate_k4_full"] = float(x["fz_k4_sctrig"].mean()) if "fz_k4_sctrig" in x else None
        r["fuzzy_rewrites_per_q"] = float(x["n_fuzzy_changed"].mean())
        r["q_with_fuzzy_rewrite"] = float((x["n_fuzzy_changed"] > 0).mean())
        r["prompt_tokens_mean"] = float(x["prompt_tokens"].mean())
        r["out_tokens_per_sample_mean"] = float(x["out_tokens_mean"].mean())
        r["len_capped_samples"] = int(x["n_len_capped"].sum())
        if "difficulty" in x:
            r["by_difficulty_full"] = {d: float(g["fz_k4_sc"].mean() * 100)
                                       for d, g in x.groupby("difficulty")} if "fz_k4_sc" in x else None
        rep[s] = r
    return rep, df


def label_analysis(groups):
    """Same predictions, two golds. Every (group, arm, k) is one configuration; report
    EX under corrected and original gold, the per-config gap, and Spearman rank
    correlation of configurations between the two golds."""
    res = {}
    # aw498: Arcwise-corrected vs dev.json SQL (wording may differ);
    # aw498_mini: Arcwise-corrected vs the SQL it replaced (label-only).
    for subset_name, subs, ofile in (("c100", "c100", "results_orig.csv"), ("c42", "c42", "results_orig.csv"),
                                     ("aw498", "all", "results_orig.csv"),
                                     ("aw498_mini", "all", "results_mini.csv")):
        rows = []
        for g in groups:
            if subset_name.startswith("aw498") != ("_aw" in g):
                continue
            for d in sorted(glob.glob(f"{W}/runs/{g}_s*")):
                pc, po = os.path.join(d, "results.csv"), os.path.join(d, ofile)
                if not (os.path.exists(pc) and os.path.exists(po)):
                    continue
                a, b = pd.read_csv(pc), pd.read_csv(po)
                a, b = subset(a, subs), subset(b, subs)
                seed = int(d.rsplit("_s", 1)[1])
                for col in a.columns:
                    if col.startswith(("fz_k", "raw_k")) and col.endswith(("_sc", "_nosc")) and col in b:
                        rows.append({"group": g, "seed": seed, "config": f"{g}:{col}",
                                     "ex_corr": a[col].mean() * 100, "ex_orig": b[col].mean() * 100})
        if not rows:
            continue
        df = pd.DataFrame(rows).groupby("config")[["ex_corr", "ex_orig"]].mean()
        res[subset_name] = {
            "n_configs": int(len(df)),
            "mean_gap_pp": float((df.ex_corr - df.ex_orig).mean()),
            "min_gap_pp": float((df.ex_corr - df.ex_orig).min()),
            "max_gap_pp": float((df.ex_corr - df.ex_orig).max()),
            "spearman": float(df.ex_corr.corr(df.ex_orig, method="spearman")) if len(df) > 2 else None,
            "kendall": float(df.ex_corr.corr(df.ex_orig, method="kendall")) if len(df) > 2 else None,
            "configs": df.round(2).reset_index().to_dict("records"),
        }
    return res


def main():
    out = {}
    groups = sys.argv[1:] or ["q14_call_c142", "q14_cbase_c142", "q14_call_ho", "q14_cbase_ho",
                              "q8_call_c142", "q32_call_c142", "om14_cbase_c142",
                              "q14_call_aw", "q14_cbase_aw"]
    dfs = {}
    for g in groups:
        subs = ["all"] if ("_ho" in g or "_aw" in g) else ["c100", "c42", "all"]
        res = group_report(g, subs)
        if res:
            out[g], dfs[g] = res
    # directive contribution: C_all vs C_base, same seeds, paired by (seed, key)
    for a, b, subs in [("q14_cbase_c142", "q14_call_c142", ["c100", "c42", "all"]),
                       ("q14_cbase_ho", "q14_call_ho", ["all"]),
                       ("q14_cbase_aw", "q14_call_aw", ["all"])]:
        if a in dfs and b in dfs:
            rr = {}
            for s in subs:
                xa, xb = subset(dfs[a], s), subset(dfs[b], s)
                rr[s] = {arm: paired(xa, col, xb, col) for arm, col in ARMS.items()
                         if col in xa and col in xb}
                rr[s]["k1_raw_nosc"] = paired(xa, "raw_k1_nosc", xb, "raw_k1_nosc")
            out[f"directives:{b}_vs_{a}"] = rr
    out["labels"] = label_analysis(groups)
    json.dump(out, open(f"{W}/analysis.json", "w"), indent=1)
    print(json.dumps(out, indent=1)[:20000])


if __name__ == "__main__":
    main()
