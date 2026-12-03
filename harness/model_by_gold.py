"""Model comparisons (full pipeline, paired by seed and question, common seeds only) on
Corr-100 / Corr-42 under corrected and original gold, plus the gold x model interaction:
per question, (B - A under corrected) - (B - A under original), bootstrap CI and sign test."""
import glob
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import analyze as an  # noqa: E402
import data  # noqa: E402

W = data.WORK
COL = "fz_k4_sc"
GROUPS = {"8B": "q8_call_c142", "14B": "q14_call_c142", "32B": "q32_call_c142",
          "14B-base": "q14_cbase_c142", "OmniSQL-14B": "om14_cbase_c142"}
PAIRS = [("8B", "14B"), ("14B", "32B"), ("8B", "32B"), ("OmniSQL-14B", "14B-base"), ("OmniSQL-14B", "32B")]


def lg(prefix, fn):
    L = []
    for d in sorted(glob.glob(f"{W}/runs/{prefix}_s*")):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            x = pd.read_csv(p)
            x["seed"] = int(d.rsplit("_s", 1)[1])
            L.append(x)
    return pd.concat(L) if L else None


def qdiff(a, b):
    a = a.set_index(["seed", "key"])[COL]
    b = b.set_index(["seed", "key"])[COL]
    a, b = a.align(b, join="inner")
    return (b.groupby(level="key").mean() - a.groupby(level="key").mean())


def boot(d, rng=np.random.default_rng(0)):
    v = d.values
    m = rng.choice(v, size=(10000, len(v)), replace=True).mean(1) * 100
    return [round(float(np.percentile(m, 2.5)), 1), round(float(np.percentile(m, 97.5)), 1)]


def main():
    out = {}
    R = {g: {fn: lg(p, fn) for fn in ("results.csv", "results_orig.csv")} for g, p in GROUPS.items()}
    for A, B in PAIRS:
        if any(R[x][fn] is None for x in (A, B) for fn in R[x]):
            continue
        for sub in ("c100", "c42"):
            dd = {}
            for fn, lab in (("results.csv", "corr"), ("results_orig.csv", "orig")):
                a, b = an.subset(R[A][fn], sub), an.subset(R[B][fn], sub)
                r = an.paired(a, COL, b, COL)
                dd[lab] = qdiff(a, b)
                out[f"{A}->{B}:{sub}:{lab}"] = {"diff_pp": round(r["diff_pp"], 1), "ci95": boot(dd[lab]),
                                                 "q_pos": r["q_pos"], "q_neg": r["q_neg"],
                                                 "sign_p": round(r["sign_p"], 4)}
            ia = (dd["corr"] - dd["orig"]).dropna()
            pos, neg = int((ia > 0).sum()), int((ia < 0).sum())
            out[f"{A}->{B}:{sub}:interaction"] = {"diff_pp": round(float(ia.mean() * 100), 1), "ci95": boot(ia),
                                                   "q_pos": pos, "q_neg": neg,
                                                   "sign_p": round(an.binom_two_sided(min(pos, neg), pos + neg), 4)}
    for k, v in out.items():
        print(k, v)
    json.dump(out, open(os.path.join(W, "model_by_gold.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
