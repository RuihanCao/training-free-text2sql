"""Arcwise: accuracy under the three gold versions (corr / mini / dev), overall, by whether
the wording matches dev.json, and on the SQL-corrected entries, with exact question-level
sign tests on seed-averaged per-question scores. Also the directive effect (all directives
vs. base instructions) under each gold.
Usage: python arcwise_strata.py [RUN_PREFIX ...]   (default: q14_cbase_aw q14_call_aw)
Needs aw_prov.json from label_provenance.py in the work directory."""
import glob
import json
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd  # noqa: E402
import analyze as an  # noqa: E402
import data  # noqa: E402

W = data.WORK
COL = "fz_k4_sc"
GOLDS = (("corr", ""), ("mini", "_mini"), ("dev", "_orig"))


def load(prefix):
    """gold -> per-question score averaged over every seed that has all three golds."""
    out = {g: [] for g, _ in GOLDS}
    seeds = []
    for d in sorted(glob.glob(f"{W}/runs/{prefix}_s*")):
        if not all(os.path.exists(f"{d}/results{sfx}.csv") for _, sfx in GOLDS):
            continue
        seeds.append(int(d.rsplit("_s", 1)[1]))
        for g, sfx in GOLDS:
            out[g].append(pd.read_csv(f"{d}/results{sfx}.csv").set_index("key")[COL].astype(float))
    return {g: pd.concat(v, axis=1).mean(1) for g, v in out.items()}, seeds


def sign(x):
    pos, neg = int((x > 1e-9).sum()), int((x < -1e-9).sum())
    return pos, neg, round(an.binom_two_sided(min(pos, neg), pos + neg), 4)


def main():
    prov = {r["q"]: r for r in json.load(open(os.path.join(W, "aw_prov.json")))}
    prefixes = sys.argv[1:] or ["q14_cbase_aw", "q14_call_aw"]
    R = {}
    for p in prefixes:
        res, seeds = load(p)
        R[p] = res
        keys = list(res["corr"].index)
        same = [k for k in keys if prov[k[1:]]["q_same"] and prov[k[1:]]["ev_same"]]
        strata = (("all", keys), ("text same as dev.json", same),
                  ("text differs", [k for k in keys if k not in set(same)]),
                  ("SQL-corrected entries", [k for k in keys if prov[k[1:]]["has_os"]]))
        print(f"== {p} seeds {seeds}")
        for name, ks in strata:
            acc = {g: round(res[g].loc[ks].mean() * 100, 1) for g, _ in GOLDS}
            print(f"  {name} n={len(ks)} {acc} corr-mini {sign(res['corr'].loc[ks] - res['mini'].loc[ks])}"
                  f" mini-dev {sign(res['mini'].loc[ks] - res['dev'].loc[ks])}")
    if "q14_cbase_aw" in R and "q14_call_aw" in R:
        for g, _ in GOLDS:
            d = (R["q14_call_aw"][g] - R["q14_cbase_aw"][g]).dropna()
            print(f"directives (all - base) under {g}: {d.mean() * 100:+.1f} pp {sign(d)}")


if __name__ == "__main__":
    main()
