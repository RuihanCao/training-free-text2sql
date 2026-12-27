"""Generate LaTeX snippets for the PVLDB paper from analysis.json and RSI trajectories.

Usage: python make_tex.py analysis.json rsi_dir out_dir
Writes out_dir/*.tex; every number in the paper's result tables comes from here.
"""
import glob
import json
import os
import sys

A = json.load(open(sys.argv[1]))
RSI = sys.argv[2]
OUT = sys.argv[3]
os.makedirs(OUT, exist_ok=True)


def fmt(r, ci=True):
    s = f"{r['mean']:.1f}\\,$\\pm$\\,{r['std']:.1f}"
    if ci:
        s += f" \\scriptsize[{r['ci95'][0]:.0f}, {r['ci95'][1]:.0f}]"
    return s


def w(name, text):
    open(os.path.join(OUT, name), "w").write(text)


# ---- Table: component ablation, directives vs base, Corr-100 / Corr-42 ----
rows = []
for g, label in (("q14_call_c142", "All 19 directives"), ("q14_cbase_c142", "Base instructions only")):
    if g not in A:
        continue
    rows.append(f"\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{{label}}}}} \\\\")
    for arm, alabel in (("full", "Full (vote$_4$ + fuzzy + SC)"), ("no_sc", "$-$ SC"),
                        ("no_fuzzy", "$-$ fuzzy"), ("neither", "$-$ fuzzy $-$ SC")):
        c100, c42 = A[g]["c100"].get(arm), A[g]["c42"].get(arm)
        if c100 and c42:
            rows.append(f"\\quad {alabel} & {fmt(c100)} & {fmt(c42, False)} \\\\")
    rows.append("\\midrule")
if rows:
    rows = rows[:-1]
    w("tab_ablation.tex", r"""\begin{table}[t]
\centering\small
\caption{Qwen3-14B on the corrected subsets: five independent seeds,
mean\,$\pm$\,std across seeds, $95\%$ bootstrap interval over questions
in brackets. All rows are computed from the same samples.}
\label{tab:ablation}
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}lcc@{}}
\toprule
\textbf{Prompt / pipeline} & \textbf{\textsc{Corr}-100} & \textbf{\textsc{Corr}-42} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---- Figure: voting width ----
plots = []
for g, label, color in (("q14_call_c142", "all directives", "blue"),
                        ("q14_cbase_c142", "base instructions", "red")):
    if g not in A:
        continue
    for arm, style in (("sc", ""), ("nosc", ", dashed")):
        pts = []
        for k in (1, 2, 4, 8):
            r = A[g]["c100"]["k_curve"].get(f"fz_k{k}_{arm}")
            if r:
                pts.append(f"({k},{r['mean']:.2f}) +- (0,{r['std']:.2f})")
        if pts:
            plots.append(f"\\addplot+[{color}{style}, mark=*, error bars/.cd, y dir=both, y explicit] "
                         f"coordinates {{{' '.join(pts)}}};\n\\addlegendentry{{{label}{'' if arm == 'sc' else ', no SC'}}}")
if plots:
    w("fig_width.tex", r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[width=\linewidth, height=4.6cm, xmode=log, log basis x=2,
  xtick={1,2,4,8}, xticklabels={1,2,4,8}, xlabel={voting width $k$},
  ylabel={EX on \textsc{Corr}-100 (\%)}, legend style={font=\scriptsize, at={(0.98,0.02)}, anchor=south east},
  ymajorgrids, grid style={gray!20}, tick label style={font=\footnotesize}, label style={font=\footnotesize}]
""" + "\n".join(plots) + r"""
\end{axis}
\end{tikzpicture}
\caption{Accuracy vs.\ voting width (Qwen3-14B, five seeds, fuzzy on; solid: with self-correction).}
\label{fig:width}
\end{figure}
""")

# ---- Table: label effect ----
L = A.get("labels", {})
_nsd = len(A.get("q14_cbase_aw", {}).get("seeds", []))
AWSEEDS = {1: "one seed", 2: "two seeds", 3: "three seeds"}.get(_nsd, f"{_nsd} seeds")
if L:
    lines = []
    for sub, lab in (("c100", "\\textsc{Corr}-100 vs.\\ BIRD dev"), ("c42", "\\textsc{Corr}-42 vs.\\ BIRD dev"),
                     ("aw498_mini", "\\textsc{Arcwise} vs.\\ replaced SQL"),
                     ("aw498", "\\textsc{Arcwise} vs.\\ \\texttt{dev.json}")):
        v = L.get(sub)
        if v:
            lines.append(f"{lab} & {v['n_configs']} & {v['mean_gap_pp']:.1f} & [{v['min_gap_pp']:.1f}, {v['max_gap_pp']:.1f}] & "
                         f"{v['spearman']:.2f} & {v['kendall']:.2f} \\\\")
    w("tab_labels.tex", r"""\begin{table}[t]
\centering\small
\caption{Identical predictions scored against corrected gold and an
earlier label version. Gap $=$ EX(corrected) $-$ EX(earlier) per
configuration (model $\times$ prompt $\times$ voting width $\times$
fuzzy/SC arm, averaged over seeds); rank correlation (Spearman $\rho$,
Kendall $\tau$) of configurations between the two golds. \textsc{Arcwise} rows: two prompts, """ + AWSEEDS + r""".}
\label{tab:labels}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrcrr@{}}
\toprule
\textbf{Comparison} & \textbf{\#cfg} & \textbf{Mean gap} & \textbf{Range} & $\boldsymbol{\rho}$ & $\boldsymbol{\tau}$ \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---- Table: model scale under both golds ----
cfg = {s: {c["config"]: c for c in L.get(s, {}).get("configs", [])} for s in ("c100", "c42")}
rows = []
for g, lab in (("q8_call_c142", "Qwen3-8B, all directives"), ("q14_call_c142", "Qwen3-14B, all directives"),
               ("q32_call_c142", "Qwen3-32B, all directives"), ("q14_cbase_c142", "Qwen3-14B, base only"),
               ("om14_cbase_c142", "OmniSQL-14B, base only")):
    c = [cfg[s].get(f"{g}:fz_k4_sc") for s in ("c100", "c42")]
    if g in A and all(c):
        rows.append(f"{lab} & {len(A[g]['seeds'])} & {c[0]['ex_corr']:.1f} & {c[0]['ex_orig']:.1f} & "
                    f"{c[1]['ex_corr']:.1f} & {c[1]['ex_orig']:.1f} \\\\")
if rows:
    w("tab_scale.tex", r"""\begin{table}[t]
\centering\small
\caption{Full pipeline (vote$_4$ + fuzzy + SC), identical predictions
scored against corrected (corr.) and original BIRD dev (orig.) gold,
mean over seeds.}
\label{tab:scale}
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{@{}lrcccc@{}}
\toprule
& & \multicolumn{2}{c}{\textbf{\textsc{Corr}-100}} & \multicolumn{2}{c}{\textbf{\textsc{Corr}-42}} \\
\cmidrule(lr){3-4}\cmidrule(l){5-6}
\textbf{Model, prompt} & \textbf{seeds} & corr. & orig. & corr. & orig. \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---- RSI: loops x golds ----
# The first loop (rsi_orig) predates the 3-gold split: its feedback was dev.json and its
# score keys are *_orig (= dev.json) and *_corr only.
LOOPS = (("orig", "dev.json", "orange"), ("corr", "corrected", "teal"), ("mini", "replaced", "violet"))
KEY = lambda loop, gold: ("orig" if (loop == "orig" and gold == "dev") else gold)
traj = {}
for d in sorted(glob.glob(os.path.join(RSI, "rsi_*"))):
    fb = os.path.basename(d).split("_")[1]
    tp = os.path.join(d, "trajectory.jsonl")
    if os.path.exists(tp):
        traj[fb] = [json.loads(l) for l in open(tp)]
if traj:
    plots = []
    for fb, flab, color in LOOPS:
        if fb not in traj:
            continue
        fgold = {"orig": "dev", "corr": "corr", "mini": "mini"}[fb]
        inc, ptsE, ptsD = None, [], []
        for p in traj[fb]:
            if p.get("accepted") and "scores" in p:
                inc = p["scores"]
            if inc:  # change relative to the loop's own round-0 score
                r0 = traj[fb][0]["scores"]
                ptsD.append((p["round"], (inc[f"D_{KEY(fb, fgold)}"] - r0[f"D_{KEY(fb, fgold)}"]) * 100))
                ptsE.append((p["round"], (inc[f"E_{KEY(fb, fgold)}"] - r0[f"E_{KEY(fb, fgold)}"]) * 100))
        for pts, style, part in ((ptsD, ", dashed", "$D$"), (ptsE, "", "$E$")):
            plots.append(f"\\addplot+[{color}{style}, mark=*, mark size=1.2pt] coordinates {{"
                         + " ".join(f"({r},{v:.1f})" for r, v in pts) + "};\n"
                         + f"\\addlegendentry{{fed {flab}, {part}}}")
    w("fig_rsi.tex", r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[width=\linewidth, height=5cm, xlabel={self-improvement round}, ylabel={incumbent $\Delta$EX vs.\ round 0 (pp)},
  legend style={font=\scriptsize, at={(0.5,1.02)}, anchor=south, legend columns=3},
  ymajorgrids, grid style={gray!20}, tick label style={font=\footnotesize}, label style={font=\footnotesize}]
""" + "\n".join(plots) + r"""
\end{axis}
\end{tikzpicture}
\caption{Change in each loop's incumbent accuracy since round 0, on
the half $D$ whose failures it sees (dashed; acceptance is decided
here) and on the never-shown half $E$ (solid), under the loop's own
feedback gold. One sample per question; the dashed curves are biased
upwards by selection.}
\label{fig:rsi}
\end{figure}
""")
    json.dump(traj, open(os.path.join(OUT, "rsi_traj.json"), "w"), indent=1)

# ---- RSI fresh-seed re-evaluation on E ----
RE = os.path.join(RSI, "reeval.jsonl")
if os.path.exists(RE):
    import random
    recs = [json.loads(l) for l in open(RE) if l.strip()]
    per = {}  # block -> gold -> key -> [ok...]
    for x in recs:
        for g, ok in x["ok"].items():
            per.setdefault(x["block"], {}).setdefault(g, {}).setdefault(x["key"], []).append(ok)
    def qm(b, g):
        return {k: sum(v) / len(v) for k, v in per[b][g].items()}
    def sign_p(pos, neg):
        from math import comb
        n, k = pos + neg, min(pos, neg)
        return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    def boot(d, B=10000, rng=random.Random(0)):
        v = list(d)
        m = sorted(sum(rng.choice(v) for _ in v) / len(v) * 100 for _ in range(B))
        return m[int(.025 * B)], m[int(.975 * B)]
    stats, rows = {}, []
    if "base3" in per:
        for b, blab in (("base3", "initial"), ("orig", "fed \\texttt{dev.json}"),
                        ("corr", "fed corrected"), ("mini", "fed replaced")):
            if b not in per:
                continue
            cells = []
            for g in ("corr", "mini", "dev"):
                q = qm(b, g)
                ex = sum(q.values()) / len(q) * 100
                st = {"ex": ex}
                if b == "base3":
                    cells.append(f"{ex:.1f}")
                else:
                    q0 = qm("base3", g)
                    d = [q[k] - q0[k] for k in q]
                    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
                    lo, hi = boot(d)
                    st.update(diff=sum(d) / len(d) * 100, ci=[lo, hi], pos=pos, neg=neg, p=sign_p(pos, neg))
                    cells.append(f"{ex:.1f} \\scriptsize({st['diff']:+.1f}; {pos}/{neg})")
                stats[f"{b}:{g}"] = st
            rows.append(f"{blab} & " + " & ".join(cells) + " \\\\")
        json.dump(stats, open(os.path.join(OUT, "rsi_reeval.json"), "w"), indent=1)
        nsamp = len(next(iter(per["base3"]["corr"].values())))
        w("tab_rsi.tex", r"""\begin{table}[t]
\centering\small
\caption{Instruction blocks re-scored on the never-shown half $E$
($""" + str(len(per["base3"]["corr"])) + r"""$ questions) with fresh seeds, """ + str(nsamp) + r""" samples per question,
under each gold: the initial block (base instructions) and each loop's
final block, named by its feedback gold. In parentheses: difference to the initial block in pp;
questions better/worse (seed-averaged).}
\label{tab:rsi}
\setlength{\tabcolsep}{2pt}
\begin{tabular}{@{}lccc@{}}
\toprule
\textbf{Instruction block} & \textbf{corrected} & \textbf{replaced} & \textbf{\texttt{dev.json}} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
print("wrote", sorted(os.listdir(OUT)))
