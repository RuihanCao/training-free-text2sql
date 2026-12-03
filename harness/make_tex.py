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
    for arm, alabel in (("full", "Full (vote$_4$ + fuzzy + SC)"), ("no_sc", "$-$ SC"),
                        ("no_fuzzy", "$-$ fuzzy"), ("neither", "$-$ fuzzy $-$ SC")):
        c100, c42 = A[g]["c100"].get(arm), A[g]["c42"].get(arm)
        if c100 and c42:
            rows.append(f"{label if arm == 'full' else ''} & {alabel} & {fmt(c100)} & {fmt(c42, False)} \\\\")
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
\begin{tabular}{@{}llcc@{}}
\toprule
\textbf{Prompt} & \textbf{Pipeline} & \textbf{\textsc{Corr}-100} & \textbf{\textsc{Corr}-42} \\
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
if L:
    lines = []
    for sub, lab in (("c100", "\\textsc{Corr}-100"), ("c42", "\\textsc{Corr}-42"), ("aw498", "\\textsc{Arcwise}")):
        v = L.get(sub)
        if v:
            lines.append(f"{lab} & {v['n_configs']} & {v['mean_gap_pp']:.1f} & [{v['min_gap_pp']:.1f}, {v['max_gap_pp']:.1f}] & "
                         f"{v['spearman']:.2f} & {v['kendall']:.2f} \\\\")
    w("tab_labels.tex", r"""\begin{table}[t]
\centering\small
\caption{Identical predictions scored against corrected vs.\ original
BIRD gold. Gap $=$ EX(corrected) $-$ EX(original) per configuration;
rank correlation of configurations between the two golds.}
\label{tab:labels}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrcrr@{}}
\toprule
\textbf{Set} & \textbf{\#cfg} & \textbf{Mean gap} & \textbf{Range} & \textbf{Spearman} & \textbf{Kendall} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ---- RSI trajectories ----
traj = {}
for d in sorted(glob.glob(os.path.join(RSI, "rsi_*"))):
    fb = os.path.basename(d).split("_")[1]
    pts = [json.loads(l) for l in open(os.path.join(d, "trajectory.jsonl"))]
    traj[fb] = pts
if traj:
    plots = []
    for fb, color in (("orig", "orange"), ("corr", "teal")):
        if fb not in traj:
            continue
        inc = None
        series = {k: [] for k in ("D_orig", "D_corr", "E_orig", "E_corr")}
        for p in traj[fb]:
            if p.get("accepted") and "scores" in p:
                inc = p["scores"]
            if inc:
                for k in series:
                    series[k].append((p["round"], inc[k] * 100))
        for k, style in (("E_corr", ""), ("E_orig", ", dashed")):
            plots.append(f"\\addplot+[{color}{style}, mark=*, mark size=1.2pt] coordinates {{"
                         + " ".join(f"({r},{v:.1f})" for r, v in series[k]) + "};\n"
                         + f"\\addlegendentry{{fed {fb}, eval {k.split('_')[1]}}}")
    w("fig_rsi.tex", r"""\begin{figure}[t]
\centering
\begin{tikzpicture}
\begin{axis}[width=\linewidth, height=5cm, xlabel={self-improvement round}, ylabel={EX on held-out half $E$ (\%)},
  legend style={font=\scriptsize, at={(0.5,1.02)}, anchor=south, legend columns=2},
  ymajorgrids, grid style={gray!20}, tick label style={font=\footnotesize}, label style={font=\footnotesize}]
""" + "\n".join(plots) + r"""
\end{axis}
\end{tikzpicture}
\caption{Incumbent accuracy on the never-shown half $E$ under both golds, per round of each loop.}
\label{fig:rsi}
\end{figure}
""")
    json.dump(traj, open(os.path.join(OUT, "rsi_traj.json"), "w"), indent=1)
print("wrote", sorted(os.listdir(OUT)))
