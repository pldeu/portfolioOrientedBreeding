"""Write the LaTeX tables and the figure of the simulation appendix from the run outputs (no number is typed by hand).

Reads out_replicate/ (sim_replicate.py) and out_info*/ (sim_realistic.py: budgets s_c x breeder information).
Gains of the realistic program are reported as the paper's normalized gain (needs out_clair/, clairvoyance.py).
Writes tables/replication.tex, tables/realistic.tex, tables/realistic_diff.tex and figures/pob_vs_rivals.pdf. Usage: python make_appendix_tables.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
OUT = HERE / "tables"
SEL = ["BeatBest", "BeatBestS", "PoB", "MaxMarket"]
# breeder information, from most to least: covariate-to-envirotype correlation 0.8 and 0.6 (tau = 0.22, 0.375);
# trial data only, environments characterised by 28 reference varieties in every division and year; trial data only, each line's moments from its own plots (table only)
INFO = {"model": "Model known", "estimated:0.22": "Model, $r=0.8$", "estimated:0.375": "Model, $r=0.6$",
        "reference:28": "Trials, ref. var.", "trial": "Trials, per line"}
FIG_INFO = ["model", "estimated:0.22", "estimated:0.375", "reference:28"]


def f3(x):
    return f"{x:.3f}".replace("-", "$-$")


def pct(x):
    return f"{100 * x:.1f}"


def twoway_ci(d, a, b):
    """Mean of d over observations and 95% CI half-width, clustered two-way by incumbent pair and candidate set
    (Cameron, Gelbach & Miller 2011): pairs share candidate sets, replicates share pairs."""
    e = d - d.mean()
    v = sum((e.groupby(k).sum() ** 2).sum() for k in (a, b)) - (e.groupby([a, b]).sum() ** 2).sum()
    return d.mean(), 1.96 * np.sqrt(max(v, 0)) / len(d)


def replication():
    m = pd.read_csv(HERE / "out_replicate" / "metrics_long.csv")
    cols = [("paper_same_pairs", "deterministic", "Paper"), ("simulation", "deterministic", "Sim."),
            ("paper_same_pairs", "planting_s0.5", "Paper"), ("simulation", "planting_s0.5", "Sim."),
            ("paper_same_pairs", "breeding_sd0.05", "Paper"), ("simulation", "trial_H0.33", "Sim.")]
    rows = [("Raw gain, BeatBest", "raw_BeatBest.mean", f3), ("Raw gain, BeatBestS", "raw_BeatBestS.mean", f3),
            ("Raw gain, PoB", "raw_PoB.mean", f3), ("Raw gain, MaxMarket", "raw_MaxMarket.mean", f3),
            ("Raw gain, Random", "raw_Random.mean", f3),
            (r"PoB dominates all three (\%)", "dom_All", pct),
            ("Decision rule precision", "rule_v5.precision", f3), ("Decision rule recall", "rule_v5.recall", f3)]
    v = m.set_index(["source", "condition", "metric"]).value
    L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{Deterministic} & \multicolumn{2}{c}{Planting $\sigma=0.5$} & "
         r"\multicolumn{2}{c}{Breeding noise} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         " & " + " & ".join(c[2] for c in cols) + r" \\", r"\midrule"]
    for lab, key, fmt in rows:
        cells = []
        for src, cond, _ in cols:
            k = (src, cond, key)
            cells.append(fmt(v[k]) if k in v.index and pd.notna(v[k]) else "")
        L.append(lab + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "replication.tex").write_text("\n".join(L) + "\n")
    return int(v[("simulation", "deterministic", "rows")])


def normalized(r):
    """Per replicate, the paper's normalized gain in percent, 100 (U_s - U_base) / (U_clair - U_base), with
    Clairvoyance the best line of the same candidate set chosen with the true values (clairvoyance.py)."""
    c = pd.read_csv(HERE / "out_clair" / "clair.csv")
    r = r.assign(s_c=r.condition.str.extract(r"^sc([\d.]+)_")[0].astype(float))
    m = r.merge(c[["pair_id", "rep", "s_c", "Clair"]], on=["pair_id", "rep", "s_c"], how="left", validate="m:1")
    assert m.Clair.notna().all() and (m.Clair > 0).all(), "missing or non-positive Clairvoyance gain"
    for s in SEL + ["Random"]:
        m[s] = 100 * m[s] / m.Clair
    return m


def realistic():
    """Two tables in normalized gain: per strategy (realistic.tex) and PoB against every rival (realistic_diff.tex)."""
    runs = ["out_info", "out_info_est", "out_info_ref"]   # model/trial, estimated envirotypes, reference varieties (same seeds)
    p = pd.concat([pd.read_csv(HERE / d / "pairs.csv") for d in runs])
    r = normalized(pd.concat([pd.read_csv(HERE / d / "reps.csv") for d in runs]))
    assert set(p.condition) == {f"sc{c:g}_{i}" for c in p.s_c.unique() for i in INFO}, sorted(set(p.condition))
    head = r"\setlength{\tabcolsep}{4pt}"
    A = [head, r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r" & & & \multicolumn{5}{c}{Normalized gain (\%)} \\", r"\cmidrule(lr){4-8}",
         r"$s_c$ & Information & Response & Random & BB & BBS & PoB & MM \\", r"\midrule"]
    B = [head, r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r" & & \multicolumn{2}{c}{PoB vs BeatBest} & \multicolumn{2}{c}{PoB vs BeatBestS} & "
         r"\multicolumn{2}{c}{PoB vs MaxMarket} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
         r"$s_c$ & Information & Diff.\ (pp) & Better (\%) & Diff.\ (pp) & Better (\%) & Diff.\ (pp) & Better (\%) \\",
         r"\midrule"]
    out = {}
    for s_c in sorted(p.s_c.unique()):
        for info in INFO:
            tag = f"sc{s_c:g}_{info}"
            x, y = p[p.condition == tag], r[r.condition == tag]
            assert len(x) == 2000 and len(y) == 20 * len(x), tag
            lab = f"{s_c:g}" if info == "model" else ""
            sel = {s: y[s].mean() for s in SEL}
            f1 = lambda v: f"{v:.1f}"
            A.append(f"{lab} & {INFO[info]} & {f3(x.bb_response.mean())} & {f1(y.Random.mean())} & "
                     + " & ".join(f1(sel[s]) for s in SEL) + r" \\")
            cells, o = [], dict(response=x.bb_response.mean(), random=y.Random.mean(), **sel)
            for rv in ("BeatBest", "BeatBestS", "MaxMarket"):
                diff, ci = twoway_ci(y.PoB - y[rv], y.pair_id, y.cand_set)   # percentage points of normalized gain
                better = ((x.PoB - x[rv]) > 1e-6).mean()
                cells += [f"{round(diff, 2) + 0.0:.2f} ($\\pm${ci:.2f})".replace("-", "$-$"), pct(better)]
                o.update({f"d_{rv}": diff, f"ci_{rv}": ci, f"better_{rv}": better})
            B.append(f"{lab} & {INFO[info]} & " + " & ".join(cells) + r" \\")
            out[tag] = o
        A.append(r"\midrule"); B.append(r"\midrule")
    for L, f in ((A, "realistic.tex"), (B, "realistic_diff.tex")):
        L[-1] = r"\bottomrule"
        L.append(r"\end{tabular}")
        (OUT / f).write_text("\n".join(L) + "\n")
    return pd.DataFrame(out).T


def paper_style():
    """Matplotlib with the paper's figure style (analysis/figures.py): Times serif, strategy colours and line
    styles, light grey grid, dashed zero line."""
    sys.path.insert(0, str(HERE.parent / "analysis"))
    from figures import COLORS, LINESTYLES, SERIF, plt
    plt.rcdefaults()
    # drawn at the printed size (text width 6.3 in), so fonts are printed at 11 pt like the body text (ticks 10 pt)
    plt.rcParams.update({**SERIF, "mathtext.fontset": "stix", "font.size": 11, "axes.titlesize": 11,
                         "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 11})
    return plt, COLORS, LINESTYLES


# bar colours per breeder information: greens for an envirotype model (darker = better), reds and grey for trial data
# only; the shades of the paper's grouped-bar figure (analysis/figures.py, dominance_conditions.pdf)
INFO_COLORS = {"model": "#2E5E4E", "estimated:0.22": "#568374", "estimated:0.375": "#7FA89A",
               "reference:28": "#B23A48", "statewide:12": "#E3A6AE", "trial": "#8C8C8C"}


def rival_panels(plt, res, tags, labels, path, figsize):
    """PoB minus each rival (mean, 95% CI) as grouped bars, one group per rival and one bar per breeder information,
    in the style of the paper's dominance figure; one panel per budget (own y-scale: the budgets differ tenfold)."""
    budgets = sorted({float(t.split("_")[0][2:]) for t in res.index})
    fig, axes = plt.subplots(1, len(budgets), figsize=figsize, layout="constrained")
    rivals = ["BeatBest", "BeatBestS", "MaxMarket"]
    width = 0.8 / len(tags)
    for ax, s_c in zip(axes, budgets):
        for i, (tag, lab) in enumerate(zip(tags, labels)):
            row = res.loc[f"sc{s_c:g}_{tag}"]
            ax.bar(np.arange(3) + (i - (len(tags) - 1) / 2) * width, [row[f"d_{rv}"] for rv in rivals], width,
                   yerr=[row[f"ci_{rv}"] for rv in rivals], color=INFO_COLORS[tag], label=lab.replace("\n", " "),
                   error_kw=dict(elinewidth=0.9, capsize=2, ecolor="#1F1F1F"))
        ax.axhline(0, color="#1F1F1F", linewidth=0.8)
        ax.set_xticks(np.arange(3), [f"vs {rv}" for rv in rivals])
        ax.set_title(f"$s_c={s_c:g}$" + (" (main budget)" if s_c < 0.3 else " (upper bound)"))
    axes[0].set_ylabel("PoB minus rival\n(normalized gain, percentage points)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=len(tags) if len(tags) <= 4 else 3,
               frameon=False, columnspacing=1.2)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path)
    fig.savefig(path.with_suffix(".png"), dpi=200)   # preview only
    plt.close(fig)


def figure(res, path):
    plt, _, _ = paper_style()
    labels = ["Model known", "Model, $r=0.8$", "Model, $r=0.6$", "Trials, ref. var."]
    rival_panels(plt, res, FIG_INFO, labels, path, (6.3, 3.3))


def main():
    OUT.mkdir(exist_ok=True)
    print("replication rows:", replication())
    res = realistic()
    print(res.round(4).to_string())
    figure(res, HERE / "figures" / "pob_vs_rivals.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
