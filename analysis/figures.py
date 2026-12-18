"""Simulation figures for the four reported conditions, from gains_v4.parquet (paper_numbers.py).

Usage: python figures.py --gains <gains_v4.parquet> --out <new dir>
Per condition <tag> (det, breeding, planting, both):
  ecdf_norm_<tag>.pdf, ecdf_raw_<tag>.pdf          ECDF of normalised / raw gains
  gain_distributions_<tag>.pdf                      (a) boxplots, (b) PoB minus BeatBestS
                                                    (normalised for det/breeding, raw under planting noise)
  heatmap_fix_mut_diffs_<tag>.png, heatmap_diff_t1_yield_<tag>.png, heatmap_cov_yield_<tag>.png
Combined: ecdf_raw_conditions.pdf (2x2, raw gains), dominance_conditions.pdf (shares per condition).
Style follows code/simulation_figures/regenerate_simulation_figures.py (the paper's current figures).
"""
import argparse
import os
import sys
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

STRATS = ["PoB", "BeatBestS", "BeatBest", "MaxMarket"]
COLORS = {"PoB": "#2E5E4E", "BeatBestS": "#B23A48", "BeatBest": "#8B3A1F", "MaxMarket": "#1F1F1F"}
LINESTYLES = {"PoB": "-", "BeatBestS": "--", "BeatBest": ":", "MaxMarket": "-."}
GAINBOX_COLORS = ["#2ca02c", "#d62728", "#ff7f0e", "#1f77b4"]
CONDS = {"deterministic": ("det", "Deterministic"), "breeding_sd0.05": ("breeding", "Breeding uncertainty ($sd_b=0.05$)"),
         "planting_s0.5": ("planting", "Planting uncertainty ($\\sigma=0.5$)"),
         "both_s0.5_sd0.05": ("both", "Both uncertainties")}
DOM = [("dom_BeatBestS", "BeatBestS"), ("dom_BeatBest", "BeatBest"), ("dom_MaxMarket", "MaxMarket"), ("dom_All", "All")]
SERIF = {"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "axes.labelsize": 13,
         "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12}
# Figures are drawn at their printed size, so font sizes are the printed ones: 11 pt like the body text (ticks 10 pt).
TEXTWIDTH = 6.3  # inches, \textwidth of the paper (455 pt)
PAPER_RC = {**SERIF, "mathtext.fontset": "stix", "font.size": 11, "axes.titlesize": 11, "axes.labelsize": 11,
            "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 11}


def paper_rc():
    plt.rcdefaults()
    plt.rcParams.update(PAPER_RC)


def save(fig, out, name, dpi=200, tight=True):
    kw = {"bbox_inches": "tight"} if tight else {}
    if name.endswith(".pdf"):
        fixed = datetime(2000, 1, 1, tzinfo=timezone.utc)
        kw["metadata"] = {"Creator": "figures.py", "CreationDate": fixed, "ModDate": fixed}
    fig.savefig(os.path.join(out, name), dpi=dpi, **kw)
    plt.close(fig)


def ecdf_axes(ax, d, measure, xlim=None):
    for s in STRATS:
        v = np.sort(d[f"{measure}_{s}"].dropna().to_numpy())
        ax.plot(v, np.arange(1, len(v) + 1) / len(v), label=s, color=COLORS[s], linestyle=LINESTYLES[s], linewidth=1.8)
    ax.axvline(0, color="#6B6B6B", linewidth=0.8, linestyle="--", alpha=0.7)
    ax.grid(alpha=0.25, color="#6B6B6B")
    if xlim:
        ax.set_xlim(*xlim)


def raw_xlim(g):
    """Common x range for raw gains: 0.5th to 99.5th percentile over strategies and conditions."""
    v = pd.concat([g[f"raw_{s}"] for s in STRATS])
    return float(v.quantile(0.005)), float(v.quantile(0.995))


def plot_ecdf(d, out, tag, measure, xlim):
    paper_rc()  # printed at 0.65 text width
    fig, ax = plt.subplots(figsize=(0.65 * TEXTWIDTH, 0.65 * TEXTWIDTH * 0.66))
    ecdf_axes(ax, d, measure, xlim)
    ax.set_xlabel("Utility gain (normalized, 0 = baseline,\n1 = clairvoyant)" if measure == "norm"
                  else "Utility gain over baseline ($U_s - U_{base}$)")
    ax.set_ylabel("Cumulative fraction\nof scenarios")
    ax.legend(frameon=False, loc="lower right", handlelength=2.2, borderaxespad=0.2)
    fig.tight_layout(pad=0.2)
    save(fig, out, f"ecdf_{measure}_{tag}.pdf", dpi=400)


def plot_gain_distribution(d, out, tag, measure):
    paper_rc()  # printed at text width
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 3.4))
    data = [d[f"{measure}_{s}"].dropna().to_numpy() for s in STRATS]
    bp = axes[0].boxplot(data, patch_artist=True, showfliers=False, showmeans=True,
                         meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="black", markersize=4),
                         medianprops=dict(color="black", linewidth=1.5))
    for box, col in zip(bp["boxes"], GAINBOX_COLORS):
        box.set_facecolor(col); box.set_alpha(0.72)
    axes[0].set_xticks(range(1, 5), ["PoB", "BeatBestS", "BeatBest", "MaxMarket"], rotation=20)
    axes[0].set_ylabel("Utility gain (normalized)" if measure == "norm" else "Utility gain over baseline")
    if measure == "norm":
        axes[0].set_ylim(-0.05, 1.05)
    lo, hi = axes[0].get_ylim()  # raw gains: autoscaled to the whiskers (fliers hidden)
    axes[0].set_ylim(lo, hi + 0.12 * (hi - lo))  # headroom for the note
    axes[0].axhline(0, color="grey", linewidth=0.8, linestyle="--")
    n_out = sum(int(((v < lo) | (v > hi)).sum()) for v in data)
    axes[0].text(0.03, 0.98, f"Outside the axis range: {n_out:,}", transform=axes[0].transAxes, va="top", ha="left",
                 fontsize=10)
    axes[0].set_title("(a) Gain distributions")
    adv = (d[f"{measure}_PoB"] - d[f"{measure}_BeatBestS"]).dropna()
    clip = 1.0 if measure == "norm" else float(np.quantile(adv.abs(), 0.995))
    shown = adv[adv.abs() <= clip]
    tie_tol = 1e-4 if measure == "norm" else 1e-6
    neg, ties, pos = shown[shown < -tie_tol], shown[shown.abs() <= tie_tol], shown[shown > tie_tol]
    # x-range follows the data (always including 0): a fixed +-clip wastes the empty side when BeatBestS never wins
    x_lo, x_hi = min(0.0, float(shown.min())), max(0.0, float(shown.max()))
    pad = 0.02 * (x_hi - x_lo)
    bins = np.linspace(x_lo, x_hi, 81)
    n = max(len(adv), 1)
    axes[1].hist(neg, bins=bins, color="#d62728", alpha=0.78, label=f"BeatBestS better ({len(neg)/n:.1%})")
    axes[1].hist(pos, bins=bins, color="#2ca02c", alpha=0.78, label=f"PoB better ({len(pos)/n:.1%})")
    axes[1].bar(0, len(ties), width=(bins[1] - bins[0]) * 2, color="#aaaaaa", alpha=0.82, zorder=3,
                label=f"Tie ({len(ties)/n:.1%})")
    top = max(np.histogram(shown, bins)[0].max(), len(ties))
    axes[1].vlines(adv.mean(), 1, top * 2, color="black", linewidth=1.2, label=f"Mean = {adv.mean():.3g}")  # below the legend
    axes[1].set_xlim(x_lo - pad, x_hi + pad)
    axes[1].set_title("(b) PoB advantage over BeatBestS")
    n_clip = int((adv.abs() > clip).sum())
    axes[1].set_xlabel("PoB $-$ BeatBestS gain" + (f"\n({n_clip:,} beyond $\\pm${clip:.2g} omitted)" if n_clip else ""))
    axes[1].set_ylabel("Scenarios (log scale)")
    axes[1].set_yscale("log")
    axes[1].set_ylim(10, axes[1].get_ylim()[1] * 300)  # bottom: the autoscaled one before the mean line; top: room for the legend
    axes[1].legend(frameon=False, loc="upper left", fontsize=10, borderaxespad=0.2, handlelength=1.5)
    fig.tight_layout(pad=0.2, w_pad=1.0)
    save(fig, out, f"gain_distributions_{tag}.pdf")


def plot_hexbin(d, out, tag, x, y, xlabel, ylabel, name, gridsize, pct, dpi=300):
    paper_rc()  # printed at 0.8 text width
    d = d[d.dom_All.notna()]
    fig, axes = plt.subplots(2, 2, figsize=(0.8 * TEXTWIDTH, 0.8 * TEXTWIDTH * 0.92), sharex=True, sharey=True,
                             layout="constrained")
    fig.get_layout_engine().set(wspace=0.06)  # keeps the tick labels of neighbouring panels apart
    for ax, (col, title) in zip(axes.flatten(), DOM):
        hb = ax.hexbin(d[x], d[y], C=d[col], gridsize=gridsize, cmap="RdYlGn", reduce_C_function=np.mean,
                       edgecolors="grey", linewidths=0.15, vmin=0, vmax=1)
        ax.set_title(f"vs {title}" if title != "All" else "vs all three")
    fig.supxlabel(xlabel, fontsize=11)
    fig.supylabel(ylabel, fontsize=11)
    fig.colorbar(hb, ax=axes, shrink=0.9).set_label(f"Share of scenarios where PoB gains at least {pct}% more")
    save(fig, out, f"{name}_{tag}.png", dpi=dpi)


def plot_combined(g, out, xlim, pct):
    paper_rc()  # both printed at text width
    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 4.8), sharey=True)
    conds = list(CONDS)
    # one x range per row: the noise-free planting rows (top) have far smaller gains than the planting-noise rows
    row_xlim = [raw_xlim(g[g.condition.isin(conds[:2])]), raw_xlim(g[g.condition.isin(conds[2:])])]
    for i, (ax, (cond, (_, title))) in enumerate(zip(axes.flatten(), CONDS.items())):
        ecdf_axes(ax, g[g.condition == cond], "raw", row_xlim[i // 2])
        ax.set_title(title)
    for ax in axes[1]:
        ax.set_xlabel("Utility gain over baseline ($U_s - U_{base}$)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cumulative fraction")
    axes[0, 0].legend(frameon=False, loc="lower right", borderaxespad=0.2)
    fig.tight_layout(pad=0.2, w_pad=1.5, h_pad=0.8)
    save(fig, out, "ecdf_raw_conditions.pdf", dpi=400)
    # Dominance shares per condition (grouped bars)
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, 3.4))
    width = 0.2
    for i, (cond, (_, title)) in enumerate(CONDS.items()):
        d = g[(g.condition == cond) & g.dom_All.notna()]
        vals = [100 * d[c].mean() for c, _ in DOM]
        bars = ax.bar(np.arange(4) + (i - 1.5) * width, vals, width, label=title,
                      color=["#2E5E4E", "#7FA89A", "#B23A48", "#E3A6AE"][i])
        ax.bar_label(bars, labels=[f"{v:.0f}" for v in vals], fontsize=10, padding=1)
    ax.set_xticks(np.arange(4), [f"vs {t}" if t != "All" else "vs all three" for _, t in DOM])
    ax.set_ylabel(f"Scenarios where PoB gains\nat least {pct}% more (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.2)
    save(fig, out, "dominance_conditions.pdf")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gains", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold-pct", type=int, default=10, help="label only; dominance is computed in paper_numbers.py")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=False)
    g = pd.read_parquet(a.gains)
    xlim = raw_xlim(g)
    for cond, (tag, _) in CONDS.items():
        d = g[g.condition == cond]
        assert len(d) == 194481, (cond, len(d))
        plot_ecdf(d, a.out, tag, "norm", (-0.05, 1.0))
        plot_ecdf(d, a.out, tag, "raw", xlim)
        plot_gain_distribution(d, a.out, tag, "norm" if tag in ("det", "breeding") else "raw")
        plot_hexbin(d, a.out, tag, "diff_fix_traits", "diff_mut_traits", "Trait contrast, fixed (trait 1 $-$ trait 2)",
                    "Trait contrast, mutable (trait 1 $-$ trait 2)", "heatmap_fix_mut_diffs", 36, a.threshold_pct)
        plot_hexbin(d, a.out, tag, "diff_trait_1", "diff_yield", "Trait 1 difference (fixed $-$ mutable)",
                    "Expected yield difference (fixed $-$ mutable)", "heatmap_diff_t1_yield", 40, a.threshold_pct)
        plot_hexbin(d, a.out, tag, "delta_utility", "Cov_fm", "Utility difference (fixed $-$ mutable)",
                    "Yield covariance", "heatmap_cov_yield", 36, a.threshold_pct, dpi=400)
    plot_combined(g, a.out, xlim, a.threshold_pct)
    files = sorted(os.listdir(a.out))
    assert len(files) == 4 * 6 + 2, files
    print("\n".join(files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
