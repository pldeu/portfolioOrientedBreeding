"""Illustrative scenarios 1-3 of the paper with the final v4 model code.

Usage: python scenarios.py --out <new dir> [--width 6.3] [--font-pt 11]
Parameters as in the paper: p 0.5, c 0.1, rho_g -0.4, R 0.1, lambda 20.
Tables: values computed as in run_final.py (exact Base QP; BeatBest, BeatBestS, PoB with re-optimised weights
over fixed, mutable and new variety; MaxMarket with its own weights). Figures: the v4 ExperimentRunner
pipeline (compute + build_figure, panels value_added, performance_bar, legend), as the original sc*.png.
Writes scenarios_v4.json, scenario_tables.tex and sc1.png, sc2.png, sc3.png named by paper scenario number.
Exit 1 if the figure pipeline's utilities differ from the table values by more than 1e-4.
"""
import argparse
import json
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np  # noqa: E402

PARAMS = {"p": 0.5, "c": 0.1, "gamma": 20.0, "r_g": -0.4, "R": 0.1}
SCEN = [("sc1", 1, [0.20, 0.15], [0.50, 0.55]), ("sc2", 2, [0.60, 0.20], [0.20, 0.60]),
        ("sc3", 3, [0.60, 0.30], [0.10, 0.25])]
STRATS = ["BeatBest", "BeatBestS", "PoB", "MaxMarket"]
# panel titles and axis labels short enough for the printed size
SHORT_LABELS = {"Portfolio Value Added": "Portfolio value added", "Strategy Performance: Gain vs. Adoption": "Gain and adoption",
                "Legend": "", "Gain % (Normalized)": "Normalized gain (%)", "Adaptation Rate (Share)": "Adoption share",
                "ΔV (Gain over Baseline)": "Gain over baseline"}


def yields(g, c):
    return np.array([g[0] + c * g[1], c * g[0] + g[1]])


def port_stats(gs, w, p, c, gamma):
    Y = np.column_stack([yields(g, c) for g in gs])  # env x variety
    y = Y @ w
    m = p * y[0] + (1 - p) * y[1]
    v = p * (y[0] - m) ** 2 + (1 - p) * (y[1] - m) ** 2
    return {"mean": float(m), "var": float(v), "mv": float(m - gamma / 2 * v)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    sim = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "simulation")
    ap.add_argument("--v4", default=sim, help="folder with the model code (default: ../simulation)")
    ap.add_argument("--plots", default=sim, help="folder with subplot_registry.py (default: ../simulation)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=600)
    ap.add_argument("--width", type=float, default=6.3, help="figure width in inches (paper: text width 6.3)")
    ap.add_argument("--font-pt", type=float, default=11, help="font size in points (paper: 11, the body text)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=False)
    sys.path.insert(0, a.plots)
    sys.path.insert(0, a.v4)  # v4 model modules take precedence; only subplot_registry comes from --plots
    import gurobipy as gp
    gp.setParam("OutputFlag", 0)
    gp.setParam("Threads", 2)
    import experiment_core as ec
    import run_final as rf
    from GurobiPortfolioOptimizer import GurobiPortfolioOptimizer
    import matplotlib
    from matplotlib.figure import Figure
    matplotlib.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                                "mathtext.fontset": "stix"})  # the paper's figure font
    from matplotlib.text import Text
    from matplotlib.contour import ContourSet
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator
    from subplot_registry import SUBPLOT_REGISTRY
    assert os.path.dirname(os.path.abspath(ec.__file__)) == os.path.abspath(a.v4), ec.__file__

    p, c, gamma = PARAMS["p"], PARAMS["c"], PARAMS["gamma"]
    res, bad = {}, []
    for name, case, gf, gm in SCEN:
        gf, gm = np.array(gf), np.array(gm)
        r = ec.ExperimentRunner(**PARAMS, scenario_pairs=[], n=401, sigma=0.0, breeding_sd=0.0,
                                breeding_timing="known", random_state=42)
        ub, wb = rf.det_utility(r, [gf, gm])
        out = {"Baseline": {**port_stats([gf, gm], wb, p, c, gamma), "w": wb.tolist(), "g": None}}
        opt = GurobiPortfolioOptimizer({"p": p, "c": c, "gamma": gamma, "g_fixed": gf, "g_mutable": gm, "R": PARAMS["R"],
                                        "Ginv": r.Ginv, "replace": False, "sigma": 0.0, "breeding_sd": 0.0})
        calls = {"BeatBest": opt.strat_B4M, "BeatBestS": opt.strat_BB, "PoB": opt.strat_B4P,
                 "MaxMarket": lambda: opt.strat_max_investability(min_improvement=rf.MIN_IMPROVEMENT)}
        for k, f in calls.items():
            pol = f()
            g = np.asarray(pol["genotypes"][-1], float)
            if k == "MaxMarket":
                w = np.asarray(pol["weights"]["env_1"], float)
                status = pol["solver_certificate"]["status"]
            else:
                _, w = rf.det_utility(r, [gf, gm, g])
                status = ""
            st = port_stats([gf, gm, g], w, p, c, gamma)
            alone = port_stats([g], np.array([1.0]), p, c, gamma)
            out[k] = {**st, "w": w.tolist(), "g": g.tolist(), "status": status,
                      "standalone": alone}
        for k in out:
            out[k]["gain"] = out[k]["mv"] - out["Baseline"]["mv"]
        # figure through the v4 ExperimentRunner pipeline
        runner = ec.ExperimentRunner(**PARAMS, scenario_pairs=[{"label": f"Scenario {case}", "g_fixed": gf,
                                                                "g_mutable": gm}], replace=False, n=201)
        _, data = runner.compute(strategy_keys=["BeatBest", "PoB", "BeatBestS", "MaxMarket", "Clairvoyance"],
                                 replace=False, easy_base=False)
        # drawn at about its printed size (text width) so that font sizes are the printed ones
        # (the registry's panels on our own constrained layout, which leaves room for colorbar and twin-axis labels)
        fig = Figure(figsize=(a.width, a.width * 0.6), dpi=a.dpi, layout="constrained")
        axes = fig.subplots(1, 2, width_ratios=[1.15, 1])
        sd = {**data[0], "marker_alpha": 0.55}
        for ax, key in zip(axes, ["value_added", "performance_bar"]):
            SUBPLOT_REGISTRY[key].render(ax, sd)
        for cs in axes[0].findobj(ContourSet):  # round colorbar ticks
            ticks = MaxNLocator(5, steps=[1, 2, 5, 10]).tick_values(cs.levels[0], cs.levels[-1])
            cs.colorbar.set_ticks(ticks[(ticks >= cs.levels[0]) & (ticks <= cs.levels[-1])])
            cs.colorbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        axes[1].set_xlabel("")
        axes[1].tick_params(axis="x", labelrotation=45)
        tmp = Figure().subplots()  # the registry's legend panel, reused as a figure legend below the panels
        SUBPLOT_REGISTRY["legend"].render(tmp, sd)
        handles = tmp.get_legend().legend_handles
        for h in handles:
            h.set_markersize(min(h.get_markersize(), 10))
        fig.get_layout_engine().set(wspace=0.08)  # room between the colorbar label and the bar panel
        fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, columnspacing=1.0, handletextpad=0.4)
        for txt in fig.findobj(Text):  # includes tick labels, titles and legend entries
            txt.set_fontsize(a.font_pt)
        for ax in fig.axes:
            ax.tick_params(labelsize=a.font_pt - 1)
            ax.set_title(SHORT_LABELS.get(ax.get_title(), ax.get_title()), fontsize=a.font_pt, fontweight="normal")
            ax.set_ylabel(SHORT_LABELS.get(ax.get_ylabel(), ax.get_ylabel()))
        fig.savefig(os.path.join(a.out, f"{name}.png"), dpi=a.dpi, bbox_inches="tight")
        det = data[0]["details_per_strategy"]
        fig_mv = {k: float(v["stats"]["mean_variance"]) for k, v in det.items()}
        for k in STRATS:
            if k in fig_mv and abs(fig_mv[k] - out[k]["mv"]) > 1e-4:
                bad.append(f"{name} {k}: figure {fig_mv[k]:.6f} vs table {out[k]['mv']:.6f}")
        res[name] = {"case": case, "g_fixed": gf.tolist(), "g_mutable": gm.tolist(), "params": PARAMS,
                     "strategies": out, "figure_mean_variance": fig_mv}
    with open(os.path.join(a.out, "scenarios_v4.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    # LaTeX rows
    lines = []
    for name, d in res.items():
        lines.append(f"% {name} (Scenario {d['case']})")
        for k in ["Baseline", "BeatBest", "BeatBestS", "PoB", "MaxMarket"]:
            s = d["strategies"][k]
            w = "[" + ", ".join(f"{x:.2f}" for x in s["w"]) + "]"
            g = ("--- & ---" if s["g"] is None else f"{s['g'][0]:.3f} & {s['g'][1]:.3f}")
            lines.append(f"    {k:<11} & {s['mv']:.4f} & {s['gain']:.4f} & {s['mean']:.4f} & {s['var']:.4f} & {w} & {g} \\\\")
        lines.append("% standalone")
        for k in STRATS:
            s = d["strategies"][k]["standalone"]
            lines.append(f"    {k:<11} & {s['mv']:.4f} & {s['mean']:.4f} & {s['var']:.4f} \\\\")
    with open(os.path.join(a.out, "scenario_tables.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if bad:
        print("FIGURE/TABLE MISMATCH:\n" + "\n".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
