"""Compare the two 'trial data only' versions of the realistic program (note for the authors, not the appendix).

  division  (--info reference:28, out_info_ref/): 28 reference varieties in every division and year, 1950-2019
  statewide (--info statewide:12, out_info_statewide/): statewide yields of 12 varieties, 1993-2006 (the paper's panel)

Writes figures/trial_versions_rivals.pdf (PoB minus each rival, all information levels), figures/trial_versions_envs.pdf
(how well each version measures the environments) and tables/trial_versions.tex. Usage: python compare_trial_versions.py
"""
import sys

import numpy as np
import pandas as pd

import sim_realistic as sr
from make_appendix_tables import HERE, OUT, twoway_ci, paper_style, rival_panels, normalized

LEVELS = [("out_info", "model", "Model\nknown"), ("out_info_est", "estimated:0.22", "Model,\n$r=0.8$"),
          ("out_info_est", "estimated:0.375", "Model,\n$r=0.6$"),
          ("out_info_ref", "reference:28", "Ref. var.,\ndivision"),
          ("out_info_statewide", "statewide:12", "Ref. var.,\nstate"), ("out_info", "trial", "Trials,\nper line")]
RIVALS = [("BeatBest", None, None), ("BeatBestS", None, None), ("MaxMarket", None, None)]


def results():
    rows = []
    for d, info, lab in LEVELS:
        r = normalized(pd.read_csv(HERE / d / "reps.csv"))
        for s_c in (0.15, 0.5):
            y = r[r.condition == f"sc{s_c:g}_{info}"]
            assert len(y) == 40000, (d, info, s_c, len(y))
            o = dict(s_c=s_c, info=info, label=lab, **{f"v_{s}": y[s].mean() for s in
                                                       ["BeatBest", "BeatBestS", "PoB", "MaxMarket"]})
            for rv, _, _ in RIVALS:
                o[f"d_{rv}"], o[f"ci_{rv}"] = twoway_ci(y.PoB - y[rv], y.pair_id, y.cand_set)
                o[f"b_{rv}"] = ((y.PoB - y[rv]).groupby(y.pair_id).mean() > 1e-6).mean()
            rows.append(o)
    return pd.DataFrame(rows)


def environments(seed=0):
    """One draw of each version's measured environments (the same procedure as sim_realistic.run_pair), against the
    truth, for the drought contrast x1 - x2 (what separates drought-tolerant from high-potential lines)."""
    X, betas, sig, (S, th, wts) = sr.load_tpe(parts=True)
    VC, c = sr.VC, np.array([1.0, -1.0])
    out = {}
    # division version: every (year, division), 28 varieties, 3 replicates, BLUP-corrected
    Gr = np.random.default_rng(1).uniform(0, 1, (28, 2))
    rr = np.random.default_rng(seed)
    T, L = X.shape[:2]
    Yr = X @ Gr.T + rr.normal(0, np.sqrt(VC["GY"]), (T, 1, 28)) + rr.normal(0, np.sqrt(VC["GYL"] + VC["e"] / 3), (T, L, 28))
    P = np.linalg.inv(Gr.T @ Gr)
    Xh = (Yr @ Gr @ P).reshape(-1, 2)
    Xb = sr.shrink(Xh, Xh.mean(0), np.cov(Xh.T), (VC["GY"] + VC["GYL"] + VC["e"] / 3) * P, False)
    out["division"] = (X.reshape(-1, 2) @ c, Xb @ c)
    # statewide version: 12 varieties, statewide yields; each plot gets its year's statewide row
    Gr = np.random.default_rng(1).uniform(0, 1, (12, 2))
    ve = VC["GY"] + (VC["GYL"] + VC["e"] / 3) * (wts ** 2).sum()
    P = np.linalg.inv(Gr.T @ Gr)
    xh = (betas @ Gr.T + rr.normal(0, np.sqrt(ve), (len(betas), 12))) @ Gr @ P
    rec = xh[np.arange(sr.REF_YEARS[0], sr.REF_YEARS[1] + 1) - 1950]
    xb = sr.shrink(xh, rec.mean(0), np.cov(rec.T), ve * P, False)
    out["statewide"] = (X.reshape(-1, 2) @ c, np.repeat(xb, L, 0) @ c)
    return out


def plots(res, env):
    plt, colors, styles = paper_style()
    r = res.assign(tag=[f"sc{s:g}_{i}" for s, i in zip(res.s_c, res["info"])]).set_index("tag")
    tags = [i for _, i, _ in LEVELS]
    rival_panels(plt, r, tags, [l for _, _, l in LEVELS], HERE / "figures" / "trial_versions_rivals.pdf", (6.3, 3.6))

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.2), sharex=True, sharey=True)
    titles = {"division": "Ref. var., division: 28 varieties,\nevery division and year",
              "statewide": "Ref. var., statewide: 12 varieties,\nstatewide yields"}
    for ax, (k, (tru, est)) in zip(axes, env.items()):
        ax.scatter(tru, est, s=6, color="#2E5E4E", alpha=0.35, lw=0)
        lim = [min(tru.min(), est.min()), max(tru.max(), est.max())]
        ax.plot(lim, lim, color="#6B6B6B", linewidth=0.8, linestyle="--", alpha=0.7)
        r = np.corrcoef(tru, est)[0, 1]
        ax.set_title(titles[k])
        ax.text(0.04, 0.93, f"correlation {r:.2f}", transform=ax.transAxes, fontsize=12)
        ax.set_xlabel("true drought contrast of the plot's environment")
        ax.grid(alpha=0.25, color="#6B6B6B")
    axes[0].set_ylabel("breeder's estimate")
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "trial_versions_envs.pdf")
    fig.savefig(HERE / "figures" / "trial_versions_envs.png", dpi=200)
    return {k: float(np.corrcoef(t, e)[0, 1]) for k, (t, e) in env.items()}


def table(res):
    L = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llrrrrrrr}", r"\toprule",
         r" & & \multicolumn{4}{c}{Value of selection} & \multicolumn{3}{c}{PoB minus} \\",
         r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}",
         r"$s_c$ & Information & BB & BBS & PoB & MM & BB & BBS & MM \\", r"\midrule"]
    for s_c in (0.15, 0.5):
        for i, o in res[res.s_c == s_c].reset_index(drop=True).iterrows():
            cells = [f"{o[f'v_{s}']:.1f}" for s in ["BeatBest", "BeatBestS", "PoB", "MaxMarket"]]
            cells += [f"{round(o[f'd_{rv}'], 2) + 0.0:.2f}" for rv, _, _ in RIVALS]
            L.append((f"{s_c:g}" if i == 0 else "") + " & " + o.label.replace("\n", " ") + " & "
                     + " & ".join(c.replace("-", "$-$") for c in cells) + r" \\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    (OUT / "trial_versions.tex").write_text("\n".join(L) + "\n")


def main():
    res = results()
    table(res)
    print(res.drop(columns="label").round(4).to_string())
    print("drought-contrast correlation, one draw:", plots(res, environments()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
