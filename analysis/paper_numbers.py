"""All manuscript numbers for the four reported conditions, from the final v4 full run.

Usage: python paper_numbers.py --merged <merged.csv or .parquet> --out <new dir> [--threshold 0.1]
Gains: raw g = U_s - U_base; normalised = raw / (U_clair - U_base), same condition,
rows with |U_clair - U_base| < 1e-6 excluded (as in run_final.py finalise).
Dominance over rival R ("by at least 10%"): (g_PoB - g_R) / (|g_R| + 1e-9) >= --threshold (default 0.1) on normalised
gains, shares over the non-degenerate rows (same rule as finalise / headline.md).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

STRATS = ["PoB", "BeatBestS", "BeatBest", "MaxMarket"]
RIVALS = ["BeatBestS", "BeatBest", "MaxMarket"]
CONDS = ["deterministic", "breeding_sd0.05", "planting_s0.5", "both_s0.5_sd0.05"]
DEGENERATE, TIE = 1e-6, 1e-6
P, C, GAMMA = 0.5, 0.1, 19.25
COLS = (["pair_id", "condition", "g_fixed_1", "g_fixed_2", "g_mutable_1", "g_mutable_2", "Base", "Clairvoyance",
         "PoB_w_new", "Base_sum_w2"] + STRATS + [f"{s}_det" for s in STRATS] + ["Base_det"])


def load(path):
    d = pd.read_parquet(path, columns=COLS) if path.endswith(".parquet") else pd.read_csv(path, usecols=COLS)
    assert set(d.condition.unique()) == set(CONDS), d.condition.unique()
    assert d.groupby("condition").size().nunique() == 1
    return d


def features(d):
    fy1 = d.g_fixed_1 + C * d.g_fixed_2
    fy2 = C * d.g_fixed_1 + d.g_fixed_2
    my1 = d.g_mutable_1 + C * d.g_mutable_2
    my2 = C * d.g_mutable_1 + d.g_mutable_2
    mf, mm = P * fy1 + (1 - P) * fy2, P * my1 + (1 - P) * my2
    d["diff_yield"] = mf - mm
    d["Cov_fm"] = P * fy1 * my1 + (1 - P) * fy2 * my2 - mf * mm
    vf = P * (fy1 - mf) ** 2 + (1 - P) * (fy2 - mf) ** 2
    vm = P * (my1 - mm) ** 2 + (1 - P) * (my2 - mm) ** 2
    d["delta_utility"] = (mf - GAMMA / 2 * vf) - (mm - GAMMA / 2 * vm)
    d["diff_fix_traits"] = d.g_fixed_1 - d.g_fixed_2
    d["diff_mut_traits"] = d.g_mutable_1 - d.g_mutable_2
    d["diff_trait_1"] = d.g_fixed_1 - d.g_mutable_1
    return d


def add_gains(d, dom):
    den = d.Clairvoyance - d.Base
    d["den"] = den
    d["keep"] = den.abs() >= DEGENERATE
    for s in STRATS:
        d[f"raw_{s}"] = d[s] - d.Base
        d[f"norm_{s}"] = np.where(d.keep, d[f"raw_{s}"] / den.where(d.keep, 1.0), np.nan)
    # Shares over non-degenerate rows only, as in finalise (headline.md); NaN marks excluded rows.
    for r in RIVALS:
        g_p, g_r = d.norm_PoB, d[f"norm_{r}"]
        d[f"dom_{r}"] = ((g_p - g_r) / (g_r.abs() + 1e-9) >= dom).astype(float).where(d.keep)
    d["dom_All"] = (d[[f"dom_{r}" for r in RIVALS]].sum(axis=1) == len(RIVALS)).astype(float).where(d.keep)
    return d


def dist(x):
    x = pd.Series(x).dropna()
    return {"n": int(len(x)), "mean": float(x.mean()), "median": float(x.median()),
            "p25": float(x.quantile(0.25)), "p75": float(x.quantile(0.75)),
            "share_gt0": float((x > 1e-9).mean()), "share_gt010": float((x > 0.10).mean()),
            "share_gt025": float((x > 0.25).mean())}


def summarise(d):
    out = {"rows": int(len(d)), "excluded_degenerate": int((~d.keep).sum()),
           "base_mean": float(d.Base.mean()), "clair_mean": float(d.Clairvoyance.mean()),
           "gap_mean": float(d.den.mean()), "gap_median": float(d.den.median())}
    for s in STRATS:
        out[f"raw_{s}"] = dist(d[f"raw_{s}"])
        out[f"norm_{s}"] = dist(d[f"norm_{s}"])
    for r in RIVALS + ["All"]:
        out[f"dom_{r}"] = float(d[f"dom_{r}"].mean())
    for r in ["BeatBestS", "BeatBest"]:
        diff = d.raw_PoB - d[f"raw_{r}"]
        out[f"vs_{r}"] = {"tie": float((diff.abs() <= TIE).mean()), "pob_better": float((diff > TIE).mean()),
                          "pob_worse": float((diff < -TIE).mean()), "worst": float(diff.min())}
        u = d[d.dom_All == 1]
        nd = (u[f"norm_{r}"].rsub(u.norm_PoB)).dropna()
        out[f"univ_adv_{r}_norm"] = {"median": float(nd.median()), "mean": float(nd.mean()),
                                     "p90": float(nd.quantile(0.9))}
    neg = d.Cov_fm < 0
    out["dom_MaxMarket_cov_neg"] = float(d.loc[neg, "dom_MaxMarket"].mean())
    out["dom_MaxMarket_cov_nonneg"] = float(d.loc[~neg, "dom_MaxMarket"].mean())
    w = d.PoB_w_new
    out["pob_w_corner"] = float(((w <= 1e-6) | (w >= 1 - 1e-6)).mean())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.1, help="dominance threshold (0.1 = by at least 10 percent)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=False)
    d = add_gains(features(load(a.merged)), a.threshold)
    res = {c: summarise(d[d.condition == c]) for c in CONDS}
    with open(os.path.join(a.out, "paper_numbers_v4.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    d.drop(columns=[c for c in d.columns if c.endswith("_det")]).to_parquet(os.path.join(a.out, "gains_v4.parquet"))
    det = res["deterministic"]
    if a.threshold == 0.2:  # headline.md (finalise) uses 0.2
        assert abs(det["dom_BeatBest"] - 0.396754) < 1e-5, det["dom_BeatBest"]
    print(json.dumps({c: {k: res[c][k] for k in ("dom_BeatBestS", "dom_BeatBest", "dom_MaxMarket", "dom_All")}
                      for c in CONDS}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
