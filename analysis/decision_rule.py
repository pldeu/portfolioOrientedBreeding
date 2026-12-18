"""Decision rule of the paper (version 5): "clear mean-yield gap" and "farmers already grow both incumbents".

Usage: python decision_rule.py --gains <gains_v4.parquet> --out <new dir> [--seed 42] [--search]
                                  [--scenarios <scenarios_v4.json>]

Target: PoB beats all three rivals by at least the threshold used to build --gains (dom_All from paper_numbers.py;
rows without a clairvoyant gap are dropped). Paper rule: recommend PoB if
  (1) the fixed incumbent's mean yield exceeds the mutable parent's by at least GAP (genetic SD units), and
  (2) in the farmers' optimal mix of the two incumbents (exact base QP) the smaller one has at least MINOR of the area.
Split: stratified 70/30 over pair_id on the deterministic target; the same test pairs are used for every condition.
Outputs (all new files):
  metrics.csv     test-set metrics of the paper rule, the previous two-question rule and always-no, per condition
  classes.csv     per-class precision / recall / F1 / support for the paper table (deterministic, test set)
  leaves.csv      share of positives per leaf of the rule (deterministic, all rows)
  no_leaf_rivals.csv  outside the PoB leaf: share of scenarios where each rival gains within the threshold of PoB
  sweep_train.csv F1 of the rule over GAP x MINOR on the training pairs (choice of the round cut-offs)
  search.txt      (--search) exhaustive depth-2 threshold search over 25 incumbent features, training pairs only
  scenarios.csv   (--scenarios) the rule's answers for the illustrative scenarios
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Training-split optimum of sweep_train.csv (F1). On the grid the mean gap takes values k * 0.0275, so any GAP in
# (0.22, 0.2475] gives the same rule as the exhaustive search's split "mean_gap > 0.22"; GAP avoids a grid value.
GAP, MINOR = 0.24, 0.05
P, C, LAM = 0.5, 0.1, 19.25
CONDS = ["deterministic", "breeding_sd0.05", "planting_s0.5", "both_s0.5_sd0.05"]


def minor_share(sum_w2):
    """Smaller of two portfolio weights from w^2 + (1-w)^2."""
    return (1 - np.sqrt(np.clip(2 * np.asarray(sum_w2, float) - 1, 0, None))) / 2


def paper_rule(d, gap=GAP, minor=MINOR):
    return (d.diff_yield.to_numpy() >= gap) & (minor_share(d.Base_sum_w2) >= minor)


def previous_rule(d):
    """Two-question rule of the earlier version: fixed has higher mean AND opposite specialization."""
    f1, f2, m1, m2 = d.g_fixed_1, d.g_fixed_2, d.g_mutable_1, d.g_mutable_2
    opp = ((f1 > f2) & (m1 < m2)) | ((f1 < f2) & (m1 > m2))
    return ((d.diff_yield > 0) & opp).to_numpy()


def scores(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    tp, fp, fn, tn = (y & p).sum(), (~y & p).sum(), (y & ~p).sum(), (~y & ~p).sum()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"n": int(len(y)), "positive_rate": float(y.mean()), "tp": int(tp), "fp": int(fp), "fn": int(fn),
            "tn": int(tn), "accuracy": float((tp + tn) / len(y)), "precision": float(prec), "recall": float(rec),
            "f1": float(2 * prec * rec / max(prec + rec, 1e-12)), "flagged": float(p.mean()),
            "always_no_accuracy": float(1 - y.mean())}


# ---------- exhaustive depth-2 threshold search (documents where the rule comes from) ----------
def search_features(d):
    f1, f2, m1, m2 = d.g_fixed_1, d.g_fixed_2, d.g_mutable_1, d.g_mutable_2
    fy1, fy2, my1, my2 = f1 + C * f2, C * f1 + f2, m1 + C * m2, C * m1 + m2
    mf, mm = (fy1 + fy2) / 2, (my1 + my2) / 2
    vf, vm = ((fy1 - fy2) / 2) ** 2, ((my1 - my2) / 2) ** 2
    cov = (fy1 - mf) * (my1 - mm) / 2 + (fy2 - mf) * (my2 - mm) / 2
    uf, um = mf - LAM / 2 * vf, mm - LAM / 2 * vm
    return pd.DataFrame({
        "mean_fix": mf, "mean_mut": mm, "mean_gap": mf - mm, "sd_fix": np.sqrt(vf), "sd_mut": np.sqrt(vm),
        "sd_gap": np.sqrt(vf) - np.sqrt(vm), "cov": cov, "util_fix": uf, "util_mut": um, "util_gap": uf - um,
        "spec_fix": f1 - f2, "spec_mut": m1 - m2, "spec_product": (f1 - f2) * (m1 - m2),
        "abs_spec_fix": (f1 - f2).abs(), "abs_spec_mut": (m1 - m2).abs(), "trait1_gap": f1 - m1,
        "trait2_gap": f2 - m2, "distance": np.hypot(f1 - m1, f2 - m2), "mut_headroom": 2 - m1 - m2,
        "mut_min_trait": np.minimum(m1, m2), "fix_min_trait": np.minimum(f1, f2), "base_util": d.Base,
        "base_sum_w2": d.Base_sum_w2, "div_benefit": d.Base - np.maximum(uf, um),
        "best_is_fixed": (uf >= um).astype(float)}, index=d.index)


def _cuts(x, k=32):
    u = np.unique(x)
    return (u[:-1] + u[1:]) / 2 if len(u) <= k + 1 else np.unique(np.quantile(x, np.linspace(0, 1, k + 2)[1:-1]))


def _leaf(pos, neg, Pn, Nn, obj):
    if obj == "balanced":
        a, b = pos / Pn, neg / Nn
        return np.maximum(a, b) / 2, (a > b).astype(int)
    a = 3.0 * pos - neg  # a PoB recommendation is worth 3, a false one costs 1
    return np.maximum(a, 0.0), (a > 0).astype(int)


def _best_split(B, cutl, y, m, Pn, Nn, obj):
    best, yp, yn = (-np.inf,), y & m, ~y & m
    for j, cs in enumerate(cutl):
        k = len(cs) + 1
        pl = np.cumsum(np.bincount(B[yp, j], minlength=k))[:-1].astype(float)
        nl = np.cumsum(np.bincount(B[yn, j], minlength=k))[:-1].astype(float)
        (vl, ll), (vr, lr) = _leaf(pl, nl, Pn, Nn, obj), _leaf(yp.sum() - pl, yn.sum() - nl, Pn, Nn, obj)
        i = int(np.argmax(vl + vr))
        if vl[i] + vr[i] > best[0]:
            best = (vl[i] + vr[i], j, cs[i], int(ll[i]), int(lr[i]))
    return best


def exhaustive_depth2(X, y, obj):
    """Objectives are additive over leaves, so the best depth-2 tree = best root + independently best children."""
    Xv, y = X.to_numpy(), np.asarray(y, bool)
    Pn, Nn = y.sum(), (~y).sum()
    cutl = [_cuts(Xv[:, j]) for j in range(Xv.shape[1])]
    B = np.column_stack([np.searchsorted(cutl[j], Xv[:, j], side="left") for j in range(Xv.shape[1])])
    best = (-np.inf,)
    for j, cs in enumerate(cutl):
        for i, t in enumerate(cs):
            le = B[:, j] <= i
            sl, sr = _best_split(B, cutl, y, le, Pn, Nn, obj), _best_split(B, cutl, y, ~le, Pn, Nn, obj)
            if sl[0] + sr[0] > best[0]:
                best = (sl[0] + sr[0], j, t, sl, sr)
    _, j, t, sl, sr = best
    n = list(X.columns)
    side = lambda s: f"[{n[s[1]]} <= {s[2]:.4f} -> {s[3]}, else {s[4]}]"
    return f"root {n[j]} <= {t:.4f}: {side(sl)}; else: {side(sr)}"


def _selfcheck():
    assert abs(minor_share(0.5) - 0.5) < 1e-12 and abs(minor_share(1.0)) < 1e-12
    assert abs(minor_share(0.05 ** 2 + 0.95 ** 2) - 0.05) < 1e-12
    s = scores([1, 1, 0, 0], [1, 0, 1, 0])
    assert s["precision"] == 0.5 and s["recall"] == 0.5 and s["accuracy"] == 0.5


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gains", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--scenarios")
    a = ap.parse_args(argv)
    _selfcheck()
    os.makedirs(a.out, exist_ok=False)
    g = pd.read_parquet(a.gains)
    assert set(g.condition.unique()) == set(CONDS)
    # the base plan is noise-free, so its weights must be identical across conditions
    w = g.pivot(index="pair_id", columns="condition", values="Base_sum_w2")
    assert (w.max(axis=1) - w.min(axis=1)).max() < 1e-9
    g = g[g.dom_All.notna()]
    det = g[g.condition == "deterministic"]
    tr_ids, te_ids = train_test_split(det.pair_id.to_numpy(), test_size=0.3, random_state=a.seed,
                                      stratify=det.dom_All.to_numpy())
    te_ids = set(te_ids)

    rows = []
    for cond in CONDS:
        d = g[g.condition == cond]
        te = d.pair_id.isin(te_ids).to_numpy()
        y = (d.dom_All == 1).to_numpy()
        for name, p in [("paper_rule", paper_rule(d)), ("previous_rule", previous_rule(d)),
                        ("always_no", np.zeros(len(d), bool))]:
            for split, m in [("test", te), ("all", np.ones(len(d), bool))]:
                rows.append({"condition": cond, "model": name, "split": split, **scores(y[m], p[m])})
    met = pd.DataFrame(rows)
    met.to_csv(os.path.join(a.out, "metrics.csv"), index=False)

    d = det[det.pair_id.isin(te_ids)]
    y, p = (d.dom_All == 1).to_numpy(), paper_rule(d)
    pos, neg = scores(y, p), scores(~y, ~p)
    pd.DataFrame([{"class": "PoB gain below threshold", "precision": neg["precision"], "recall": neg["recall"],
                   "f1": neg["f1"], "support": int((~y).sum())},
                  {"class": "PoB gain at least threshold over all rivals", "precision": pos["precision"],
                   "recall": pos["recall"], "f1": pos["f1"], "support": int(y.sum())},
                  {"class": "accuracy", "f1": pos["accuracy"], "support": int(len(y))},
                  {"class": "always_no", "f1": pos["always_no_accuracy"], "support": int(len(y))}]
                 ).to_csv(os.path.join(a.out, "classes.csv"), index=False)

    q1 = det.diff_yield.to_numpy() >= GAP
    q2 = minor_share(det.Base_sum_w2) >= MINOR
    yy = (det.dom_All == 1).to_numpy()
    pd.DataFrame([{"leaf": k, "rows": int(m.sum()), "share_rows": float(m.mean()), "positive_share": float(yy[m].mean())}
                  for k, m in [("gap no", ~q1), ("gap yes, mix no", q1 & ~q2), ("gap yes, mix yes", q1 & q2)]]
                 ).to_csv(os.path.join(a.out, "leaves.csv"), index=False)
    no = det[~(q1 & q2)]  # scenarios where the rule does not recommend PoB (Section 4.5 of the paper)
    pd.DataFrame([{"rival": r, "rows": int(len(no)), "share_within_threshold_of_PoB": float((no[f"dom_{r}"] == 0).mean())}
                  for r in ("BeatBestS", "BeatBest")]).to_csv(os.path.join(a.out, "no_leaf_rivals.csv"), index=False)

    dtr = det[~det.pair_id.isin(te_ids)]
    ytr = (dtr.dom_All == 1).to_numpy()
    sw = [{"gap": gp, "minor": ms, **scores(ytr, paper_rule(dtr, gp, ms))}
          for gp in np.round(np.arange(0, 0.42, 0.02), 2) for ms in (0.0, 0.01, 0.03, 0.05, 0.10, 0.20)]
    sw = pd.DataFrame(sw)
    sw.to_csv(os.path.join(a.out, "sweep_train.csv"), index=False)
    best = sw.f1.max()
    chosen = sw[(sw.gap == GAP) & (sw.minor == MINOR)].f1.iloc[0]
    near = sw[sw.f1 >= best - 0.01]
    print(f"train sweep: best F1 {best:.3f}; chosen ({GAP}, {MINOR}) F1 {chosen:.3f}; "
          f"cut-offs within 0.01 of best: gap {near.gap.min():.2f} to {near.gap.max():.2f}, "
          f"minor {near.minor.min():.2f} to {near.minor.max():.2f}")

    if a.scenarios:
        sc = json.load(open(a.scenarios))
        out = []
        for name, s in sc.items():
            wb = np.array(s["strategies"]["Baseline"]["w"])
            gf, gm = np.array(s["g_fixed"]), np.array(s["g_mutable"])
            gap = (1 + C) / 2 * (gf.sum() - gm.sum())  # p = 0.5
            out.append({"scenario": s["case"], "mean_gap": gap, "minor_share": float(wb.min()),
                        "rule_says_PoB": bool(gap >= GAP and wb.min() >= MINOR)})
        pd.DataFrame(out).to_csv(os.path.join(a.out, "scenarios.csv"), index=False)
        print(pd.DataFrame(out).to_string(index=False))

    if a.search:
        X = search_features(dtr)
        with open(os.path.join(a.out, "search.txt"), "w") as fh:
            for obj in ("weighted3", "balanced"):
                r = exhaustive_depth2(X, ytr, obj)
                fh.write(f"{obj}: {r}\n")
                print(f"search {obj}: {r}", flush=True)

    print(met[met.split == "test"].pivot_table(index=["model"], columns="condition",
                                               values=["precision", "recall", "accuracy"], sort=False).round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
