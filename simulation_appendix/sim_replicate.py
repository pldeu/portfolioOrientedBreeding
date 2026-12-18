"""Appendix, part 1: replicate the paper's grid experiment with a breeding simulator.

The paper's breeder picks the optimal point of the ellipse Omega_G (radius R) around g_mut. Here the
breeder picks the best of ~2,000 AlphaSimR offspring of the program population, mapped so that their
genetic covariance is proportional to G (rho_g) around g_mut and the best-of-N reach along any direction
is R on average (alphasimr_candidates.R, calibration rep 0). Everything else is the paper's model:
two envirotypes (p = 0.5, c = 0.1), lambda = 19.25, targets inside [0,1]^2, ties -> closest to g_mut.
The farmer allocates over the realized (true) variety with the Gurobi QP of multi_env.py.

Conditions (each pair: `reps` independent breeding replicates, the mean utility is the pair's value):
  deterministic       selection on true genetic values; deterministic scoring
  planting_s0.5       same releases, scored as in the paper: U - lam/2 sigma^2 sum(w^2), weights unchanged
  trial_H0.33         selection on trial estimates, entry-mean heritability 1/3 (2 trials of plot heritability 0.2, the
                      unreplicated preliminary yield trial of Gaynor et al. 2017)
  trial_H0.33_s0.5    trial_H0.33 releases, planting scoring
Breeding stochasticity is intrinsic (Mendelian sampling, finite candidates), so it plays the role of the
paper's breeding_sd0.05 condition. Clairvoyance (the normalisation ceiling) is taken per pair from the
paper's own run (data/simulation_results.parquet; deterministic or planting_s0.5). Metrics are computed with the paper's
code (analysis/paper_numbers.py, decision_rule.py) on the simulated and on the paper's results for
the same pairs.

Usage: python sim_replicate.py <out_dir> [--pairs 5000] [--reps 20] [--workers 12]
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "analysis"))
import paper_numbers as pn  # noqa: E402  (paper's metric code, reused unchanged)
import decision_rule as dr  # noqa: E402
from multi_env import farmer, moments  # noqa: E402

RESULTS = HERE.parent / "data" / "simulation_results.parquet"  # the paper's simulation results (pair positions, Clairvoyance)
P, C, R, SIGMA = 0.5, 0.1, 0.1, 0.5
H_TRIAL = 2 * 0.2 / (1 + (2 - 1) * 0.2)   # = 1/3: mean of 2 plots with h2 0.2 (Gaynor et al. 2017)
STRATS = ["BeatBest", "BeatBestS", "PoB", "MaxMarket", "Random"]
BETAS = np.array([[1, C], [C, 1]])
PROB = np.array([P, 1 - P])
CASES = {"sc1": ([0.20, 0.15], [0.50, 0.55]), "sc2": ([0.60, 0.30], [0.10, 0.25]),
         "sc3": ([0.60, 0.20], [0.20, 0.60])}

_W = {}  # per-worker cache: candidate sets and calibration map (read once per process)


def _init(cand_path, rho):
    cand = pd.read_csv(cand_path)
    cal = cand.loc[cand.rep == 0, ["g1", "g2"]].to_numpy()
    ctr, Lc = cal.mean(0), np.linalg.cholesky(np.cov(cal.T))
    Z = np.linalg.solve(Lc, (cal - ctr).T).T
    ang = np.linspace(0, 2 * np.pi, 73)[:-1]
    k_reach = (Z @ np.c_[np.cos(ang), np.sin(ang)].T).max(0).mean()
    Lg = np.linalg.cholesky(np.array([[1, rho], [rho, 1]]))
    _W["A"] = R / k_reach * Lg @ np.linalg.inv(Lc)
    _W["ctr"] = ctr
    g = cand[cand.rep > 0].groupby("rep")
    _W["sets"] = [(x[["g1", "g2"]].to_numpy(), x[["z1", "z2"]].to_numpy()) for _, x in g]


def farmer_sets(G, lam):
    """G: (N,k,2) variety sets -> optimal utility (N,), weights (N,k)."""
    return farmer(*moments(G, BETAS, PROB, 0.0), lam=lam)


def picks(fix, mut, Gs, base, lam, rng):
    """Each strategy's release index among candidates Gs (breeder's view)."""
    m, S = moments(Gs[:, None], BETAS, PROB, 0.0)
    sets = np.concatenate([np.broadcast_to([fix, mut], (len(Gs), 2, 2)), Gs[:, None]], 1)
    u, W = farmer_sets(sets, lam)
    scores = {"BeatBest": (m[:, 0], 1e-12), "BeatBestS": (m[:, 0] - lam / 2 * S[:, 0, 0], 1e-12),
              "PoB": (u, 1e-7),
              "MaxMarket": (np.where(u >= base + 1e-4 * abs(base), W[:, 2], 0.0), 1e-6)}
    out = {"Random": int(rng.integers(len(Gs)))}
    for st, (s, tol) in scores.items():  # ties -> closest to g_mut (paper's tie-break)
        cand = np.flatnonzero(s >= s.max() - tol)
        out[st] = int(cand[np.argmin(((Gs[cand] - mut) ** 2).sum(1))])
    return out


def run_pair(job):
    """One incumbent pair: mean utilities over reps for every condition and strategy."""
    pid, fix, mut, reps, lam, seed = job
    fix, mut = np.asarray(fix, float), np.asarray(mut, float)
    rng = np.random.default_rng(seed)
    ub, wb = farmer_sets(np.array([[fix, mut]]), lam)
    base, base_w2 = ub[0], (wb[0] ** 2).sum()
    pen = lam / 2 * SIGMA**2
    acc = {}
    for r in range(reps):
        Graw, z = _W["sets"][(pid * reps + r) % len(_W["sets"])]
        Gt = (Graw - _W["ctr"]) @ _W["A"].T + mut
        Yref = Gt @ BETAS.T
        for H in (1.0, H_TRIAL):
            Gs = Gt if H == 1 else np.linalg.solve(
                BETAS, (Yref + z * np.sqrt(Yref.var(0, ddof=1) * (1 - H) / H)).T).T
            ok = np.flatnonzero(((Gs >= 0) & (Gs <= 1)).all(1))
            pk = picks(fix, mut, Gs[ok], base, lam, rng)
            rel = Gt[ok[list(pk.values())]]
            u, W = farmer_sets(np.concatenate([np.broadcast_to([fix, mut], (len(rel), 2, 2)), rel[:, None]], 1), lam)
            det_c, pl_c = ("deterministic", "planting_s0.5") if H == 1 else ("trial_H0.33", "trial_H0.33_s0.5")
            for st, ui, wi in zip(pk, u, W):
                acc.setdefault((det_c, st), []).append(ui)
                acc.setdefault((pl_c, st), []).append(ui - pen * (wi**2).sum())
                acc.setdefault((det_c, st + "_w_new"), []).append(wi[2])
    rows = []
    for cond in ("deterministic", "planting_s0.5", "trial_H0.33", "trial_H0.33_s0.5"):
        b = base - (pen * base_w2 if cond.endswith("s0.5") else 0.0)
        wcond = "trial_H0.33" if cond.startswith("trial") else "deterministic"
        row = dict(pair_id=pid, condition=cond, Base=b, Base_sum_w2=base_w2,
                   PoB_w_new=np.mean(acc[(wcond, "PoB_w_new")]))
        for st in STRATS:
            row[st] = np.mean(acc[(cond, st)])
            row[st + "_sd"] = np.std(acc[(cond, st)], ddof=1)
        rows.append(row)
    return rows


def run_jobs(jobs, cand, rho, workers):
    t0, out = time.time(), []
    with mp.Pool(workers, initializer=_init, initargs=(str(cand), rho)) as pool:
        for i, rows in enumerate(pool.imap_unordered(run_pair, jobs, chunksize=4), 1):
            out.extend(rows)
            if i % 250 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} pairs, {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(out)


def metrics(d, threshold):
    """Paper metrics (paper_numbers.summarise) + decision rules, per condition."""
    d = pn.add_gains(pn.features(d.copy()), threshold)
    res = {}
    for cond, x in d.groupby("condition"):
        s = pn.summarise(x)
        k = x[x.keep]
        y = k.dom_All.to_numpy() == 1
        for name, rule in (("rule_v5", dr.paper_rule), ("rule_previous", dr.previous_rule)):
            p = rule(k)
            s[name] = {"precision": float((y & p).sum() / max(p.sum(), 1)), "recall": float((y & p).sum() / max(y.sum(), 1)),
                       "accuracy": float((y == p).mean()), "always_no_accuracy": float((~y).mean())}
        res[cond] = s
    return res, d


def flat(res):
    rows = []
    for cond, s in res.items():
        for k, v in s.items():
            if isinstance(v, dict):
                rows += [dict(condition=cond, metric=f"{k}.{kk}", value=vv) for kk, vv in v.items()]
            else:
                rows.append(dict(condition=cond, metric=k, value=v))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--pairs", type=int, default=5000)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--case-reps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--threshold", type=float, default=0.1, help="dominance threshold (0.1 = by at least 10 percent, paper V3)")
    ap.add_argument("--reuse", action="store_true", help="reuse <out_dir>/sim_raw.csv and cases.csv instead of rerunning the simulation")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cand_dir = HERE / "cand"

    # paper's results for a random sample of grid pairs
    paper = pn.add_gains(pn.features(pn.load(str(RESULTS))), a.threshold)
    keep_cols = ["pair_id", "condition", "g_fixed_1", "g_fixed_2", "g_mutable_1", "g_mutable_2", "Base",
                 "Clairvoyance", "PoB_w_new", "Base_sum_w2", "BeatBest", "BeatBestS", "PoB", "MaxMarket"]
    paper = paper[keep_cols]
    ids = np.sort(np.random.default_rng(a.seed).choice(paper.pair_id.unique(), a.pairs, replace=False))
    paper = paper[paper.pair_id.isin(ids)]
    # identical incumbents (g_fix == g_mut): a one-variety "portfolio" whose weight split is arbitrary
    # (the paper puts all area on one copy, the QP splits it), which shifts the planting base by up to 1.2.
    same = (paper.g_fixed_1 == paper.g_mutable_1) & (paper.g_fixed_2 == paper.g_mutable_2)
    print(f"excluded {paper.pair_id[same].nunique()} pairs with identical incumbents", flush=True)
    paper = paper[~same]
    ids = np.sort(paper.pair_id.unique())
    pos = paper[paper.condition == "deterministic"].set_index("pair_id")

    # 1. illustrative scenarios (rho_g = -0.4, lambda = 20), many reps
    print("illustrative scenarios", flush=True)
    jobs = [(i, f, m, a.case_reps, 20.0, a.seed + i) for i, (f, m) in enumerate(CASES.values())]
    if not (a.reuse and (out / "cases.csv").exists()):
        cs = run_jobs(jobs, cand_dir / "candidates_rho-0.4.csv.gz", -0.4, min(3, a.workers))
        cs["scenario"] = cs.pair_id.map(dict(enumerate(CASES)))
        cs.to_csv(out / "cases.csv", index=False)

    # 2. grid sample (rho_g = 0, lambda = 19.25)
    print(f"grid: {a.pairs} pairs x {a.reps} reps, {a.workers} workers", flush=True)
    jobs = [(int(p), pos.loc[p, ["g_fixed_1", "g_fixed_2"]].tolist(), pos.loc[p, ["g_mutable_1", "g_mutable_2"]].tolist(),
             a.reps, pn.GAMMA, a.seed + int(p)) for p in ids]
    raw = out / "sim_raw.csv"
    if a.reuse:
        sim = pd.read_csv(raw)
        sim = sim[sim.pair_id.isin(ids)]
        assert sim.pair_id.nunique() == len(ids), "sim_raw.csv does not cover the requested pairs"
    else:
        sim = run_jobs(jobs, cand_dir / "candidates_rho0.csv.gz", 0.0, a.workers)
        sim.to_csv(raw, index=False)  # saved before any check, so a failed check never loses the run
    sim = sim.merge(pos[["g_fixed_1", "g_fixed_2", "g_mutable_1", "g_mutable_2"]], left_on="pair_id", right_index=True)
    clair = paper.set_index(["pair_id", "condition"]).Clairvoyance
    src = {"deterministic": "deterministic", "planting_s0.5": "planting_s0.5",
           "trial_H0.33": "deterministic", "trial_H0.33_s0.5": "planting_s0.5"}
    sim["Clairvoyance"] = [clair[(p, src[c])] for p, c in zip(sim.pair_id, sim.condition)]
    # Base must equal the paper's base (same incumbents, same farmer problem). Planting: near-corner optima are
    # flat, so the incumbent weights (and the penalty on sum w^2) are fixed only up to solver tolerance;
    # we then use the paper's planting base (an incumbent property) and report the largest difference.
    pidx = paper.set_index(["pair_id", "condition"])
    key = list(zip(sim.pair_id, sim.condition.map(src)))
    gap = (sim.Base - pidx.Base.loc[key].to_numpy()).abs()
    det = sim.condition.isin(["deterministic", "trial_H0.33"])
    print(f"[check] base vs paper: max |diff| deterministic {gap[det].max():.1e}, planting {gap[~det].max():.1e}")
    assert gap[det].max() < 1e-6 and gap[~det].max() < 5e-3, "simulated base utility disagrees with the paper"
    sim.loc[~det, "Base"] = pidx.Base.loc[[k for k, d in zip(key, det) if not d]].to_numpy()
    # decision-rule inputs are incumbent features: take them from the paper (tied weights make sum w^2 ambiguous)
    sim["Base_sum_w2"] = pidx.Base_sum_w2.loc[key].to_numpy()
    sim.to_csv(out / "sim_pairs.csv", index=False)

    res_sim, dsim = metrics(sim.drop(columns=[c for c in sim.columns if c.endswith("_sd")] + ["Random"]), a.threshold)
    res_pap, _ = metrics(paper, a.threshold)
    # Random (no selection) baseline: raw gain, same pairs
    for cond, x in sim.groupby("condition"):
        res_sim[cond]["raw_Random"] = pn.dist(x.Random - x.Base)
    pd.concat([flat(res_sim).assign(source="simulation"), flat(res_pap).assign(source="paper_same_pairs")]).to_csv(
        out / "metrics_long.csv", index=False)
    json.dump({"threshold": a.threshold, "simulation": res_sim, "paper_same_pairs": res_pap}, open(out / "metrics.json", "w"), indent=1)
    dsim.to_parquet(out / "sim_gains.parquet")
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
