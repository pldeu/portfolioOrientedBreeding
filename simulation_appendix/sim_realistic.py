"""Appendix, part 2: the strategies in a realistic breeding program, Kansas envirotypes and noisy trials.

What changes relative to the paper's model (all quantities in genetic SD units of registered varieties, sigma_g = 1,
the unit of the paper's uncertainty extension):

Germplasm   2,000 doubled-haploid lines per cycle from 100 biparental crosses of inbred founders, 21 chromosomes,
            50 additive QTL per chromosome per trait (alphasimr_candidates.R, mode dh). The line cloud has
            covariance s_c^2 * G(rho_g) around g_mut: s_c = 1 means candidates vary as much as registered varieties.
            No [0,1]^2 box (that was a numerical convenience of the grid).
Envirotypes Target population of environments = Kansas 1950-2019 (default, --yields district) or 1950-2025
            (--yields state; --first-year 2005 --trend-deg 1 gives the earlier 21-year version). Each (year t, climate
            division l) is an envirotype theta_tl = clip((May PDSI + 4) / 8, 0, 1) on the paper's gradient beta(theta);
            yields are scaled by a productivity factor shared by all varieties: district mode s_tl = NASS district
            winter wheat yield / quadratic trend of the statewide yield (keeps district levels and district-specific
            year shocks; NASS stopped district estimates after 2019); state mode s_t = statewide yield / its trend.
Trials      Plot yield = s_tl beta(theta_tl)'g + GY + GL + GYL + e, with the variance components of German official
            winter wheat trials (Hartung, Laidig & Piepho 2023, Table 2, relative to sigma_g^2 = 13.27 (dt/ha)^2:
            GY 0.238, GL 0.170, GYL 0.725, e 0.705), the same source as the paper's planting-uncertainty value.
Program     PYT: 2,000 lines, 1 plot (1 year x 1 division), keep 200 on yield (all strategies).
            AYT: 200 lines x 4 divisions in a new year; each strategy keeps 20 by its own index.
            EYT: those 20 x 4 divisions x 2 further years; each strategy releases 1. The breeder estimates each
            line's two trait values by BLUP on all its plots (the design rows s_t beta(theta_tl) are known
            from envirotyping), and plans with the TPE and the residual variance below.
Farmer      Regional (statewide) yield of a variety in year t = weighted mean over divisions of s_tl beta(theta_tl)'g
            plus a variety x year shock with variance GY + GYL * sum(w_l^2) (division-level GxYxL averages over
            divisions; GL is constant across years, not a risk). Weights w_l: mean 1950-2019 harvested-area shares
            (district mode) or 1/9 (state mode). Farmers know these risks and re-optimise; lambda = 19.25.
Incumbents  The paper's grid pairs (random sample), known without error (long trial histories).

Usage: python sim_realistic.py <out_dir> [--pairs 1000] [--reps 20] [--workers 11] [--yields district|state]
                              [--first-year 1950] [--trend-deg 2]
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
import decision_rule as dr  # noqa: E402
from multi_env import farmer, moments  # noqa: E402

C, LAM = 0.1, 19.25
REF_YEARS = (1993, 2006)   # the paper's Kansas variety panel (Barkley et al. 2010): the trial-only breeder's record
VC = {"GY": 3.16, "GL": 2.25, "GYL": 9.62, "e": 9.36}   # Hartung et al. 2023, (dt/ha)^2
VG = 13.27                                              # genotype variance, same table
VC = {k: v / VG for k, v in VC.items()}                 # in sigma_g^2 units
N_DIV, N_PYT_KEEP, N_AYT_KEEP, N_AYT_DIV, N_EYT_DIV = 9, 200, 20, 4, 4
STRATS = ["BeatBest", "BeatBestS", "PoB", "MaxMarket", "Random"]
CASES = {"sc1": ([0.20, 0.15], [0.50, 0.55]), "sc2": ([0.60, 0.30], [0.10, 0.25]),
         "sc3": ([0.60, 0.20], [0.20, 0.60])}
RESULTS = HERE.parent / "data" / "simulation_results.parquet"  # the paper's simulation results (pair positions, Clairvoyance)


def beta(theta):
    return np.stack([1 - theta * (1 - C), C + theta * (1 - C)], -1)


def load_tpe(yields="district", first_year=1950, trend_deg=2, parts=False):
    """Plot design X (years, divisions, 2), statewide envirotypes (years, 2) and the statewide variety x year SD.
    Quadratic trend by default: over 1950-2025 it follows the post-1990 plateau (residual lag-1 correlation
    0.17 vs 0.32 for a linear trend)."""
    assert yields in ("district", "state")
    last = 2019 if yields == "district" else 2025
    pd_ = pd.read_csv(HERE / "data" / "kansas_division_may_pdsi_1950_2025.csv", comment="#")
    w = pd_[pd_.year.between(first_year, last)].pivot(index="year", columns="division", values="pdsi").sort_index()
    assert w.shape == (last + 1 - first_year, N_DIV) and w.notna().all().all()
    theta = np.clip((w.to_numpy() + 4) / 8, 0, 1)
    t = w.index.to_numpy(float)
    if yields == "state":
        yv = pd.read_csv(HERE / "data" / "kansas_wheat_yield_1950_2025.csv", comment="#").set_index("year") \
            .yield_bu_acre.loc[w.index].to_numpy(float)
        s = yv / np.polyval(np.polyfit(t, yv, trend_deg), t)
        S = np.repeat((s / s.mean())[:, None], N_DIV, 1)
        wts = np.full(N_DIV, 1 / N_DIV)
    else:
        d = pd.read_csv(HERE / "data" / "kansas_district_wheat_1950_2019.csv", comment="#")
        d = d[d.year.between(first_year, last)]
        Y = d.pivot(index="year", columns="division", values="yield_bu_acre").loc[w.index]
        A = d.pivot(index="year", columns="division", values="harvested_acres").loc[w.index]
        assert Y.shape == w.shape and list(Y.columns) == list(w.columns) and Y.notna().all().all()
        state = (Y * A).sum(1) / A.sum(1)                                   # = NASS statewide yield
        S = Y.to_numpy(float) / np.polyval(np.polyfit(t, state.to_numpy(float), trend_deg), t)[:, None]
        wts = (A.mean() / A.mean().sum()).to_numpy()
        S /= (S * wts).sum(1).mean()                                        # statewide productivity mean 1
    X = S[..., None] * beta(theta)                                          # (years, divisions, 2) plot design
    betas_reg = np.einsum("l,tli->ti", wts, X)                              # (years, 2) statewide
    sig_reg = np.sqrt(VC["GY"] + VC["GYL"] * (wts ** 2).sum())
    if parts:  # ingredients of X, for a breeder who observes theta with error
        return X, betas_reg, sig_reg, (S, theta, wts)
    return X, betas_reg, sig_reg


_W = {}


def _init(cand_path, rho, s_c, tpe, info="model"):
    cand = pd.read_csv(cand_path)
    cal = cand.loc[cand.rep == 0, ["g1", "g2"]].to_numpy()
    ctr, Lc = cal.mean(0), np.linalg.cholesky(np.cov(cal.T))
    Lg = np.linalg.cholesky(np.array([[1, rho], [rho, 1]]))
    # breeder's prior for a new line: genetic covariance s_c^2 G around g_mut (estimable from the program's own data)
    _W["prior_inv"] = np.linalg.inv(s_c ** 2 * np.array([[1, rho], [rho, 1]]))
    _W.update(A=s_c * Lg @ np.linalg.inv(Lc), ctr=ctr,
              sets=[x[["g1", "g2"]].to_numpy() for _, x in cand[cand.rep > 0].groupby("rep")])
    _W["X"], _W["betas"], _W["sig"], _W["parts"] = load_tpe(*tpe, parts=True)
    # "estimated:<tau>": the breeder's envirotype model uses theta observed with error, SD tau (see run_pair)
    _W["info"], _W["theta_err"] = (info.split(":")[0], float(info.split(":")[1])) if ":" in info else (info, 0.0)
    # "reference:<n>": n registered varieties, fixed traits spread uniformly over the paper's grid [0,1]^2
    _W["rec"] = np.arange(REF_YEARS[0], REF_YEARS[1] + 1) - tpe[1]
    assert _W["rec"].min() >= 0 and _W["rec"].max() < len(_W["betas"]), "REF_YEARS outside the TPE"
    _W["ref"] = np.random.default_rng(1).uniform(0, 1, (int(_W["theta_err"]), 2)) if _W["info"] in ("reference", "statewide") else None
    # trial info: plot-level variety-specific noise (GL, GYL, e) is replaced on the diagonal by the regional
    # variety x year variance GYL * sum(w^2); GY is real farmer risk and stays in the sample variance
    _W["adj"] = _W["sig"] ** 2 - VC["GY"] - VC["GL"] - VC["GYL"] - VC["e"]


def farm(G, betas=None):
    """Farmer optimum for variety sets G (N,k,2): true TPE by default, or the breeder's view `betas`."""
    betas = _W["betas"] if betas is None else betas
    return farmer(*moments(G, betas, np.full(len(betas), 1 / len(betas)), _W["sig"]), lam=LAM)


def scores(fix, mut, Gh, base, betas=None):
    """Strategy indices for estimated candidates Gh (n,2) under the breeder's TPE `betas` (default: the true one);
    PoB/MaxMarket by one block QP."""
    betas = _W["betas"] if betas is None else betas
    m, S = moments(Gh[:, None], betas, np.full(len(betas), 1 / len(betas)), _W["sig"])
    u, W = farm(np.concatenate([np.broadcast_to([fix, mut], (len(Gh), 2, 2)), Gh[:, None]], 1), betas)
    mm = np.where(u >= base + 1e-4 * abs(base), W[:, 2], 0.0)
    return {"BeatBest": m[:, 0], "BeatBestS": m[:, 0] - LAM / 2 * S[:, 0, 0], "PoB": u,
            "MaxMarket": mm + 1e-9 * (u - u.min()) / (np.ptp(u) + 1e-12)}  # MaxMarket ties -> higher utility


def emp_moments(Yv):
    """Breeder's trial-based moments, no environment model: Yv (N,v,k) plot yields of v varieties in the same k
    trial environments -> mean (N,v) and covariance (N,v,v) across environments. The diagonal is corrected by the
    known variance components (routinely estimated from the trial network) and the matrix projected onto the PSD
    cone, since a sample covariance from few environments can be indefinite after the correction."""
    m = Yv.mean(-1)
    D = Yv - m[..., None]
    S = D @ np.swapaxes(D, -1, -2) / (Yv.shape[-1] - 1) + _W["adj"] * np.eye(Yv.shape[1])
    ev, V = np.linalg.eigh(S)
    return m, (V * np.clip(ev, 1e-6, None)[..., None, :]) @ np.swapaxes(V, -1, -2)


def scores_trial(Yk, Yc):
    """Strategy indices from trial data only: Yk (2,k) incumbent check plots, Yc (n,k) candidate plots in the
    same environments. Same definitions as scores(), with empirical instead of model-based moments."""
    m, S = emp_moments(np.concatenate([np.broadcast_to(Yk, (len(Yc), 2, Yk.shape[1])), Yc[:, None]], 1))
    u, W = farmer(m, S, lam=LAM)
    base = farmer(*emp_moments(Yk[None]), lam=LAM)[0][0]
    mm = np.where(u >= base + 1e-4 * abs(base), W[:, 2], 0.0)
    return {"BeatBest": m[:, 2], "BeatBestS": m[:, 2] - LAM / 2 * S[:, 2, 2], "PoB": u,
            "MaxMarket": mm + 1e-9 * (u - u.min()) / (np.ptp(u) + 1e-12)}


def _psd_pow(A, k):
    ev, V = np.linalg.eigh(A)
    return (V * np.clip(ev, 1e-9, None) ** k) @ V.T


def shrink(x, mu, S_obs, S_err, match_spread):
    """Measurement-error correction of noisy design rows x (..., 2) with mean mu, observed covariance S_obs and known
    error covariance S_err (true covariance S = S_obs - S_err, PSD-projected): BLUP mu + S S_obs^-1 (x - mu) for point
    estimates, or mu + S^1/2 S_obs^-1/2 (x - mu) to give a sample the true spread."""
    S = _psd_pow(S_obs - S_err, 1)
    K = _psd_pow(S, 0.5) @ _psd_pow(S_obs, -0.5) if match_spread else S @ np.linalg.inv(S_obs)
    return mu + (x - mu) @ K.T


def blup(Xr, y, prior):
    """Per-line BLUP (posterior mean) of the two trait values: Xr (n,k,2), y (n,k) -> (n,2), prior N(prior, s_c^2 G),
    plot residuals treated as independent with the total plot variance (shortcut: ignores that plots of one line
    share GY within a year and GL within a division, which makes the shrinkage slightly too weak)."""
    s2 = sum(VC.values())
    A = np.swapaxes(Xr, -1, -2) @ Xr / s2 + _W["prior_inv"]
    b = (np.swapaxes(Xr, -1, -2) @ (y - Xr @ prior)[..., None])[..., 0] / s2
    return prior + np.linalg.solve(A, b[..., None])[..., 0]


def run_pair(job):
    pid, fix, mut, reps, seed = job
    fix, mut = np.asarray(fix, float), np.asarray(mut, float)
    rng = np.random.default_rng(seed)
    X = _W["X"]
    ub, wb = farm(np.array([[fix, mut]]))
    base = ub[0]
    acc = {s: [] for s in STRATS}
    acc.update({s + "_w": [] for s in STRATS})
    real, per_rep = [], []
    for r in range(reps):
        cset = (pid * reps + r) % len(_W["sets"])
        Gt = (_W["sets"][cset] - _W["ctr"]) @ _W["A"].T + mut
        n = len(Gt)
        yrs = rng.choice(X.shape[0], 4, replace=False)                       # PYT, AYT, EYT1, EYT2
        divs = [rng.choice(N_DIV, 1)] + [rng.choice(N_DIV, N_AYT_DIV, replace=False)] + \
               [rng.choice(N_DIV, N_EYT_DIV, replace=False) for _ in range(2)]
        slots = [(t, l) for t, ds in zip(yrs, divs) for l in ds]             # 1 + 4 + 8 plots per line
        GY = rng.normal(0, np.sqrt(VC["GY"]), (n, 4))
        GL = rng.normal(0, np.sqrt(VC["GL"]), (n, N_DIV))
        E = rng.normal(0, np.sqrt(VC["GYL"] + VC["e"]), (n, len(slots)))
        yi = {t: i for i, t in enumerate(yrs)}
        Xs = np.array([X[t, l] for t, l in slots])                           # (13,2) design rows
        Y = Gt @ Xs.T + GY[:, [yi[t] for t, _ in slots]] + GL[:, [l for _, l in slots]] + E   # (n,13) plots
        # the incumbents as checks in the same plots (drawn in both info modes: common random numbers)
        GYk, GLk = rng.normal(0, np.sqrt(VC["GY"]), (2, 4)), rng.normal(0, np.sqrt(VC["GL"]), (2, N_DIV))
        Ek = rng.normal(0, np.sqrt(VC["GYL"] + VC["e"]), (2, len(slots)))
        Yk = np.array([fix, mut]) @ Xs.T + GYk[:, [yi[t] for t, _ in slots]] + GLk[:, [l for _, l in slots]] + Ek
        trial = _W["info"] == "trial"
        Xb, bb, base_b = Xs, None, base          # the breeder's envirotype model: true unless estimated
        if _W["info"] == "estimated":
            # envirotypes known only through a covariate: theta + N(0, tau), clipped, for the trial plots and for the
            # long-term record of the target environments alike (own stream: common random numbers elsewhere)
            Sp, th, wts = _W["parts"]
            th_h = np.clip(th + np.random.default_rng([seed, r, 7]).normal(0, _W["theta_err"], th.shape), 0, 1)
            Xh = Sp[..., None] * beta(th_h)
            bb = np.einsum("l,tli->ti", wts, Xh)
            Xb = np.array([Xh[t, l] for t, l in slots])
            base_b = farm(np.array([[fix, mut]]), bb)[0][0]
        if _W["info"] == "reference":
            # trial data only: environments characterised by reference varieties. A network of registered varieties
            # with long records (known traits) is grown in every division and year, also in the past, in 3 replicates
            # (GL known from their history). Each environment's design row x_tl is the least-squares fit of their yields
            # on their traits, for the trial plots and for the long-term record of the target environments alike.
            Gr, wts = _W["ref"], _W["parts"][2]
            rr = np.random.default_rng([seed, r, 8])                       # own stream: common random numbers elsewhere
            T, L = X.shape[:2]
            Yr = X @ Gr.T + rr.normal(0, np.sqrt(VC["GY"]), (T, 1, len(Gr)))                 + rr.normal(0, np.sqrt(VC["GYL"] + VC["e"] / 3), (T, L, len(Gr)))
            P = np.linalg.inv(Gr.T @ Gr)
            Xh = Yr @ Gr @ P                                                   # noisy design rows, error cov ve * P
            # the breeder corrects for the known measurement error (variance components from the network's replicates):
            # trial rows by their BLUP (shrunk to the long-term mean), the target-region record by rescaling its spread
            # to the error-free covariance (the farmers' risk is the true spread, not the measured one)
            mu = Xh.reshape(-1, 2).mean(0)
            Xb = np.array([shrink(Xh[t, l], mu, np.cov(Xh.reshape(-1, 2).T), (VC["GY"] + VC["GYL"] + VC["e"] / 3) * P, False)
                           for t, l in slots])
            bh = np.einsum("l,tli->ti", wts, Xh)
            bb = shrink(bh, bh.mean(0), np.cov(bh.T), (VC["GY"] + (VC["GYL"] + VC["e"] / 3) * (wts ** 2).sum()) * P, True)
            base_b = farm(np.array([[fix, mut]]), bb)[0][0]
        if _W["info"] == "statewide":
            # alternative (not in the appendix): trial data only, at the resolution of the paper's Kansas data (Barkley et al. 2010): statewide yields of
            # n registered reference varieties (known traits from long records), every year, from the state's variety
            # trials (one site per division, 3 replicates). Each year's statewide design row is the least-squares fit
            # of their yields on their traits. The breeder's record of the target environments is only REF_YEARS
            # (the paper's panel); trial plots get their year's statewide row (no division detail).
            Gr, wts = _W["ref"], _W["parts"][2]
            rr = np.random.default_rng([seed, r, 8])                       # own stream: common random numbers elsewhere
            ve = VC["GY"] + (VC["GYL"] + VC["e"] / 3) * (wts ** 2).sum()   # statewide variety-year error variance
            P = np.linalg.inv(Gr.T @ Gr)
            xh = (_W["betas"] @ Gr.T + rr.normal(0, np.sqrt(ve), (len(_W["betas"]), len(Gr)))) @ Gr @ P   # error cov ve P
            rec = xh[_W["rec"]]
            # the breeder corrects for the known measurement error (variance components from the trials' replicates):
            # trial rows by their BLUP (shrunk to the record mean), the record by rescaling its spread to the error-free
            # covariance (the farmers' risk is the true spread, not the measured one)
            mu, S_obs = rec.mean(0), np.cov(rec.T)
            Xb = shrink(xh[[t for t, _ in slots]], mu, S_obs, ve * P, False)
            bb = shrink(rec, mu, S_obs, ve * P, True)
            base_b = farm(np.array([[fix, mut]]), bb)[0][0]

        pyt = np.argsort(-Y[:, 0])[:N_PYT_KEEP]                              # common first stage
        a = slice(0, 1 + N_AYT_DIV)
        sc2 = scores_trial(Yk[:, a], Y[pyt, a]) if trial else             scores(fix, mut, blup(np.broadcast_to(Xb[a], (len(pyt), 5, 2)), Y[pyt, a], mut), base_b, bb)
        picks = {"Random": int(rng.integers(n))}
        # BeatBest needs no environment model: in every information mode it selects on the mean of each line's plots,
        # the best estimate of its mean yield (a two-trait least-squares fit would only add noise)
        sc2["BeatBest"] = Y[pyt, a].mean(1)
        for st in STRATS[:-1]:
            ayt = pyt[np.argsort(-sc2[st])[:N_AYT_KEEP]]
            if st == "BeatBest":
                picks[st] = int(ayt[np.argmax(Y[ayt].mean(1))])
                continue
            if trial:
                picks[st] = int(ayt[np.argmax(scores_trial(Yk, Y[ayt])[st])])
                continue
            Gh3 = blup(np.broadcast_to(Xb, (len(ayt), len(slots), 2)), Y[ayt], mut)
            s3 = scores(fix, mut, Gh3, base_b, bb)[st]
            cand = np.flatnonzero(s3 >= s3.max() - 1e-9)
            picks[st] = int(ayt[cand[np.argmin(((Gh3[cand] - mut) ** 2).sum(1))]])
        rel = Gt[list(picks.values())]
        u, W = farm(np.concatenate([np.broadcast_to([fix, mut], (len(rel), 2, 2)), rel[:, None]], 1))
        for st, ui, wi in zip(picks, u, W):
            acc[st].append(ui)
            acc[st + "_w"].append(wi[2])
        per_rep.append(dict(pair_id=pid, rep=r, cand_set=cset, **{st: ui - base for st, ui in zip(picks, u)}))
        # realized response of the BeatBest release in mean yield, and its distance from g_mut
        real.append((_W["betas"].mean(0) @ (Gt[picks["BeatBest"]] - mut),
                     np.linalg.norm(Gt[picks["PoB"]] - mut)))
    row = dict(pair_id=pid, g_fixed_1=fix[0], g_fixed_2=fix[1], g_mutable_1=mut[0], g_mutable_2=mut[1],
               Base=base, Base_sum_w2=(wb[0] ** 2).sum(),
               bb_response=np.mean([x[0] for x in real]), pob_shift=np.mean([x[1] for x in real]))
    for st in STRATS:
        row[st] = np.mean(acc[st])
        row[st + "_sd"] = np.std(acc[st], ddof=1)
        row[st + "_w_new"] = np.mean(acc[st + "_w"])
    return row, per_rep


def run_jobs(jobs, cand, rho, s_c, workers, tpe, info="model"):
    """Returns (one row per pair, one row per pair x replicate with raw gains and the candidate set used)."""
    t0, out, reps = time.time(), [], []
    with mp.Pool(workers, initializer=_init, initargs=(str(cand), rho, s_c, tpe, info)) as pool:
        for i, (row, rr) in enumerate(pool.imap_unordered(run_pair, jobs, chunksize=2), 1):
            out.append(row)
            reps += rr
            if i % 100 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} pairs, {time.time() - t0:.0f}s", flush=True)
    return pd.DataFrame(out), pd.DataFrame(reps)


def summarise(d, threshold):
    """Raw-gain metrics in the paper's definitions (no Clairvoyance ceiling exists for this model)."""
    out = {"pairs": len(d), "bb_response_mean": float(d.bb_response.mean()), "pob_shift_mean": float(d.pob_shift.mean())}
    g = {s: d[s] - d.Base for s in STRATS}
    for s in STRATS:
        x = g[s]
        out[f"raw_{s}"] = {"mean": float(x.mean()), "median": float(x.median()), "p25": float(x.quantile(.25)),
                           "p75": float(x.quantile(.75)), "share_gt0": float((x > 1e-9).mean())}
        out[f"adoption_{s}"] = float(d[s + "_w_new"].mean())
    dom = {}
    for r in ["BeatBestS", "BeatBest", "MaxMarket"]:
        dom[r] = (g["PoB"] - g[r]) / (g[r].abs() + 1e-9) >= threshold
        out[f"dom_{r}"] = float(dom[r].mean())
        diff = g["PoB"] - g[r]
        out[f"vs_{r}"] = {"tie": float((diff.abs() <= 1e-6).mean()), "pob_better": float((diff > 1e-6).mean()),
                          "pob_worse": float((diff < -1e-6).mean())}
    y = (dom["BeatBestS"] & dom["BeatBest"] & dom["MaxMarket"]).to_numpy()
    out["dom_All"] = float(y.mean())
    out["pob_vs_random"] = float((g["PoB"] > g["Random"]).mean())
    f = d.copy()  # decision rules on the paper's own (two-envirotype) incumbent features
    fy = [f.g_fixed_1 + C * f.g_fixed_2, C * f.g_fixed_1 + f.g_fixed_2]
    my = [f.g_mutable_1 + C * f.g_mutable_2, C * f.g_mutable_1 + f.g_mutable_2]
    f["diff_yield"] = 0.5 * (fy[0] + fy[1]) - 0.5 * (my[0] + my[1])
    for name, rule in (("rule_v5", dr.paper_rule), ("rule_previous", dr.previous_rule)):
        p = rule(f)
        out[name] = {"precision": float((y & p).sum() / max(p.sum(), 1)), "recall": float((y & p).sum() / max(y.sum(), 1)),
                     "accuracy": float((y == p).mean()), "always_no_accuracy": float((~y).mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--pairs", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--case-reps", type=int, default=0, help="replicates of the three illustrative pairs (0: skip)")
    ap.add_argument("--rho", type=float, default=0.0, help="genetic correlation rho_g (the paper's grid uses 0)")
    ap.add_argument("--s-c", type=float, nargs="+", default=[0.5], help="spread of new lines relative to registered varieties")
    ap.add_argument("--info", nargs="+", default=["model", "trial"],
                    help="breeder's information: model = envirotype model known, trait values estimated; "
                         "trial = moments estimated from each line's own trial plots; reference:<n> = trial data only, environments characterised by n reference varieties in every division and year; statewide:<n> = the same with statewide yields of REF_YEARS only; estimated:<tau> = envirotype "
                         "model built on theta observed with error SD tau")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--yields", choices=["district", "state"], default="district")
    ap.add_argument("--first-year", type=int, default=1950)
    ap.add_argument("--trend-deg", type=int, default=2)
    ap.add_argument("--threshold", type=float, default=0.1, help="dominance threshold (0.1 = by at least 10 percent, paper V3)")
    ap.add_argument("--rescore", action="store_true", help="recompute metrics.json from <out_dir>/pairs.csv, no simulation")
    a = ap.parse_args()
    assert all(i in ("model", "trial") or (i.split(":")[0] in ("estimated", "reference", "statewide") and float(i.split(":")[1]) > 0)
               for i in a.info), a.info
    if a.rescore:
        p = pd.read_csv(Path(a.out_dir) / "pairs.csv")
        res = {tag: summarise(d, a.threshold) for tag, d in p.groupby("condition", sort=False)}
        json.dump({**res, "threshold": a.threshold}, open(Path(a.out_dir) / "metrics.json", "w"), indent=1)
        print("rescored", list(res))
        return 0
    tpe = (a.yields, a.first_year, a.trend_deg)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    X, betas, sig = load_tpe(*tpe)
    print(f"TPE {a.yields} yields from {a.first_year}, trend degree {a.trend_deg}: {X.shape[0]} years x {X.shape[1]} divisions; regional variety x year SD {sig:.3f} sigma_g; "
          f"plot residual SD {np.sqrt(sum(VC.values())):.3f} sigma_g", flush=True)

    pos = pd.read_parquet(RESULTS, columns=["pair_id", "condition", "g_fixed_1", "g_fixed_2", "g_mutable_1", "g_mutable_2"])
    pos = pos[pos.condition == "deterministic"].set_index("pair_id")
    ids = np.sort(np.random.default_rng(a.seed).choice(pos.index.unique(), a.pairs, replace=False))
    res, allpairs, allreps = {}, [], []
    cand = HERE / "cand" / f"dh_rho{a.rho:g}.csv.gz"
    assert cand.exists(), f"no candidate file {cand} (alphasimr_candidates.R, mode dh)"
    for s_c in a.s_c:
        for info in a.info:
            tag = f"sc{s_c:g}_{info}"
            print(tag, flush=True)
            if a.case_reps:
                jobs = [(i, f, m, a.case_reps, a.seed + i) for i, (f, m) in enumerate(CASES.values())]
                cs = run_jobs(jobs, cand, a.rho, s_c, min(3, a.workers), tpe, info)[0]
                cs["scenario"] = cs.pair_id.map(dict(enumerate(CASES)))
                cs.assign(condition=tag).to_csv(out / f"cases_{tag}.csv", index=False)
            jobs = [(int(p), pos.loc[p, ["g_fixed_1", "g_fixed_2"]].tolist(),
                     pos.loc[p, ["g_mutable_1", "g_mutable_2"]].tolist(), a.reps, a.seed + int(p)) for p in ids]
            d, rr = run_jobs(jobs, cand, a.rho, s_c, a.workers, tpe, info)
            allpairs.append(d.assign(condition=tag, s_c=s_c, info=info, rho=a.rho))
            allreps.append(rr.assign(condition=tag))
            res[tag] = summarise(d, a.threshold)
            print(f"  BeatBest mean-yield response {d.bb_response.mean():.3f} sigma_g; PoB - BeatBest "
                  f"{(d.PoB - d.BeatBest).mean():.4f}", flush=True)
            json.dump({**res, "threshold": a.threshold}, open(out / "metrics.json", "w"), indent=1)
    pd.concat(allpairs).to_csv(out / "pairs.csv", index=False)
    pd.concat(allreps).to_csv(out / "reps.csv", index=False)
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
