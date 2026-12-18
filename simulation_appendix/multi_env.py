"""Breeding strategies on AlphaSimR candidates, scored by a Gurobi farmer model with K envirotypes.

Envirotype models (all share the paper's trait gradient beta(theta) = (1 - theta(1-c), c + theta(1-c)),
so theta = 0 is the paper's E1 and theta = 1 is E2):
  two        theta in {0, 1}, p = 0.5                     (the paper's model; used as a check)
  continuum  7 evenly spaced theta in [0, 1], equal weight
  weather    one envirotype per year, Kansas May PDSI 1950-2025 (NOAA nClimDiv, statewide),
             theta = clip((PDSI + 4) / 8, 0, 1): extreme drought (PDSI <= -4) is pure E1,
             extreme wet (PDSI >= +4) pure E2. Each year has equal weight.
  weather_level  as weather (years 2005-2025 only), times a year productivity factor s_t (Kansas
             wheat yield over its linear trend, mean 1). On one line theta every yield is a + theta*b, so 'continuum'
             and 'weather' keep the paper's rank-one structure (correlations +-1); s_t adds a second,
             shared year effect, which is what makes real variety yields correlate at 0.8-0.9.
sigma: SD of independent variety-by-season yield shocks (the paper's planting uncertainty), which
makes yield correlations between varieties fall below +-1.

Farmer: max_w w'm - lam/2 w'Sw on the simplex. All candidate sets of one selection round are solved
as ONE block-diagonal QP in gurobipy. Usage:
  Rscript alphasimr_candidates.R 100 out_multi/candidates.csv
  python multi_env.py out_multi/candidates.csv out_multi [--reps N]
"""
import argparse
import sys
import time
from pathlib import Path

import gurobipy as gp
import numpy as np
import pandas as pd
import scipy.sparse as sp
from gurobipy import GRB

HERE = Path(__file__).parent
PDSI_CSV = HERE / "data" / "kansas_may_pdsi_1950_2025.csv"
YIELD_CSV = HERE / "data" / "kansas_wheat_yield.csv"
C, LAM, RHO, R = 0.1, 20.0, -0.4, 0.1          # = scenario_cases COMMON
SIGMAS = [0.0, 0.05, 0.5]                        # 0.5 = paper's planting-uncertainty condition
H_LEVELS = [1.0, 0.46]                           # 0.46 = plot h2 0.3, 2 trials
STRATS = ["BeatBest", "BeatBestS", "PoB", "MaxMarket", "Random"]
CASES = {  # code/scenario_cases/generate_scenarios.py; gains from reproduced/manifest.json
    "sc1": dict(fix=[0.20, 0.15], mut=[0.50, 0.55],
                paper=dict(BeatBest=0.0602, BeatBestS=0.0635, PoB=0.0635, MaxMarket=0.0376)),
    "sc2": dict(fix=[0.60, 0.30], mut=[0.10, 0.25],
                paper=dict(BeatBest=0.0201, BeatBestS=0.0000, PoB=0.0347, MaxMarket=0.0141)),
    "sc3": dict(fix=[0.60, 0.20], mut=[0.20, 0.60],
                paper=dict(BeatBest=0.0308, BeatBestS=0.0130, PoB=0.0315, MaxMarket=0.0083)),
}
B_REF = np.array([[1, C], [C, 1]])               # trial envirotypes: the two extremes
ENV = gp.Env(params={"OutputFlag": 0, "Threads": 1})


def env_model(name):
    if name == "two":
        theta, prob = np.array([0.0, 1.0]), np.array([0.5, 0.5])
    elif name == "continuum":
        theta = np.linspace(0, 1, 7)
        prob = np.full(7, 1 / 7)
    elif name in ("weather", "weather_level"):
        pdsi = pd.read_csv(PDSI_CSV, comment="#")
        assert len(pdsi) == 76 and pdsi.Value.notna().all(), "unexpected PDSI file"
        theta = np.clip((pdsi.Value.to_numpy(float) + 4) / 8, 0, 1)
        prob = np.full(len(theta), 1 / len(theta))
    else:
        raise ValueError(name)
    betas = np.stack([1 - theta * (1 - C), C + theta * (1 - C)], 1)  # (K,2)
    if name == "weather_level":  # year productivity: detrended Kansas wheat yield, mean 1
        # shortcut: yields only for 2005-2025 (no key-free source for earlier years), so this model
        # uses those 21 years; with a NASS QuickStats key, extend the CSV to 1950 and nothing else changes
        y = pd.read_csv(YIELD_CSV, comment="#").set_index("year").yield_bu_acre
        years = pdsi.Date.astype(str).str[:4].astype(int).to_numpy()
        keep = np.isin(years, y.index)
        assert keep.sum() >= 20, "too few years with both PDSI and yield"
        years, betas = years[keep], betas[keep]
        prob = np.full(keep.sum(), 1 / keep.sum())
        yv = y.loc[years].to_numpy(float)
        trend = np.polyval(np.polyfit(years, yv, 1), years)  # technology trend, not weather
        s = yv / trend
        betas = betas * (s / s.mean())[:, None]
    return betas, prob


def moments(G, betas, prob, sigma):
    """G: (N,k,2) sets of k varieties -> mean (N,k), covariance (N,k,k)."""
    Y = G @ betas.T                                       # (N,k,K)
    m = Y @ prob
    D = Y - m[..., None]
    S = np.einsum("nik,njk,k->nij", D, D, prob) + sigma**2 * np.eye(G.shape[1])
    return m, S


def farmer(m, S, lam=LAM):
    """Exact optimum of every set at once: u (N,), w (N,k)."""
    N, k = m.shape
    base = np.arange(N)[:, None, None] * k
    rows = np.broadcast_to(base + np.arange(k)[None, :, None], (N, k, k)).ravel()
    cols = np.broadcast_to(base + np.arange(k)[None, None, :], (N, k, k)).ravel()
    Q = sp.csr_matrix((S.ravel(), (rows, cols)), shape=(N * k, N * k))
    mdl = gp.Model(env=ENV)
    w = mdl.addMVar(N * k, lb=0.0, ub=1.0)
    mdl.addConstr(sp.kron(sp.eye(N), np.ones((1, k)), format="csr") @ w == 1)
    mdl.setObjective(m.ravel() @ w - lam / 2 * (w @ Q @ w), GRB.MAXIMIZE)
    mdl.optimize()
    if mdl.Status != GRB.OPTIMAL:
        raise RuntimeError(f"Gurobi status {mdl.Status}")
    W = np.clip(w.X.reshape(N, k), 0, 1)
    mdl.dispose()
    return (W * m).sum(1) - lam / 2 * np.einsum("ni,nij,nj->n", W, S, W), W


def closed_form_2env(m, d, lam=LAM):
    """Paper model only (K=2, sigma=0): rank-one variance -> optimum on a simplex edge. Check only."""
    kv = lam / 2 * 0.25
    best_u = np.full(len(m), -np.inf)
    for i, j in [(0, 1), (0, 2), (1, 2)][: 3 if m.shape[1] == 3 else 1]:
        dm, dd = m[:, i] - m[:, j], d[:, i] - d[:, j]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(np.abs(dd) < 1e-12, (dm > 0) * 1.0, (dm / (2 * kv) - d[:, j] * dd) / dd**2)
        t = np.clip(t, 0, 1)
        best_u = np.maximum(best_u, m[:, j] + t * dm - kv * (d[:, j] + t * dd) ** 2)
    return best_u


class Scenario:
    def __init__(self, fix, mut, betas, prob, sigma):
        self.fix, self.mut, self.betas, self.prob, self.sigma = np.array(fix), np.array(mut), betas, prob, sigma
        m, S = moments(np.array([[fix, mut]]), betas, prob, sigma)
        self.base = farmer(m, S)[0][0]
        self.inc_corr = S[0, 0, 1] / np.sqrt(S[0, 0, 0] * S[0, 1, 1])

    def with_candidates(self, Gc):
        sets = np.concatenate([np.broadcast_to([self.fix, self.mut], (len(Gc), 2, 2)), Gc[:, None]], 1)
        return farmer(*moments(sets, self.betas, self.prob, self.sigma))

    def pick_all(self, Gc, rng):
        """Index of each strategy's release among candidates Gc (the breeder's view)."""
        m, S = moments(Gc[:, None], self.betas, self.prob, self.sigma)
        u, W = self.with_candidates(Gc)
        scores = {
            "BeatBest": (m[:, 0], 1e-12),
            "BeatBestS": (m[:, 0] - LAM / 2 * S[:, 0, 0], 1e-12),
            "PoB": (u, 1e-7),
            "MaxMarket": (np.where(u >= self.base + 1e-4 * abs(self.base), W[:, 2], 0.0), 1e-6),
        }
        out = {"Random": int(rng.integers(len(Gc)))}
        for st, (s, tol) in scores.items():  # ties -> closest to g_mut (paper's tie-break)
            cand = np.flatnonzero(s >= s.max() - tol)
            out[st] = int(cand[np.argmin(((Gc[cand] - self.mut) ** 2).sum(1))])
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates")
    ap.add_argument("out_dir")
    ap.add_argument("--reps", type=int, default=None, help="use only the first N reps")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    # ---- self-checks: Gurobi farmer vs closed form, and the paper's analytic gains
    mm, dd = rng.uniform(0.2, 0.8, (500, 3)), rng.uniform(-0.5, 0.5, (500, 3))
    S = 0.25 * dd[:, :, None] * dd[:, None, :]
    gap = np.abs(farmer(mm, S)[0] - closed_form_2env(mm, dd)).max()
    print(f"[check] Gurobi vs closed-form farmer (K=2): max |du| = {gap:.2e}")
    assert gap < 1e-6, "Gurobi farmer disagrees with the closed form"

    Lg = np.linalg.cholesky(np.array([[1, RHO], [RHO, 1]]))
    rr, aa = np.meshgrid(np.sqrt(np.linspace(0, 1, 61)), np.linspace(0, 2 * np.pi, 361))
    disc = np.c_[(rr * np.cos(aa)).ravel(), (rr * np.sin(aa)).ravel()] @ Lg.T * R
    envs = {n: env_model(n) for n in ["two", "continuum", "weather", "weather_level"]}
    analytic, info = [], []
    for env_name, (betas, prob) in envs.items():
        for sigma in SIGMAS:
            for sc_name, sc in CASES.items():
                scen = Scenario(sc["fix"], sc["mut"], betas, prob, sigma)
                Gc = disc + scen.mut
                Gc = Gc[((Gc >= 0) & (Gc <= 1)).all(1)]
                picks = scen.pick_all(Gc, rng)
                del picks["Random"]
                u, _ = scen.with_candidates(Gc[list(picks.values())])
                for (st, _), ui in zip(picks.items(), u):
                    analytic.append(dict(scenario=sc_name, env=env_name, sigma=sigma, strategy=st,
                                         analytic_gain=ui - scen.base))
                info.append(dict(scenario=sc_name, env=env_name, sigma=sigma, K=len(prob),
                                 incumbent_yield_corr=scen.inc_corr, baseline_U=scen.base))
    analytic = pd.DataFrame(analytic)
    info = pd.DataFrame(info)
    chk = analytic[(analytic.env == "two") & (analytic.sigma == 0)].copy()
    chk["paper"] = [CASES[s]["paper"][st] for s, st in zip(chk.scenario, chk.strategy)]
    print(chk.round(4).to_string(index=False))
    tie = (chk.scenario == "sc1") & (chk.strategy == "MaxMarket")  # Gurobi MaxMarket has no tie-break
    assert (abs(chk.analytic_gain - chk.paper)[~tie] < 2e-3).all(), "analytic gains disagree with paper"
    print(info.round(3).to_string(index=False))

    # ---- simulation
    cand = pd.read_csv(a.candidates)
    cal = cand.loc[cand.rep == 0, ["g1", "g2"]].to_numpy()
    ctr, Lc = cal.mean(0), np.linalg.cholesky(np.cov(cal.T))
    Z = np.linalg.solve(Lc, (cal - ctr).T).T
    ang = np.linspace(0, 2 * np.pi, 73)[:-1]
    k_reach = (Z @ np.c_[np.cos(ang), np.sin(ang)].T).max(0).mean()
    A = R / k_reach * Lg @ np.linalg.inv(Lc)
    print(f"calibration: offspring corr {np.corrcoef(cal.T)[0, 1]:.2f}, best-of-{len(cal)} reach {k_reach:.2f} SD")

    reps = sorted(r for r in cand.rep.unique() if r > 0)[: a.reps]
    scen = {(s, e, sg): Scenario(CASES[s]["fix"], CASES[s]["mut"], *envs[e], sg)
            for s in CASES for e in envs for sg in SIGMAS}
    rows, t0 = [], time.time()
    for rep in reps:
        c = cand[cand.rep == rep]
        Graw, z = c[["g1", "g2"]].to_numpy(), c[["z1", "z2"]].to_numpy()
        for (s, e, sg), sc in scen.items():
            Gt = (Graw - ctr) @ A.T + sc.mut
            Yref = Gt @ B_REF.T
            vY = Yref.var(0, ddof=1)
            for H in H_LEVELS:
                Gs = Gt if H == 1 else np.linalg.solve(B_REF, (Yref + z * np.sqrt(vY * (1 - H) / H)).T).T
                ok = np.flatnonzero(((Gs >= 0) & (Gs <= 1)).all(1))
                picks = {st: ok[i] for st, i in sc.pick_all(Gs[ok], rng).items()}
                u, W = sc.with_candidates(Gt[list(picks.values())])   # scored on true values
                for (st, i), ui, wi in zip(picks.items(), u, W):
                    rows.append(dict(rep=rep, scenario=s, env=e, sigma=sg, H=H, strategy=st,
                                     g1=Gt[i, 0], g2=Gt[i, 1], gain=ui - sc.base, adoption=wi[2]))
        print(f"rep {rep}/{len(reps)}  {time.time() - t0:.0f}s", flush=True)
    res = pd.DataFrame(rows)
    assert (res.gain > -1e-6).all(), "adding a variety lowered optimal utility"
    res.to_csv(out / "releases.csv", index=False)

    keys = ["scenario", "env", "sigma", "H", "strategy"]
    summ = res.groupby(keys).agg(gain_mean=("gain", "mean"), gain_se=("gain", "sem"),
                                 adoption_mean=("adoption", "mean")).reset_index()
    wide = res.pivot_table(index=["rep"] + keys[:-1], columns="strategy", values="gain")
    pob_ge = pd.concat({st: (wide["PoB"] >= wide[st] - 1e-9) for st in STRATS}, axis=1)
    pob_ge = pob_ge.groupby(level=keys[:-1]).mean().stack().rename("pob_ge_share").reset_index()
    summ = summ.merge(pob_ge.rename(columns={"level_4": "strategy"}), on=keys, how="left")
    summ = summ.merge(analytic, on=["scenario", "env", "sigma", "strategy"], how="left")
    summ.to_csv(out / "summary.csv", index=False)
    info.to_csv(out / "env_info.csv", index=False)
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
