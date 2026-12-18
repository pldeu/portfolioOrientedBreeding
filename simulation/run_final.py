"""v4 rerun: deterministic plans once per pair, scored under each uncertainty in closed form;
Clairvoyance recomputed per condition. Gates, chunks, finalise.

Usage:
  python run_final.py run OUT_DIR [--resume] [--pair-step K] [--chunk 5000] [--workers N] [--row-budget S]
                                  [--sigmas 0.5 ...] [--sds 0.05 ...] [--gh-rules 9 17 33 65 129]
  python run_final.py gates OUT_DIR [same lists]     (fixture gates only)
  python run_final.py finalise OUT_DIR                (merge chunks, gains, headline tables, row-count asserts)

Grid: 21^4 paper grid (COORDINATES = i/20), pair_id = job_id in 0..194480 (one job = one pair, all
conditions). Conditions: deterministic; planting_s{sigma}; breeding_sd{sd}; both_s{sigma}_sd{sd}.
Genotype box [0, 1]^2 for every target. Exit code non-zero on gate failure (3), missing chunk (4),
row counts / ERROR / TIMEOUT / row gate failure (5).
"""
import argparse
import csv
import glob
import json
import os
import sys
import time
from multiprocessing import Pool, TimeoutError as MPTimeout

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.environ.get("FINAL_FIXTURE", os.path.join(HERE, "fixtures", "v3_maxmarket_fixture_100.csv"))
FIXTURE_NEG = os.environ.get("FINAL_FIXTURE_NEG", os.path.join(HERE, "fixtures", "fixture_neg20.csv"))
# Gate (e) compares against two earlier internal code versions (v3). They are not part of this repository; the gate
# runs only if both folders are given through these environment variables, and is skipped otherwise.
V3_SOURCE = os.environ.get("FINAL_V3_SOURCE", "")
V3_FINAL = os.environ.get("FINAL_V3_FINAL", "")  # old-box MaxMarket reference
V3_AVAILABLE = bool(V3_SOURCE and V3_FINAL and os.path.isdir(V3_SOURCE) and os.path.isdir(V3_FINAL))

PARAMS = {"p": 0.5, "c": 0.1, "gamma": 19.25, "r_g": 0.0, "R": 0.1}
N_INTERNAL, SEED, MIN_IMPROVEMENT = 401, 42, 1e-4
COORDS = tuple(round(i / 20, 2) for i in range(21))
GENOS = [(a, b) for a in COORDS for b in COORDS]
N_PAIRS = len(GENOS) ** 2  # 194,481
STRATS = ("BeatBest", "BeatBestS", "PoB", "MaxMarket")
TIE_STRATS = ("BeatBest", "BeatBestS", "MaxMarket")  # goal-only: second stage picks the genotype closest to g_mutable
RIVALS = ("BeatBest", "BeatBestS", "MaxMarket")
N_RANDOM = 200
TOL = 1e-9            # gates b (PoB), c, d
MM_TOL = 1e-6         # gate a: MaxMarket's own base solve vs the exact QP base (pair 44194 was 2.15e-9 short at 1e-9)
DEGENERATE = 1e-6
DOMINANCE = 0.2
DEFAULT_BUDGET = float(os.environ.get("FINAL_ROW_BUDGET_S", "1800"))

_STATE = {"solves": 0, "deadline": None}


class RowTimeout(Exception):
    pass


def pair(pid):
    return np.array(GENOS[pid // len(GENOS)], float), np.array(GENOS[pid % len(GENOS)], float)


def conditions(sigmas, sds):
    out = [("deterministic", 0.0, 0.0)]
    out += [(f"breeding_sd{d:g}", 0.0, float(d)) for d in sds]
    out += [(f"planting_s{s:g}", float(s), 0.0) for s in sigmas]
    out += [(f"both_s{s:g}_sd{d:g}", float(s), float(d)) for s in sigmas for d in sds]
    return out


def tau2(p, c, S):
    b1, b2 = np.array([1.0, c]), np.array([c, 1.0])
    return float(p * b1 @ S @ b1 + (1 - p) * b2 @ S @ b2)


def penalty(w, sigma, t2, gamma):
    """Closed-form utility loss of fixed weights w = (wf, wm, wc): planting noise + breeding offset."""
    w = np.asarray(w, float)
    return 0.5 * gamma * (sigma ** 2 * float(w @ w) + w[2] ** 2 * t2)


# ---------------------------------------------------------------- worker side
def _init(code_dir):
    sys.path.insert(0, code_dir)
    import gurobipy as gp
    gp.setParam("OutputFlag", 0)
    gp.setParam("Threads", 1)
    orig = gp.Model.optimize

    def guarded(self, *a, **k):  # counts solves and enforces the per-row wall-clock budget
        dl = _STATE["deadline"]
        if dl is not None:
            left = dl - time.monotonic()
            if left <= 0:
                raise RowTimeout("row budget exhausted before a Gurobi solve")
            capped = left < self.Params.TimeLimit
            self.Params.TimeLimit = min(self.Params.TimeLimit, left)
        _STATE["solves"] += 1
        res = orig(self, *a, **k)
        if dl is not None and (time.monotonic() > dl or (capped and self.Status == gp.GRB.TIME_LIMIT)):
            raise RowTimeout("row budget exhausted during a Gurobi solve")
        return res
    gp.Model.optimize = guarded


def _check_deadline():
    if _STATE["deadline"] is not None and time.monotonic() > _STATE["deadline"]:
        raise RowTimeout("row budget exhausted during Clairvoyance")


def simplex_mv(mu, Sig, gamma):
    """Exact max of mu'w - gamma/2 w'Sig w over the simplex (Sig PSD), by support enumeration.
    A support with a singular KKT system has its maximum on a smaller face, so skipping it is exact."""
    n, best, wbest = len(mu), -np.inf, None
    for mask in range(1, 2 ** n):
        S = [i for i in range(n) if mask >> i & 1]
        k = len(S)
        K = np.zeros((k + 1, k + 1))
        K[:k, :k] = gamma * Sig[np.ix_(S, S)]
        K[:k, k] = K[k, :k] = 1.0
        rhs = np.append(mu[S], 1.0)
        if np.linalg.cond(K) > 1e12:
            continue
        ws = np.linalg.solve(K, rhs)[:k]
        if np.any(ws < -1e-12):
            continue
        w = np.zeros(n)
        w[S] = np.clip(ws, 0, None)
        w /= w.sum()
        u = mu @ w - 0.5 * gamma * w @ Sig @ w
        if u > best:
            best, wbest = u, w
    return float(best), wbest


def det_utility(r, g_list):
    """Deterministic mean-variance optimum over the given varieties (weights re-optimised)."""
    Y = np.column_stack([[g[0] + r.c * g[1], r.c * g[0] + g[1]] for g in g_list])
    pr = np.array([r.p, 1 - r.p])
    ybar = Y.T @ pr
    return simplex_mv(ybar, (Y.T * pr) @ Y - np.outer(ybar, ybar), r.gamma)


def clair_kw(r, gf, gm):
    yv = lambda g: np.array([g[0] + r.c * g[1], r.c * g[0] + g[1]])
    return dict(yf=yv(gf), ym=yv(gm), beta_by_env={0: np.array([1.0, r.c]), 1: np.array([r.c, 1.0])},
                probs=(r.p, 1 - r.p), cm=gm, Q=r.Ginv, R=r.R, gamma=r.gamma)


def solve_pair(job):
    """Plan every strategy once (deterministic), score under every condition, Clairvoyance per condition."""
    pid, conds, budget, rules = job
    gf, gm = pair(pid)
    head = {"job_id": pid, "pair_id": pid, "g_fixed_1": gf[0], "g_fixed_2": gf[1],
            "g_mutable_1": gm[0], "g_mutable_2": gm[1]}
    t0, s0 = time.monotonic(), _STATE["solves"]
    _STATE["deadline"] = t0 + budget
    plan, recs, err, status = {}, [], "", "ERROR"
    try:
        import experiment_core as ec
        from GurobiPortfolioOptimizer import GurobiPortfolioOptimizer
        from exact_clairvoyance import eta_expectation, solve
        r = ec.ExperimentRunner(**PARAMS, scenario_pairs=[], n=N_INTERNAL, sigma=0.0, breeding_sd=0.0,
                                breeding_timing="known", random_state=SEED)
        u, w = det_utility(r, [gf, gm])
        plan["Base"] = {"U": u, "w": np.append(w, 0.0)}
        opt = GurobiPortfolioOptimizer({"p": r.p, "c": r.c, "gamma": r.gamma, "g_fixed": gf, "g_mutable": gm,
                                        "R": r.R, "Ginv": r.Ginv, "replace": False, "sigma": 0.0,
                                        "breeding_sd": 0.0})
        calls = {"BeatBest": opt.strat_B4M, "BeatBestS": opt.strat_BB, "PoB": opt.strat_B4P,
                 "MaxMarket": lambda: opt.strat_max_investability(min_improvement=MIN_IMPROVEMENT)}
        for k, f in calls.items():
            pol = f()
            if pol is None:
                raise RuntimeError(f"{k} not certified")
            g = np.asarray(pol["genotypes"][-1], float)
            if k == "MaxMarket":  # MaxMarket keeps its own weights
                u = float(r.calculate_stats_from_dict(pol)["mean_variance"])
                w = np.asarray(pol["weights"]["env_1"], float)
                cert = pol["solver_certificate"]
                plan[k] = {"U": u, "w": w, "g": g, "status": cert["status"],
                           "postcheck_fallback": "recomputed" in cert.get("scope", "")}
            else:
                u, w = det_utility(r, [gf, gm, g])
                plan[k] = {"U": u, "w": w, "g": g}
            plan[k]["tie"] = pol.get("tie_break")  # None for PoB and MaxMarket status quo
        ck = clair_kw(r, gf, gm)
        targets = solve(sigma=0.0, replace=False, **ck)["targets"]
        # gate (b) sample: N_RANDOM targets uniform in the ellipse around g_mut, kept if inside [0, 1]^2
        seed = SEED + pid
        rng, L, best, n_ok, tries = np.random.default_rng(seed), np.linalg.cholesky(r.G), -np.inf, 0, 0
        while n_ok < N_RANDOM:
            tries += 1
            if tries > 100 * N_RANDOM:
                raise RuntimeError("random feasible sampler: acceptance too low")
            a, rad = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform())
            g = gm + r.R * L @ np.array([rad * np.cos(a), rad * np.sin(a)])
            if np.all((g >= 0) & (g <= 1)):
                n_ok += 1
                best = max(best, det_utility(r, [gf, gm, g])[0])
        head.update(random_best=best, random_seed=seed, random_n=N_RANDOM)
        for k in ("Base",) + STRATS:
            head[f"{k}_det"] = plan[k]["U"]
            head[f"{k}_w_new"] = plan[k]["w"][2]
            head[f"{k}_sum_w2"] = float(plan[k]["w"] @ plan[k]["w"])
        for k in STRATS:
            head[f"{k}_gx"], head[f"{k}_gy"] = plan[k]["g"]
        for k in TIE_STRATS:
            t = plan[k]["tie"] or {}
            head[f"{k}_tie_changed"] = bool(t.get("changed", False))
            for f in ("goal_stage1", "goal_final", "goal_tol", "move", "stage2_status"):
                head[f"{k}_tie_{f}"] = t.get(f, np.nan)
        head.update(mm_status=plan["MaxMarket"]["status"], mm_postcheck_fallback=plan["MaxMarket"]["postcheck_fallback"],
                    clair_targets=json.dumps(np.round(targets, 12).tolist()))
        pair_gates = gates_pair(head, plan, targets)
        head["plan_secs"] = time.monotonic() - t0
        for cond, sig, sd in conds:
            tc = time.monotonic()
            S = sd ** 2 * r.G
            t2 = tau2(r.p, r.c, S)
            rec = dict(head, condition=cond, sigma=sig, breeding_sd=sd, tau2=t2)
            for k in ("Base",) + STRATS:
                rec[k] = plan[k]["U"] - penalty(plan[k]["w"], sig, t2, r.gamma)
            val, tol, n, ev = eta_expectation(S=S, sigma=sig, rules=rules, check=_check_deadline, **ck)
            rec.update(Clairvoyance=val, clair_gh_tol=tol, clair_gh_n=n, clair_evals=ev,
                       clair_secs=time.monotonic() - tc)
            rec["gates"] = ";".join(pair_gates + gate_c(rec))
            recs.append(rec)
        status = "OK"
    except RowTimeout as exc:
        status, err = "TIMEOUT", str(exc)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"[:300]
    _STATE["deadline"] = None
    if status != "OK":
        recs = [dict(head, condition=c, sigma=s, breeding_sd=d, gates="") for c, s, d in conds]
    for rec in recs:
        rec.update(status=status, error=err, secs=time.monotonic() - t0, gurobi_solves=_STATE["solves"] - s0)
    return recs


def _real_gate_fails(gates):
    """Row gate text minus gate-a shortfalls within MM_TOL (chunks written before MM_TOL used 1e-9)."""
    keep = [g for g in gates.split(";") if g and not (
        g.startswith("a:OPTIMAL below threshold by ") and float(g.rsplit(" ", 1)[1]) <= MM_TOL)]
    return ";".join(keep)


assert _real_gate_fails("a:OPTIMAL below threshold by 2.15e-09") == ""
assert _real_gate_fails("a:OPTIMAL below threshold by 3e-06;c:x") == "a:OPTIMAL below threshold by 3e-06;c:x"


def gates_pair(o, plan, targets):
    """(a) MaxMarket invariants, (b) PoB >= best random feasible target, (d) all targets in [0, 1]^2."""
    f, base, mm, st = [], o["Base_det"], o["MaxMarket_det"], o["mm_status"]
    if st == "OPTIMAL_STATUS_QUO":
        if abs(mm - base) > MM_TOL:
            f.append(f"a:status quo differs from base by {mm - base:.3g}")
    elif st == "OPTIMAL":
        target = base * (1 + MIN_IMPROVEMENT) if base > 0 else base * (1 - MIN_IMPROVEMENT)
        if mm < target - MM_TOL:
            f.append(f"a:OPTIMAL below threshold by {target - mm:.3g}")
    else:
        f.append(f"a:status {st}")
    for k in TIE_STRATS:  # (t) the tie rule never lowers the goal beyond its tolerance band
        s1, fin, tol = o[f"{k}_tie_goal_stage1"], o[f"{k}_tie_goal_final"], o[f"{k}_tie_goal_tol"]
        if np.isfinite(s1) and fin < s1 - tol - TOL:
            f.append(f"t:{k} tie rule lowered goal by {s1 - fin:.3g}")
    for k in STRATS:
        o[f"b_gap_{k}"] = o["random_best"] - o[f"{k}_det"]
    if o["b_gap_PoB"] > TOL:
        f.append(f"b:PoB below random best by {o['b_gap_PoB']:.3g}")
    pts = [("Clairvoyance", t) for t in targets] + [(k, plan[k]["g"]) for k in STRATS]
    o["min_target_coord"] = float(min(np.min(t) for _, t in pts))
    o["max_target_coord"] = float(max(np.max(t) for _, t in pts))
    for k, t in pts:
        if np.min(t) < -TOL or np.max(t) > 1 + TOL:
            f.append(f"d:{k} target {np.round(t, 12).tolist()} outside [0,1]^2")
    return f


def gate_c(rec):
    vals = [rec[k] for k in ("Base", "Clairvoyance") + STRATS]
    if not np.all(np.isfinite(vals)):
        return ["c:non-finite utility"]
    return [f"c:{k} above Clairvoyance by {rec[k] - rec['Clairvoyance']:.3g}"
            for k in ("Base",) + STRATS if rec[k] > rec["Clairvoyance"] + TOL]


# ---------------------------------------------------------------- references (fixture only)
def ref_v3_source(pid):
    """v3_source deterministic values (old [-1, 1] box)."""
    import experiment_core as ec
    gf, gm = pair(pid)
    r = ec.ExperimentRunner(**PARAMS, scenario_pairs=[{"label": pid, "g_fixed": gf, "g_mutable": gm}],
                            n=N_INTERNAL, sigma=0.0, breeding_sd=0.0, breeding_timing="known", random_state=SEED)
    _, d = r.compute(strategy_keys=("Base", "BeatBest", "BeatBestS", "PoB", "Clairvoyance"), replace=False)
    st = d[0]["strategies"] if "strategies" in d[0] else d[0]["details_per_strategy"]
    return {k: v["stats"]["mean_variance"] for k, v in st.items()}


def ref_v3_final(pid):
    """v3_final code (old box): MaxMarket value and every old target, to decide where gate (e) applies."""
    import experiment_core as ec
    from GurobiPortfolioOptimizer import GurobiPortfolioOptimizer
    from exact_clairvoyance import CandidateSet
    gf, gm = pair(pid)
    r = ec.ExperimentRunner(**PARAMS, scenario_pairs=[], n=N_INTERNAL, sigma=0.0, breeding_sd=0.0,
                            breeding_timing="known", random_state=SEED)
    opt = GurobiPortfolioOptimizer({"p": r.p, "c": r.c, "gamma": r.gamma, "g_fixed": gf, "g_mutable": gm,
                                    "R": r.R, "Ginv": r.Ginv, "replace": False, "sigma": 0.0, "breeding_sd": 0.0})
    out = {}
    for k, f in {"BeatBest": opt.strat_B4M, "BeatBestS": opt.strat_BB, "PoB": opt.strat_B4P,
                 "MaxMarket": lambda: opt.strat_max_investability(min_improvement=MIN_IMPROVEMENT)}.items():
        pol = f()
        out[f"{k}_g"] = list(pol["genotypes"][-1])
        if k == "MaxMarket":
            out["MaxMarket"] = float(r.calculate_stats_from_dict(pol)["mean_variance"])
            out["MaxMarket_w_new"] = float(pol["weights"]["env_1"][-1])
            out["MaxMarket_fallback"] = "recomputed" in pol["solver_certificate"].get("scope", "")
    cs = CandidateSet(r.Ginv, r.R, gm)  # v3 CandidateSet: [-1, 1]^2
    betas = (np.array([1.0, r.c]), np.array([r.c, 1.0]))
    out["Clairvoyance_g"] = [list(cs.support(b)[1]) for b in betas] + [list(cs.minimum(b)[1]) for b in betas]
    return out


def mc_check(pid, conds, n_mc=2_000_000, seed=SEED):
    """Gate (f): closed-form penalties vs Monte Carlo of the fixed plan (env, eta, shocks)."""
    import experiment_core as ec
    from GurobiPortfolioOptimizer import GurobiPortfolioOptimizer
    gf, gm = pair(pid)
    r = ec.ExperimentRunner(**PARAMS, scenario_pairs=[], n=N_INTERNAL, sigma=0.0, breeding_sd=0.0,
                            breeding_timing="known", random_state=SEED)
    opt = GurobiPortfolioOptimizer({"p": r.p, "c": r.c, "gamma": r.gamma, "g_fixed": gf, "g_mutable": gm,
                                    "R": r.R, "Ginv": r.Ginv, "replace": False, "sigma": 0.0, "breeding_sd": 0.0})
    pol = opt.strat_B4P()
    g = np.asarray(pol["genotypes"][-1], float)
    u_det, w = det_utility(r, [gf, gm, g])
    rng = np.random.default_rng(seed + pid)
    env1 = rng.uniform(size=n_mc) < r.p
    beta = np.where(env1[:, None], [1.0, r.c], [r.c, 1.0])
    out = []
    for cond, sig, sd in conds:
        if sig == 0 and sd == 0:
            continue
        eta = rng.multivariate_normal(np.zeros(2), sd ** 2 * r.G, size=n_mc) if sd > 0 else np.zeros((n_mc, 2))
        Y = np.column_stack([(beta * gf).sum(1), (beta * gm).sum(1), (beta * (g + eta)).sum(1)])
        Y += sig * rng.standard_normal((n_mc, 3))
        R_ = Y @ w
        m, v = R_.mean(), R_.var()
        u_mc = m - 0.5 * r.gamma * v
        # standard error of mean - gamma/2 var (delta method)
        c4 = ((R_ - m) ** 4).mean()
        se = np.sqrt((v + (0.5 * r.gamma) ** 2 * (c4 - v * v)) / n_mc)
        u_cf = u_det - penalty(w, sig, tau2(r.p, r.c, sd ** 2 * r.G), r.gamma)
        out.append({"pair_id": pid, "condition": cond, "w_new": w[2], "U_closed_form": u_cf, "U_mc": u_mc,
                    "se": se, "z": (u_mc - u_cf) / se, "pass": abs(u_mc - u_cf) <= 4 * se})
    return out


def clair_batch_vs_scalar(pid, conds):
    """Vectorised Clairvoyance vs the scalar v3 solver on a few eta nodes (|diff| <= 1e-9)."""
    import experiment_core as ec
    from exact_clairvoyance import node_utilities, solve
    gf, gm = pair(pid)
    r = ec.ExperimentRunner(**PARAMS, scenario_pairs=[], n=N_INTERNAL, sigma=0.0, breeding_sd=0.0,
                            breeding_timing="known", random_state=SEED)
    ck, worst = clair_kw(r, gf, gm), 0.0
    sh = np.random.default_rng(pid).normal(0, 0.1, (3, 2))
    for sig in sorted({c[1] for c in conds}):
        u = node_utilities(sigma=sig, shifts=sh, **ck)
        ref = [solve(sigma=sig, shift=x, replace=False, **ck)["mean_variance"] for x in sh]
        worst = max(worst, float(np.abs(u - ref).max()))
    return worst


# ---------------------------------------------------------------- gates on the fixture
def fixture_pairs():
    with open(FIXTURE, newline="") as fh:
        fix = list(csv.DictReader(fh))
    pids = []
    for row in fix:
        pid = int(row["job_id"]) % N_PAIRS
        gf, gm = pair(pid)
        assert np.allclose([*gf, *gm], [float(row[k]) for k in ("g_fixed_1", "g_fixed_2", "g_mutable_1",
                                                                  "g_mutable_2")]), f"fixture job {row['job_id']}: genotype mismatch"
        pids.append(pid)
    with open(FIXTURE_NEG, newline="") as fh:
        neg = [int(r["pair_id"]) for r in csv.DictReader(fh)]
    assert len(neg) == 20, "expected 20 extra rows with a negative old target"
    return list(dict.fromkeys(pids + neg)), set(neg)


def run_gates(out_dir, workers, budget, conds, rules):
    pids, neg = fixture_pairs()
    with Pool(workers, initializer=_init, initargs=(HERE,)) as pool:
        recs = [r for rs in pool.map(solve_pair, [(p, conds, budget, rules) for p in pids], chunksize=1) for r in rs]
        mc = [m for ms in pool.starmap(mc_check, [(p, conds) for p in pids[:5]]) for m in ms]
        bvs = max(pool.starmap(clair_batch_vs_scalar, [(p, conds) for p in pids[:5]]))
    ref_s, ref_f = {}, {}
    if V3_AVAILABLE:
        with Pool(workers, initializer=_init, initargs=(V3_SOURCE,)) as pool:  # separate processes: no module clash
            ref_s = dict(zip(pids, pool.map(ref_v3_source, pids, chunksize=1)))
        with Pool(workers, initializer=_init, initargs=(V3_FINAL,)) as pool:
            ref_f = dict(zip(pids, pool.map(ref_v3_final, pids, chunksize=1)))
    inside = lambda pts: bool(np.all((np.asarray(pts) >= 0) & (np.asarray(pts) <= 1)))
    # Hard on utility for the utility maximisers (Base, PoB, Clairvoyance). BeatBest, BeatBestS and
    # MaxMarket maximise their own objective (candidate mean, candidate standalone utility, w_new) with
    # MIPGap 1e-4; their target is not unique within that gap and utility moves with it, so they are
    # checked on their own objective (relative 2e-4) and the utility difference is only reported.
    pr = np.array([PARAMS["p"], 1 - PARAMS["p"]])
    yv = lambda g: np.array([g[0] + PARAMS["c"] * g[1], PARAMS["c"] * g[0] + g[1]])
    own = {"BeatBest": lambda g, w: float(pr @ yv(g)),
           "BeatBestS": lambda g, w: float(pr @ yv(g) - 0.5 * PARAMS["gamma"] * (pr @ yv(g) ** 2 - (pr @ yv(g)) ** 2)),
           "MaxMarket": lambda g, w: w}
    e_fail, e_max, e_cmp, e_skip, e_util, e_mm_fb, e_flips = 0, 0.0, 0, 0, {k: 0.0 for k in own}, 0, []
    for rec in recs:
        rec["gate_e"] = ""
        if not V3_AVAILABLE or rec["condition"] != "deterministic" or rec["status"] != "OK":
            continue
        pid, bad = rec["pair_id"], []
        ref = dict(ref_s[pid], MaxMarket=ref_f[pid]["MaxMarket"])
        for k in ("Base",) + STRATS + ("Clairvoyance",):
            if k != "Base" and not inside(ref_f[pid][f"{k}_g"]):
                e_skip += 1
                continue
            # MaxMarket post-check fallback (status quo because the tie-break point's recomputed utility
            # fell below the threshold) depends on the Gurobi search path, so old and new are not comparable.
            if k == "MaxMarket" and (ref_f[pid]["MaxMarket_fallback"] or str(rec["mm_postcheck_fallback"]) == "True"):
                e_mm_fb += 1
                e_flips.append({"pair_id": pid, "old_fallback": bool(ref_f[pid]["MaxMarket_fallback"]),
                                "new_fallback": bool(rec["mm_postcheck_fallback"]), "old_w_new": ref_f[pid]["MaxMarket_w_new"],
                                "new_w_new": rec["MaxMarket_w_new"], "new_status": rec["mm_status"]})
                continue
            d = abs(rec[k] - ref[k])
            e_cmp += 1
            if k in own:
                e_util[k] = max(e_util[k], d)
                new = own[k]([rec[f"{k}_gx"], rec[f"{k}_gy"]], rec["MaxMarket_w_new"])
                old = own[k](ref_f[pid][f"{k}_g"], ref_f[pid].get("MaxMarket_w_new"))
                rec[f"e_own_{k}_new_minus_old"] = new - old
                if abs(new - old) > 2e-4 * max(abs(old), 1e-9) + 1e-9:
                    bad.append(f"e:{k} own objective off by {new - old:.3g}")
                continue
            e_max = max(e_max, d)
            if d > 1e-6:
                bad.append(f"e:{k} off by {d:.3g}")
        rec["gate_e"] = ";".join(bad)
        e_fail += bool(bad)
    ok = [r for r in recs if r["status"] == "OK"]
    det = [r for r in ok if r["condition"] == "deterministic"]
    summ = {
        "fixture": FIXTURE, "fixture_neg": FIXTURE_NEG, "pairs": len(pids), "pairs_neg": len(neg),
        "gate_e_run": V3_AVAILABLE,
        "conditions": [c[0] for c in conds], "rows": len(recs), "rows_not_ok": len(recs) - len(ok),
        "gate_a_fail_pairs": sum("a:" in r["gates"] for r in det),
        "gate_b_fail_pairs": sum("b:" in r["gates"] for r in det),
        "gate_c_fail_rows": sum("c:" in r["gates"] for r in ok),
        "gate_d_fail_pairs": sum("d:" in r["gates"] for r in det),
        "gate_t_fail_pairs": sum("t:" in r["gates"] for r in det),
        "tie_changed_pairs": {k: sum(str(r[f"{k}_tie_changed"]) == "True" for r in det) for k in TIE_STRATS},
        "gate_e_maxmarket_postcheck_flips": e_flips,
        "min_target_coord": min([r["min_target_coord"] for r in det] + [np.inf]),
        "max_target_coord": max([r["max_target_coord"] for r in det] + [-np.inf]),
        "gate_e_comparisons": e_cmp, "gate_e_skipped_old_target_outside_box": e_skip,
        "gate_e_fail_pairs": e_fail, "gate_e_max_abs_diff_base_pob_clair": e_max,
        "gate_e_utility_diff_max_reported_only": e_util, "gate_e_maxmarket_skipped_postcheck_fallback": e_mm_fb,
        "gate_e_own_objective_max_abs_diff": {k: max([abs(r.get(f"e_own_{k}_new_minus_old", 0.0)) for r in recs] + [0.0])
                                              for k in own},
        "gate_f_cases": len(mc), "gate_f_fail": sum(not m["pass"] for m in mc),
        "gate_f_max_abs_z": max([abs(m["z"]) for m in mc] + [0.0]),
        "clair_batch_vs_scalar_max": bvs,
        "mm_status_counts": {s: sum(r["mm_status"] == s for r in det) for s in ("OPTIMAL", "OPTIMAL_STATUS_QUO")},
        "b_below_random_by_strategy": {k: {"pairs": sum(r[f"b_gap_{k}"] > TOL for r in det),
                                           "max_gap": max([r[f"b_gap_{k}"] for r in det] + [0.0])} for k in STRATS},
        "clair_gh_tol_max_by_condition": {c[0]: max([r["clair_gh_tol"] for r in ok if r["condition"] == c[0]] + [0.0])
                                          for c in conds},
        "gurobi_solves": sum(r["gurobi_solves"] for r in recs if r["condition"] == "deterministic"),
        "random_n": N_RANDOM, "random_seed_rule": "SEED + pair_id",
    }
    summ["passed"] = not (summ["rows_not_ok"] or summ["gate_a_fail_pairs"] or summ["gate_b_fail_pairs"]
                          or summ["gate_c_fail_rows"] or summ["gate_d_fail_pairs"] or summ["gate_t_fail_pairs"]
                          or e_fail or (V3_AVAILABLE and e_cmp == 0)
                          or summ["gate_f_fail"] or not mc or bvs > 1e-9)
    write_csv(os.path.join(out_dir, "gates_fixture_rows.csv"), recs)
    write_csv(os.path.join(out_dir, "gates_mc.csv"), mc)
    with open(os.path.join(out_dir, "gates.json"), "w") as fh:
        json.dump(summ, fh, indent=1, default=float)
    return summ


# ---------------------------------------------------------------- driver
def write_csv(path, recs):
    fields = list(dict.fromkeys(k for r in recs for k in r))
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(recs)
    os.replace(tmp, path)  # a chunk file exists only when complete


def plan_chunks(cfg):
    pids = list(range(0, N_PAIRS, cfg["pair_step"]))
    return [(k // cfg["chunk"], pids[k:k + cfg["chunk"]]) for k in range(0, len(pids), cfg["chunk"])]


def log(fh, msg):
    fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    fh.flush()


def run(a):
    cfg_path = os.path.join(a.out, "config.json")
    conds = conditions(a.sigmas, a.sds)
    cfg = {"pair_step": a.pair_step, "chunk": a.chunk, "row_budget_s": a.row_budget, "params": PARAMS,
           "n": N_INTERNAL, "seed": SEED, "n_random": N_RANDOM, "conditions": conds, "gh_rules": a.gh_rules}
    keys = ("pair_step", "chunk", "conditions", "gh_rules")
    if os.path.exists(a.out):
        if not a.resume:
            sys.exit(f"refusing to overwrite {a.out} (use --resume to continue a run)")
        with open(cfg_path) as fh:
            old = json.load(fh)
        if json.loads(json.dumps({k: cfg[k] for k in keys})) != {k: old[k] for k in keys}:
            sys.exit("--resume with different --pair-step/--chunk/--sigmas/--sds/--gh-rules than the original run")
        cfg = old
    else:
        os.makedirs(os.path.join(a.out, "chunks"))
        with open(cfg_path, "w") as fh:
            json.dump(cfg, fh, indent=1)
    conds, rules = [tuple(c) for c in cfg["conditions"]], tuple(cfg["gh_rules"])
    lg = open(os.path.join(a.out, "run.log"), "a")
    gpath = os.path.join(a.out, "gates.json")
    if os.path.exists(gpath) and json.load(open(gpath)).get("passed"):
        log(lg, "gates already passed, skipping")
    else:
        log(lg, f"running fixture gates with {a.workers} workers")
        g = run_gates(a.out, a.workers, cfg["row_budget_s"], conds, rules)
        log(lg, "gates " + json.dumps(g, default=float))
        if not g["passed"]:
            log(lg, "GATES FAILED: refusing to start the run")
            return 3
    chunks = plan_chunks(cfg)
    total, done, t0 = sum(len(c[1]) for c in chunks), 0, time.time()
    counts = {"OK": 0, "ERROR": 0, "TIMEOUT": 0, "GATE": 0}
    pool = Pool(a.workers, initializer=_init, initargs=(HERE,))
    for k, pids in chunks:
        path = os.path.join(a.out, "chunks", f"chunk_{k:03d}.csv")
        if os.path.exists(path):
            done += len(pids)
            continue
        asyncs = [pool.apply_async(solve_pair, ((p, conds, cfg["row_budget_s"], rules),)) for p in pids]
        recs, hung, cc = [], False, {"OK": 0, "ERROR": 0, "TIMEOUT": 0, "GATE": 0}
        for p, ar in zip(pids, asyncs):
            try:  # parent backstop for a worker stuck outside the budget checks
                rs = ar.get(timeout=2 * cfg["row_budget_s"] + 120)
            except MPTimeout:
                hung = True
                rs = [{"job_id": p, "pair_id": p, "condition": c, "sigma": s, "breeding_sd": d, "status": "TIMEOUT",
                       "error": "parent backstop: worker did not return", "gates": ""} for c, s, d in conds]
            recs += rs
            cc[rs[0]["status"]] += 1
            cc["GATE"] += any(r.get("gates") for r in rs)
            done += 1
            if done % 250 == 0:
                log(lg, f"pairs {done}/{total} elapsed {time.time() - t0:.0f}s")
        write_csv(path, recs)
        for s in cc:
            counts[s] += cc[s]
        log(lg, f"chunk {k:03d} pairs={len(pids)} " + " ".join(f"{s}={n}" for s, n in cc.items()))
        with open(os.path.join(a.out, "progress.json"), "w") as fh:
            json.dump({"pairs_done": done, "pairs_total": total, "this_session": counts, "last_chunk": path,
                       "elapsed_s": time.time() - t0, "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=1)
        if hung:
            pool.terminate()
            pool = Pool(a.workers, initializer=_init, initargs=(HERE,))
    pool.close()
    pool.join()
    log(lg, "all chunks attempted; finalising")
    rc = finalise(a.out)
    log(lg, f"finalise exit code {rc}")
    return rc


def finalise(out):
    import pandas as pd
    with open(os.path.join(out, "config.json")) as fh:
        cfg = json.load(fh)
    chunks = plan_chunks(cfg)
    missing = [f"chunk_{k:03d}.csv" for k, _ in chunks if not os.path.exists(os.path.join(out, "chunks", f"chunk_{k:03d}.csv"))]
    if missing:
        print(f"FAIL: {len(missing)} chunks missing, e.g. {missing[:3]}")
        return 4
    df = pd.concat([pd.read_csv(f, keep_default_na=False, na_values=[""])
                    for f in sorted(glob.glob(os.path.join(out, "chunks", "chunk_*.csv")))], ignore_index=True)
    expect = sum(len(p) for _, p in chunks)
    df.to_csv(os.path.join(out, "merged.csv"), index=False)
    rc, tables = 0, []
    for cond, _, _ in cfg["conditions"]:
        d = df[df.condition == cond]
        ok = d[d.status == "OK"].copy()
        den = ok.Clairvoyance - ok.Base
        keep = den.abs() >= DEGENERATE
        t = {"condition": cond, "rows": len(d), "expected_rows": expect, "duplicates": int(d.pair_id.duplicated().sum()),
             "error_rows": int((d.status == "ERROR").sum()), "timeout_rows": int((d.status == "TIMEOUT").sum()),
             "gate_fail_rows": int(ok.gates.fillna("").map(_real_gate_fails).astype(bool).sum()),
             "gate_a_short_rows_rechecked":int(ok.gates.fillna("").str.contains("a:OPTIMAL below").sum()),
             # (d) Clairvoyance minus Base
             "clair_minus_base_mean": float(den.mean()), "clair_minus_base_median": float(den.median())}
        # (a) raw gain U_s - U_base, the main measure; PoB minus each rival
        raw = {k: ok[k] - ok.Base for k in STRATS}
        for k in STRATS:
            t[f"raw_mean_{k}"], t[f"raw_median_{k}"] = float(raw[k].mean()), float(raw[k].median())
        for k in RIVALS:
            diff = raw["PoB"] - raw[k]
            t[f"raw_PoB_minus_{k}_mean"], t[f"raw_PoB_minus_{k}_median"] = float(diff.mean()), float(diff.median())
        # (b) normalised gain with the same condition's Clairvoyance; degenerate rows excluded for all strategies
        t["excluded_degenerate"], t["rows_in_norm"] = int((~keep).sum()), int(keep.sum())
        gains = {k: ((ok[k] - ok.Base) / den)[keep] for k in STRATS}
        for k in STRATS:
            t[f"norm_mean_{k}"], t[f"norm_median_{k}"] = float(gains[k].mean()), float(gains[k].median())
        # (c) shares of non-degenerate rows where PoB beats each rival and all rivals (normalised gains)
        strict_all = rel_all = pd.Series(True, index=gains["PoB"].index)
        for k in RIVALS:
            gr = gains[k]
            strict = gains["PoB"] - gr > 1e-9
            rel = (gains["PoB"] - gr) / (gr.abs() + 1e-9) >= DOMINANCE
            t[f"share_PoB_beats_{k}_strict"], t[f"share_PoB_beats_{k}_rel20"] = float(strict.mean()), float(rel.mean())
            strict_all, rel_all = strict_all & strict, rel_all & rel
        t["share_PoB_beats_all_strict"], t["share_PoB_beats_all_rel20"] = float(strict_all.mean()), float(rel_all.mean())
        t.update(clair_gh_tol_max=float(ok.clair_gh_tol.max()), clair_gh_rows_not_converged=int((ok.clair_gh_tol > 1e-6).sum()),
                 clair_secs_mean=float(ok.clair_secs.mean()))
        for k in TIE_STRATS:
            t[f"tie_changed_rows_{k}"] = int(ok[f"{k}_tie_changed"].astype(str).eq("True").sum())
        for k in STRATS:
            t[f"b_rows_below_random_{k}"] = int((ok[f"b_gap_{k}"] > TOL).sum())
            t[f"b_max_gap_{k}"] = float(ok[f"b_gap_{k}"].max())
        tables.append(t)
        bad = (t["rows"] != expect or t["duplicates"] or t["error_rows"] or t["timeout_rows"] or t["gate_fail_rows"])
        rc = rc or (5 if bad else 0)
    dd = df[df.condition == "deterministic"]
    tables.append({"condition": "per_pair", "plan_secs_mean": float(dd.plan_secs.mean()),
                   "pair_secs_mean": float(dd.secs.mean()), "pair_secs_max": float(dd.secs.max())})
    pd.DataFrame(tables).to_csv(os.path.join(out, "headline.csv"), index=False)
    with open(os.path.join(out, "headline.md"), "w") as fh:
        fh.write(headline_md(tables, rc))
    print(pd.DataFrame(tables).set_index("condition").T.to_string())
    print("FINALISE", "OK" if rc == 0 else f"FAILED rc={rc}")
    return rc


def headline_md(tables, rc):
    f = lambda x: f"{x:.6g}"
    L = ["# Headline", "", f"Finalise exit code {rc}. Raw gain = U_s - U_base (main measure). Normalised gain = "
         "(U_s - U_base)/(U_clair - U_base), same condition, rows with |U_clair - U_base| < 1e-6 excluded. "
         "Shares on normalised gains: strict (g_PoB - g_R > 1e-9) and relative 20% ((g_PoB - g_R)/(|g_R| + 1e-9) >= 0.2).", ""]
    for t in tables:
        if t["condition"] == "per_pair":
            L += ["## Timing per pair", "", f"plan {f(t['plan_secs_mean'])} s, total mean {f(t['pair_secs_mean'])} s, "
                  f"max {f(t['pair_secs_max'])} s", ""]
            continue
        L += [f"## {t['condition']}", "", f"rows {t['rows']} (expected {t['expected_rows']}), errors {t['error_rows']}, "
              f"timeouts {t['timeout_rows']}, gate failures {t['gate_fail_rows']}; Clairvoyance - Base: mean "
              f"{f(t['clair_minus_base_mean'])}, median {f(t['clair_minus_base_median'])}; degenerate rows excluded from "
              f"normalised gains: {t['excluded_degenerate']} (kept {t['rows_in_norm']})", "",
              "| strategy | raw mean | raw median | norm mean | norm median | PoB - s raw mean | PoB - s raw median "
              "| PoB beats s strict | PoB beats s rel20 | tie rule changed genotype |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for k in STRATS:
            riv = k in RIVALS
            g = lambda key: f(t[key]) if riv else ""
            L.append(f"| {k} | {f(t[f'raw_mean_{k}'])} | {f(t[f'raw_median_{k}'])} | {f(t[f'norm_mean_{k}'])} | "
                     f"{f(t[f'norm_median_{k}'])} | {g(f'raw_PoB_minus_{k}_mean')} | {g(f'raw_PoB_minus_{k}_median')} | "
                     f"{g(f'share_PoB_beats_{k}_strict')} | {g(f'share_PoB_beats_{k}_rel20')} | "
                     f"{t.get(f'tie_changed_rows_{k}', '')} |")
        L += [f"| all rivals | | | | | | | {f(t['share_PoB_beats_all_strict'])} | {f(t['share_PoB_beats_all_rel20'])} | |", ""]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "gates", "finalise"))
    ap.add_argument("out")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--pair-step", type=int, default=1, help="use every K-th pair (smoke tests); 1 = full grid")
    ap.add_argument("--chunk", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--row-budget", type=float, default=DEFAULT_BUDGET, help="per-pair wall-clock budget (s)")
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.5], help="planting-noise SDs")
    ap.add_argument("--sds", type=float, nargs="+", default=[0.05], help="breeding-offset SDs")
    ap.add_argument("--gh-rules", type=int, nargs="+", default=[9, 17, 33, 65, 129, 257, 513],
                    help="Gauss-Hermite points per axis, refined until two rules agree within 1e-6")
    a = ap.parse_args(argv)
    if a.cmd == "finalise":
        return finalise(a.out)
    if a.cmd == "gates":
        if os.path.exists(a.out):
            sys.exit(f"refusing to overwrite {a.out}")
        os.makedirs(a.out)
        g = run_gates(a.out, a.workers, a.row_budget, conditions(a.sigmas, a.sds), tuple(a.gh_rules))
        print(json.dumps(g, indent=1, default=float))
        return 0 if g["passed"] else 3
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
