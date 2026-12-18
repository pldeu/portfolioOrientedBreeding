"""Exact god-mode (perfect-foresight) Clairvoyance benchmark.

Model (known breeding timing, as in the paper grid):
  * Environment e in {0, 1} has probability p_e.
  * Fixed variety return   F = yf[e] + eps_f
  * Mutable variety return M = ym[e] + eps_m          (absent if replace=True)
  * Candidate return       C(x) = beta_e . x + eps_c, where x = target + eta is the
    realized candidate genotype, beta_0 = (1, c), beta_1 = (c, 1).
  * eps_f, eps_m, eps_c are independent N(0, sigma^2); sigma = 0 gives finite states.
  * The target lies in the breeding ellipse centred at g_mut with radius R (metric
    Ginv) and in the genotype box [0, 1]^2, the same set used by the ordinary
    strategies; the realized candidate is target + eta (not truncated).

Clairvoyance observes (env, eps, eta) and chooses weights and the candidate in each
state to maximise E[R] - (gamma/2) Var[R] over the whole state distribution.

Solution:
  Var[R] = min_a E[(R - a)^2], so the optimum uses R = clip(c, L, U) with
  c = a + 1/gamma, where [L, U] is the interval of attainable returns in a state:
    L = min(F, M, Cmin),  U = max(F, M, Cmax),
  and Cmin, Cmax are the min and max of beta_e . x over the candidate set.
  The constant c solves  E[(c - U)^+] - E[(L - c)^+] = 1/gamma.
  Because clip(c, L, U) = c + (L - c)^+ - (c - U)^+ and the two positive parts
  cannot both be nonzero, only the marginal laws of L and U are needed. With Gaussian
  shocks these are one-dimensional integrals of products of normal functions.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import integrate, optimize
from scipy.stats import norm


class CandidateSet:
    """K = {x : (x - cm)^T Q (x - cm) <= R^2} intersected with [lo, 1]^2 (lo = 0: genotype box)."""

    def __init__(self, Q, R, cm, lo=0.0):
        self.lo = float(lo)
        self.Q = np.asarray(Q, dtype=float)
        self.G = np.linalg.inv(self.Q)
        self.R = float(R)
        self.cm = np.asarray(cm, dtype=float)

    def support(self, a):
        """Return (max over K of a.x, argmax x)."""
        a = np.asarray(a, dtype=float)
        s = math.sqrt(max(float(a @ self.G @ a), 0.0))
        if s > 0:
            x_e = self.cm + self.R * (self.G @ a) / s
            if np.all((x_e >= self.lo - 1e-12) & (x_e <= 1.0 + 1e-12)):
                return float(a @ x_e), x_e
        # The ellipse maximiser is outside the box, so the maximiser over K lies on
        # one of the four box edges, inside the ellipse.
        best_val, best_x = -math.inf, None
        for i in (0, 1):
            j = 1 - i
            for side in (self.lo, 1.0):
                d_i = side - self.cm[i]
                A = self.Q[j, j]
                B = 2.0 * self.Q[i, j] * d_i
                C = self.Q[i, i] * d_i * d_i - self.R ** 2
                disc = B * B - 4.0 * A * C
                if disc < 0:
                    continue
                root = math.sqrt(disc)
                lo = max(self.cm[j] + (-B - root) / (2.0 * A), self.lo)
                hi = min(self.cm[j] + (-B + root) / (2.0 * A), 1.0)
                if lo > hi:
                    continue
                t = hi if a[j] >= 0 else lo
                x = np.empty(2)
                x[i] = side
                x[j] = t
                val = float(a @ x)
                if val > best_val:
                    best_val, best_x = val, x
        if best_x is None:
            raise ValueError(f"Candidate set is empty: the breeding ellipse misses [{self.lo}, 1]^2.")
        return best_val, best_x

    def minimum(self, a):
        """Return (min over K of a.x, argmin x)."""
        val, x = self.support(-np.asarray(a, dtype=float))
        return -val, x


def solve_finite(L, U, probs, gamma):
    """Root c of E[(c-U)^+] - E[(L-c)^+] = 1/gamma for finitely many states."""
    L = np.asarray(L, dtype=float)
    U = np.asarray(U, dtype=float)
    p = np.asarray(probs, dtype=float)
    target = 1.0 / gamma

    def g(c):
        return float(np.sum(p * np.maximum(c - U, 0.0))
                     - np.sum(p * np.maximum(L - c, 0.0)) - target)

    pts = np.unique(np.concatenate([L, U]))
    if g(pts[0]) >= 0:
        return float(np.dot(p, L) + target)
    if g(pts[-1]) < 0:
        return float(np.dot(p, U) + target)
    vals = [g(x) for x in pts]
    for k in range(len(pts) - 1):
        if vals[k] < 0 <= vals[k + 1]:
            return float(pts[k] + (0.0 - vals[k]) * (pts[k + 1] - pts[k])
                         / (vals[k + 1] - vals[k]))
    raise RuntimeError("No root found for the finite Clairvoyance equation.")


GL_NODES, GL_WEIGHTS = np.polynomial.legendre.leggauss(800)


def _gl_integrate(f, a, b):
    """Gauss-Legendre quadrature of f over [a, b] (fixed 800-node rule)."""
    if b <= a:
        return 0.0
    x = 0.5 * (b - a) * GL_NODES + 0.5 * (b + a)
    return 0.5 * (b - a) * float(np.dot(GL_WEIGHTS, f(x)))


def solve_gaussian(mu_low, mu_high, sigma, probs, gamma, use_quad=False):
    """Root c and the needed moments for Gaussian shocks.

    mu_low[e]  : means of the variables whose minimum is L in environment e.
    mu_high[e] : means of the variables whose maximum is U in environment e.
    Returns (c, E[A], E[B], E[A^2], E[B^2]) with A = (L - c)^+ and B = (c - U)^+.
    The integrands are products of Gaussian tail/CDF functions; outside
    [min mean - 12 sigma, max mean + 12 sigma] they are 1 or 0 to machine precision,
    so the integrals are taken over that finite window.
    """
    probs = np.asarray(probs, dtype=float)
    all_means = np.concatenate([np.asarray(m, dtype=float)
                                for m in list(mu_low.values()) + list(mu_high.values())])
    lo_win = float(all_means.min()) - 12.0 * sigma
    hi_win = float(all_means.max()) + 12.0 * sigma

    def surv_low(x, e):
        out = np.ones_like(x)
        for mu in mu_low[e]:
            out = out * norm.sf((x - mu) / sigma)
        return out

    def cdf_high(x, e):
        out = np.ones_like(x)
        for mu in mu_high[e]:
            out = out * norm.cdf((x - mu) / sigma)
        return out

    def moments(c):
        EA = EA2 = EB = EB2 = 0.0
        for e, pe in enumerate(probs):
            if pe == 0.0:
                continue
            if use_quad:
                a1, _ = integrate.quad(lambda x: surv_low(np.array([x]), e)[0], c, hi_win,
                                       epsabs=1e-13, epsrel=1e-12, limit=400)
                a2, _ = integrate.quad(lambda x: 2.0 * (x - c) * surv_low(np.array([x]), e)[0],
                                       c, hi_win, epsabs=1e-13, epsrel=1e-12, limit=400)
                b1, _ = integrate.quad(lambda x: cdf_high(np.array([x]), e)[0],
                                       lo_win, c, epsabs=1e-13, epsrel=1e-12, limit=400)
                b2, _ = integrate.quad(lambda x: 2.0 * (c - x) * cdf_high(np.array([x]), e)[0],
                                       lo_win, c, epsabs=1e-13, epsrel=1e-12, limit=400)
            else:
                a1 = _gl_integrate(lambda x: surv_low(x, e), c, hi_win)
                a2 = _gl_integrate(lambda x: 2.0 * (x - c) * surv_low(x, e), c, hi_win)
                b1 = _gl_integrate(lambda x: cdf_high(x, e), lo_win, c)
                b2 = _gl_integrate(lambda x: 2.0 * (c - x) * cdf_high(x, e), lo_win, c)
            EA += pe * a1
            EA2 += pe * a2
            EB += pe * b1
            EB2 += pe * b2
        return EA, EA2, EB, EB2

    target = 1.0 / gamma

    def h(c):
        EA, _, EB, _ = moments(c)
        return EB - EA - target

    lo = lo_win - 1.0
    hi = hi_win + 1.0
    while h(lo) >= 0:
        lo -= 10.0 * sigma + 1.0
    while h(hi) <= 0:
        hi += 10.0 * sigma + 1.0
    c = optimize.brentq(h, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=500)
    EA, EA2, EB, EB2 = moments(c)
    return float(c), EA, EB, EA2, EB2


def _decompose(r, vertices):
    """Write return r as a convex combination of the vertices.

    vertices: list of (value, (wf, wm, wc), x) where x is the realized candidate
    point of a candidate vertex (None otherwise).
    Returns (weights (wf, wm, wc), x of the candidate or None).
    """
    vs = sorted(vertices, key=lambda v: v[0])
    for k in range(len(vs) - 1):
        lo, hi = vs[k], vs[k + 1]
        if lo[0] <= r <= hi[0]:
            lam = 0.0 if hi[0] == lo[0] else (r - lo[0]) / (hi[0] - lo[0])
            w = (1.0 - lam) * np.asarray(lo[1], dtype=float) + lam * np.asarray(hi[1], dtype=float)
            if w[2] > 1e-14:
                parts = []
                if lo[2] is not None and lo[1][2] > 0:
                    parts.append((1.0 - lam) * lo[1][2] * np.asarray(lo[2], dtype=float))
                if hi[2] is not None and hi[1][2] > 0:
                    parts.append(lam * hi[1][2] * np.asarray(hi[2], dtype=float))
                x = np.sum(parts, axis=0) / w[2]
            else:
                x = None
            return w, x
    raise RuntimeError("Return lies outside the attainable interval.")


def solve(*, yf, ym, beta_by_env, probs, cm, Q, R, gamma, sigma, replace, shift=(0.0, 0.0), lo=0.0):
    """Exact god-mode solution.

    yf, ym      : length-2 arrays of fixed and mutable yields by environment.
    beta_by_env : dict env -> length-2 beta vector for the candidate yield.
    probs       : length-2 environment probabilities.
    cm          : centre of the target ellipse, g_mut.
    shift       : known breeding offset eta; realized candidate = target + eta.
    lo          : lower edge of the target box (0; -1 reproduces the old [-1, 1]^2 box).
    Q           : inverse covariance matrix (Ginv).
    sigma       : yield-shock standard deviation (0 gives the finite two-state model).
    Returns a dict with mean, variance, mean_variance, c and, for the finite model,
    the per-environment policy (weights, candidate, return).
    """
    cm = np.asarray(cm, dtype=float)
    shift = np.asarray(shift, dtype=float)
    cset = CandidateSet(Q, R, cm, lo)
    cmin, xmin, cmax, xmax = {}, {}, {}, {}
    for e in (0, 1):
        beta = np.asarray(beta_by_env[e], dtype=float)
        cmin[e], xmin[e] = cset.minimum(beta)
        cmax[e], xmax[e] = cset.support(beta)
        cmin[e] += float(beta @ shift)  # realized = target + eta
        cmax[e] += float(beta @ shift)
    targets = [xmin[0], xmax[0], xmin[1], xmax[1]]  # extreme targets used (before eta)

    probs = np.asarray(probs, dtype=float)
    if sigma == 0.0:
        L = np.zeros(2)
        U = np.zeros(2)
        for e in (0, 1):
            lows = [yf[e], cmin[e]] if replace else [yf[e], ym[e], cmin[e]]
            highs = [yf[e], cmax[e]] if replace else [yf[e], ym[e], cmax[e]]
            L[e] = min(lows)
            U[e] = max(highs)
        c = solve_finite(L, U, probs, gamma)
        R_e = np.clip(c, L, U)
        mean = float(np.dot(probs, R_e))
        var = float(np.dot(probs, (R_e - mean) ** 2))
        policy = []
        for e in (0, 1):
            vertices = [(yf[e], (1.0, 0.0, 0.0), None),
                        (cmin[e], (0.0, 0.0, 1.0), xmin[e]),
                        (cmax[e], (0.0, 0.0, 1.0), xmax[e])]
            if not replace:
                vertices.append((ym[e], (0.0, 1.0, 0.0), None))
            w, x = _decompose(float(R_e[e]), vertices)
            if x is None:
                x = cm.copy()
            policy.append({"env": e, "prob": float(probs[e]),
                           "weights": [float(v) for v in w],
                           "candidate": [float(v) for v in x + shift],
                           "return": float(R_e[e])})
        return {"mean": mean, "variance": var, "mean_variance": mean - 0.5 * gamma * var,
                "c": c, "policy": policy, "continuous": False, "targets": targets}

    mu_low = {}
    mu_high = {}
    for e in (0, 1):
        mu_low[e] = [yf[e], cmin[e]] if replace else [yf[e], ym[e], cmin[e]]
        mu_high[e] = [yf[e], cmax[e]] if replace else [yf[e], ym[e], cmax[e]]
    c, EA, EB, EA2, EB2 = solve_gaussian(mu_low, mu_high, sigma, probs, gamma)
    mean = c + EA - EB
    second = c * c + 2.0 * c * (EA - EB) + EA2 + EB2
    var = second - mean * mean
    return {"mean": float(mean), "variance": float(var),
            "mean_variance": float(mean - 0.5 * gamma * var),
            "c": c, "policy": None, "continuous": True, "targets": targets}


# ---------------------------------------------------------------- many eta nodes at once (v4)
from scipy.special import ndtr, roots_hermite  # noqa: E402


def _batch_gaussian_utility(mu_low, mu_high, sigma, probs, gamma, check=None, gl_n=800):
    """Vectorised solve_gaussian over N nodes: mu_low, mu_high have shape (N, 2 envs, k).
    Root c per node by safeguarded Newton (h is increasing, h' = sum_e p_e [P(U<c) + P(L>c)]),
    same 800-node Gauss-Legendre moments and +-12 sigma window as the scalar code."""
    probs = np.asarray(probs, float)
    allm = np.concatenate([mu_low.reshape(len(mu_low), -1), mu_high.reshape(len(mu_high), -1)], axis=1)
    lo_win = allm.min(1) - 12.0 * sigma
    hi_win = allm.max(1) + 12.0 * sigma
    t, wt = (GL_NODES, GL_WEIGHTS) if gl_n == 800 else np.polynomial.legendre.leggauss(gl_n)
    t, wt = t[None, :], wt[None, :]

    def surv(x, e):  # P(L_e > x) = prod sf
        return np.prod(ndtr((mu_low[:, e, :, None] - x[:, None, :]) / sigma), axis=1)

    def cdfh(x, e):  # P(U_e < x) = prod cdf
        return np.prod(ndtr((x[:, None, :] - mu_high[:, e, :, None]) / sigma), axis=1)

    def moments(c):
        EA = EA2 = EB = EB2 = 0.0
        wa = np.maximum(hi_win - c, 0.0)[:, None]
        wb = np.maximum(c - lo_win, 0.0)[:, None]
        xa = c[:, None] + 0.5 * wa * (t + 1.0)
        xb = lo_win[:, None] + 0.5 * wb * (t + 1.0)
        for e, pe in enumerate(probs):
            if pe == 0.0:
                continue
            sa, sb = surv(xa, e), cdfh(xb, e)
            EA = EA + pe * 0.5 * wa[:, 0] * (wt * sa).sum(1)
            EA2 = EA2 + pe * 0.5 * wa[:, 0] * (wt * 2.0 * (xa - c[:, None]) * sa).sum(1)
            EB = EB + pe * 0.5 * wb[:, 0] * (wt * sb).sum(1)
            EB2 = EB2 + pe * 0.5 * wb[:, 0] * (wt * 2.0 * (c[:, None] - xb) * sb).sum(1)
        return EA, EA2, EB, EB2

    def deriv(c):
        return sum(pe * (cdfh(c[:, None], e)[:, 0] + surv(c[:, None], e)[:, 0]) for e, pe in enumerate(probs))

    a, b = lo_win - 1.0, hi_win + 1.0  # h(a) < 0 < h(b), as in the scalar code
    c = 0.5 * (a + b)
    for _ in range(200):
        if check:
            check()
        EA, _, EB, _ = moments(c)
        h = EB - EA - 1.0 / gamma
        a, b = np.where(h < 0, c, a), np.where(h >= 0, c, b)
        d = deriv(c)
        cn = c - h / np.where(d > 0, d, np.inf)
        if np.all((np.abs(h) < 1e-15) | (b - a < 1e-14) | (np.abs(cn - c) < 1e-14)):
            break
        bad = ~((cn > a) & (cn < b)) | (d <= 1e-12)
        c = np.where(bad, 0.5 * (a + b), cn)
    else:
        raise RuntimeError("batch Clairvoyance root did not converge")
    EA, EA2, EB, EB2 = moments(c)
    mean = c + EA - EB
    var = c * c + 2.0 * c * (EA - EB) + EA2 + EB2 - mean * mean
    return mean - 0.5 * gamma * var


def node_utilities(*, yf, ym, beta_by_env, probs, cm, Q, R, gamma, sigma, shifts, check=None, gl_n=100):
    # gl_n = 100 Gauss-Legendre nodes: max |diff| vs 3200 nodes 1.1e-13 at sigma 0.1 and 0.5 (300 nodes tested).
    """U_clair(eta) for each row of shifts (N, 2): target set (ellipse at cm) cap [0, 1]^2,
    realized = target + eta, replace=False. Extreme targets do not depend on eta."""
    cset = CandidateSet(Q, R, cm)
    betas = np.array([beta_by_env[0], beta_by_env[1]], float)
    cmin = np.array([cset.minimum(betas[e])[0] for e in (0, 1)])
    cmax = np.array([cset.support(betas[e])[0] for e in (0, 1)])
    sh = np.asarray(shifts, float) @ betas.T  # (N, env)
    n = len(sh)
    yfm = np.array([[yf[e], ym[e]] for e in (0, 1)])  # (env, 2)
    mu_low = np.concatenate([np.broadcast_to(yfm, (n, 2, 2)), (cmin + sh)[:, :, None]], axis=2)
    mu_high = np.concatenate([np.broadcast_to(yfm, (n, 2, 2)), (cmax + sh)[:, :, None]], axis=2)
    if sigma > 0:
        return _batch_gaussian_utility(mu_low, mu_high, float(sigma), probs, gamma, check, gl_n)
    # sigma = 0: vectorised solve_finite. g(c) is piecewise linear and increasing with
    # breakpoints at the L_e, U_e, so the root is exact by interpolation between breakpoints.
    p, tgt = np.asarray(probs, float), 1.0 / gamma
    L, U = mu_low.min(2), mu_high.max(2)  # (N, env)
    pts = np.sort(np.concatenate([L, U], 1), 1)  # (N, 4)
    g = ((p * np.maximum(pts[:, :, None] - U[:, None, :], 0)).sum(2)
         - (p * np.maximum(L[:, None, :] - pts[:, :, None], 0)).sum(2) - tgt)
    k = np.clip((g < 0).sum(1) - 1, 0, pts.shape[1] - 2)  # last breakpoint with g < 0
    r = np.arange(n)
    x0, x1, g0, g1 = pts[r, k], pts[r, k + 1], g[r, k], g[r, k + 1]
    c = np.where(g1 > g0, x0 - g0 * (x1 - x0) / np.where(g1 > g0, g1 - g0, 1.0), x0)
    c = np.where(g[:, 0] >= 0, L @ p + tgt, np.where(g[:, -1] < 0, U @ p + tgt, c))
    Re = np.clip(c[:, None], L, U)
    m = Re @ p
    return m - 0.5 * gamma * (((Re - m[:, None]) ** 2) @ p)


def eta_expectation(*, S, rules=(9, 17, 33, 65, 129, 257, 513), tol=1e-6, check=None, **kw):
    """E_eta[U_clair(eta)], eta ~ N(0, S), by product Gauss-Hermite rules refined until two
    successive rules agree within tol. Returns (value, achieved |diff|, n per axis, total node evals).
    S = 0: single node eta = 0, tolerance 0."""
    S = np.asarray(S, float)
    if not np.any(S):
        return float(node_utilities(shifts=np.zeros((1, 2)), check=check, **kw)[0]), 0.0, 1, 1
    L = np.linalg.cholesky(S)
    prev, evals, diff = None, 0, np.inf
    for n in rules:
        z, w = roots_hermite(n)  # numpy hermgauss returns NaN weights at n = 513
        Z = np.array([(a, b) for a in z for b in z]) * np.sqrt(2.0)
        W = np.array([a * b for a in w for b in w]) / np.pi
        val = float(W @ node_utilities(shifts=Z @ L.T, check=check, **kw))
        if not np.isfinite(val):
            raise FloatingPointError(f"non-finite Gauss-Hermite value at n = {n}")
        evals += n * n
        if prev is not None:
            diff = abs(val - prev)
            if diff <= tol:
                break
        prev = val
    return val, diff, n, evals
