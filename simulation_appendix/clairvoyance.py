"""Clairvoyance for the realistic program: the gain of the best of the program's lines, chosen with the true values.

The counterpart of the paper's clairvoyant upper bound (perfect knowledge, same candidate set as every strategy), so
that gains can be reported as the paper's normalized gain (U_s - U_base) / (U_clair - U_base). It depends only on the
incumbent pair, the candidate set and the budget s_c, not on what the breeder knows, so one run serves all conditions.
Reads the (pair, replicate, candidate set) triples of out_info/reps.csv; writes out_clair/clair.csv.

Usage: python clairvoyance.py [--workers 11]
"""
import argparse
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

import sim_realistic as sr

TPE = ("district", 1950, 2)


def _job(args):
    pid, fix, mut, csets = args
    W, out = sr._W, []
    for r, cset in csets:
        Gt = (W["sets"][cset] - W["ctr"]) @ W["A"].T + mut
        u, _ = sr.farm(np.concatenate([np.broadcast_to([fix, mut], (len(Gt), 2, 2)), Gt[:, None]], 1))
        out.append((pid, r, cset, u.max()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    a = ap.parse_args()
    p = pd.read_csv(sr.HERE / "out_info" / "pairs.csv")
    reps = pd.read_csv(sr.HERE / "out_info" / "reps.csv")
    res = []
    for s_c in sorted(p.s_c.unique()):
        tag = f"sc{s_c:g}_model"
        pp, rr = p[p.condition == tag], reps[reps.condition == tag]
        cs = {k: list(zip(g.rep, g.cand_set)) for k, g in rr.groupby("pair_id")}
        jobs = [(int(x.pair_id), np.array([x.g_fixed_1, x.g_fixed_2]), np.array([x.g_mutable_1, x.g_mutable_2]),
                 cs[x.pair_id]) for x in pp.itertuples()]
        with mp.Pool(a.workers, initializer=sr._init, initargs=(str(sr.HERE / "cand" / "dh_rho0.csv.gz"), 0.0, s_c, TPE)) as pool:
            rows = [row for out in pool.imap_unordered(_job, jobs, chunksize=4) for row in out]
        d = pd.DataFrame(rows, columns=["pair_id", "rep", "cand_set", "U_clair"]).assign(s_c=s_c)
        d = d.merge(pp[["pair_id", "Base"]], on="pair_id")
        d["Clair"] = d.U_clair - d.Base
        # every strategy releases one of the same lines, so none can beat Clairvoyance
        best = rr.merge(d, on=["pair_id", "rep"])[["BeatBest", "BeatBestS", "PoB", "MaxMarket", "Random"]].max(1)
        gap = (rr.merge(d, on=["pair_id", "rep"]).Clair - best).min()
        assert gap > -1e-6, f"a strategy beats Clairvoyance by {-gap}"
        print(f"s_c {s_c:g}: Clairvoyance gain mean {d.Clair.mean():.3f}, min {d.Clair.min():.3f}", flush=True)
        res.append(d)
    out = sr.HERE / "out_clair"
    out.mkdir(exist_ok=True)
    pd.concat(res).to_csv(out / "clair.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
