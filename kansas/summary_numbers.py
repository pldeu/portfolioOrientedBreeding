"""Recompute Kansas descriptive claims from the summary data embedded in kansas_analysis.ipynb.

This reads only the notebook's named data assignments in cells 1 and 6; it does
not execute analysis cells or depend on the notebook's saved outputs. Results
are written under outputs/kansas_summary/.
"""
from __future__ import annotations

import ast
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import linregress, pearsonr

from covariance_psd import eigenvalue_clip, nearest_correlation_higham

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "kansas_analysis.ipynb"
OUT = HERE.parent / "outputs" / "kansas_summary"


def extract_assignments(cell_index: int, names: set[str]) -> dict:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][cell_index]["source"])
    tree = ast.parse(source)
    body = []
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else []
        if any(isinstance(t, ast.Name) and t.id in names for t in targets):
            body.append(node)
    namespace: dict = {"np": np}
    exec(compile(ast.Module(body=body, type_ignores=[]), f"kansas.ipynb cell {cell_index}", "exec"), namespace)
    missing = names - namespace.keys()
    if missing:
        raise KeyError(f"Missing data assignments in notebook cell {cell_index}: {sorted(missing)}")
    return namespace


def main() -> None:
    data = extract_assignments(1, {"varieties_A1", "means_A1", "cov_A1"})
    shares_data = extract_assignments(6, {"planted_pct", "planted_years"})
    varieties = list(data["varieties_A1"])
    means = np.asarray(data["means_A1"], dtype=float)
    cov = np.asarray(data["cov_A1"], dtype=float)
    years = np.asarray(shares_data["planted_years"], dtype=int)
    raw_shares = np.array([shares_data["planted_pct"][v] for v in varieties], dtype=float).T
    coverage = raw_shares.sum(axis=1)
    shares = raw_shares / coverage[:, None]
    effective_n = 1.0 / np.sum(shares**2, axis=1)
    period = (years >= 1999) & (years <= 2006)
    peak_period = (years >= 1998) & (years <= 2006)
    strict_post_peak_period = (years > 1998) & (years <= 2006)

    std = np.sqrt(np.diag(cov))
    cv = std / means
    corr_mean_sd, p_mean_sd = pearsonr(means, std)
    corr_mean_cv, p_mean_cv = pearsonr(means, cv)
    slope = linregress(np.log(means), np.log(std))

    corr = cov / np.outer(std, std)
    np.fill_diagonal(corr, 1.0)
    higham, higham_iterations = nearest_correlation_higham(corr)
    clipped_cov = eigenvalue_clip(cov)
    clipped_std = np.sqrt(np.diag(clipped_cov))
    clipped = clipped_cov / np.outer(clipped_std, clipped_std)
    np.fill_diagonal(clipped, 1.0)
    trio = ("2137", "Karl92", "Jagger")
    trio_idx = [varieties.index(v) for v in trio]
    OUT.mkdir(parents=True, exist_ok=True)

    def trio_average(matrix: np.ndarray, idx: tuple[int, ...]) -> float:
        pairs = list(itertools.combinations(idx, 2))
        return float(np.mean([matrix[i, j] for i, j in pairs]))

    all_idx = list(range(len(varieties)))
    trio_key = ";".join(varieties[i] for i in sorted(trio_idx))
    trio_rows = []
    for idx in itertools.combinations(all_idx, 3):
        trio_rows.append({
            "trio": ";".join(varieties[i] for i in idx),
            "raw_mean_r": trio_average(corr, idx),
            "higham_mean_r": trio_average(higham, idx),
            "notebook_eigen_clip_mean_r": trio_average(clipped, idx),
        })
    trio_frame = pd.DataFrame(trio_rows)
    trio_frame["raw_rank"] = trio_frame.raw_mean_r.rank(method="min").astype(int)
    trio_frame["higham_rank"] = trio_frame.higham_mean_r.rank(method="min").astype(int)
    trio_frame["notebook_eigen_clip_rank"] = trio_frame.notebook_eigen_clip_mean_r.rank(method="min").astype(int)
    trio_frame.to_csv(OUT / "all_220_trios.csv", index=False)

    peaks_1998_onward = {}
    peaks_strictly_after_1998 = {}
    for v in trio:
        i = varieties.index(v)
        peak_i = np.flatnonzero(peak_period)[np.argmax(shares[peak_period, i])]
        strict_peak_i = np.flatnonzero(strict_post_peak_period)[np.argmax(shares[strict_post_peak_period, i])]
        peaks_1998_onward[v] = {
            "year": int(years[peak_i]),
            "normalized_share_pct": float(100 * shares[peak_i, i]),
        }
        peaks_strictly_after_1998[v] = {
            "year": int(years[strict_peak_i]),
            "normalized_share_pct": float(100 * shares[strict_peak_i, i]),
        }
    top_yield_idx = np.argsort(-means)[:3]
    top_yield_peaks = {}
    for i in top_yield_idx:
        peak_i = np.flatnonzero(peak_period)[np.argmax(shares[peak_period, i])]
        top_yield_peaks[varieties[i]] = {
            "mean_yield": float(means[i]),
            "normalized_peak_share_pct_1998_onward": float(100 * shares[peak_i, i]),
            "peak_year": int(years[peak_i]),
            "below_5_percent": bool(100 * shares[peak_i, i] < 5.0),
        }

    annual = pd.DataFrame({
        "year": years,
        "covered_area_pct": coverage,
        "effective_varieties": effective_n,
        **{v: 100 * shares[:, i] for i, v in enumerate(varieties)},
    })
    annual.to_csv(OUT / "annual_summary.csv", index=False)

    realized_weights = np.zeros((len(varieties), len(varieties)))
    for row in shares:
        realized_weights += np.outer(row, row)
    np.fill_diagonal(realized_weights, 0.0)
    def realized_correlation(matrix: np.ndarray, indices: list[int] | None = None) -> float:
        if indices is None:
            weights = realized_weights.copy()
            block = matrix.copy()
        else:
            weights = realized_weights[np.ix_(indices, indices)]
            block = matrix[np.ix_(indices, indices)]
        return float(np.sum(weights * block) / np.sum(weights))

    realized_trio_raw = realized_correlation(corr, trio_idx)
    realized_trio_higham = realized_correlation(higham, trio_idx)
    result = {
        "source": "kansas/kansas_analysis.ipynb cells 1 (Barkley Table A1) and 6 (planted shares); data assignments extracted and calculations recomputed",
        "period_1999_2006": {
            "coverage_pct_min": float(coverage[period].min()),
            "coverage_pct_max": float(coverage[period].max()),
            "effective_varieties_min": float(effective_n[period].min()),
            "effective_varieties_max": float(effective_n[period].max()),
            "effective_varieties_mean": float(effective_n[period].mean()),
        },
        "mean_yield_associations_n12": {
            "pearson_mean_vs_sd_r": float(corr_mean_sd),
            "pearson_mean_vs_sd_p": float(p_mean_sd),
            "pearson_mean_vs_cv_r": float(corr_mean_cv),
            "pearson_mean_vs_cv_p": float(p_mean_cv),
            "log_sd_on_log_mean_slope": float(slope.slope),
            "log_sd_on_log_mean_r_squared": float(slope.rvalue**2),
        },
        "top_cumulative_adoption_trio": {
            "mean_yield_rank_best_to_worst": {v: int(np.argsort(-means).tolist().index(varieties.index(v)) + 1) for v in trio},
            "normalized_peak_shares_1998_onward": peaks_1998_onward,
            "normalized_peak_shares_strictly_after_1998": peaks_strictly_after_1998,
            "three_highest_mean_yield_variety_peak_shares": top_yield_peaks,
            "raw_matrix_mean_pairwise_r": trio_average(corr, tuple(trio_idx)),
            "higham_mean_pairwise_r": trio_average(higham, tuple(trio_idx)),
            "raw_realized_cooccurrence_weighted_r": realized_trio_raw,
            "higham_realized_cooccurrence_weighted_r": realized_trio_higham,
            "raw_landscape_realized_cooccurrence_weighted_r": realized_correlation(corr),
            "higham_landscape_realized_cooccurrence_weighted_r": realized_correlation(higham),
            "higham_unweighted_landscape_mean_pairwise_r": float(np.mean(higham[np.triu_indices_from(higham, 1)])),
            "higham_iterations": higham_iterations,
        },
        "trio_rank_among_220": {
            "raw_mean_r_rank_1_is_lowest": int(trio_frame.loc[trio_frame.trio == trio_key, "raw_rank"].iloc[0]),
            "higham_mean_r_rank_1_is_lowest": int(trio_frame.loc[trio_frame.trio == trio_key, "higham_rank"].iloc[0]),
            "notebook_eigen_clip_mean_r_rank_1_is_lowest": int(trio_frame.loc[trio_frame.trio == trio_key, "notebook_eigen_clip_rank"].iloc[0]),
        },
    }
    (OUT / "summary_claims.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
