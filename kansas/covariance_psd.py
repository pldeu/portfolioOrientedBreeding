"""Compare the Kansas notebook's eigenvalue clipping with Higham nearest-correlation.

Reads the hard-coded Barkley Table A1 covariance matrix from cell 1 of the
adjacent ``kansas_analysis.ipynb``. Writes a summary CSV and a JSON audit record.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd


def matrix_from_notebook(path: Path) -> np.ndarray:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    source = "".join(notebook["cells"][1]["source"])
    module = ast.parse(source)
    for node in module.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(isinstance(target, ast.Name) and target.id == "cov_A1"
               for target in node.targets):
            matrix = np.asarray(ast.literal_eval(node.value.args[0]), dtype=float)
            if matrix.shape != (12, 12):
                raise ValueError(f"expected a 12x12 cov_A1 matrix, got {matrix.shape}")
            return matrix
    raise ValueError(f"cov_A1 assignment not found in cell 1 of {path}")


def eigenvalue_clip(cov: np.ndarray) -> np.ndarray:
    """Mirror ``nearest_psd`` in Kansas notebook cells 57/58/60/62."""
    eigvals, eigvecs = np.linalg.eigh(cov)
    return (eigvecs * np.maximum(eigvals, 1e-8)) @ eigvecs.T


def nearest_correlation_higham(
    corr: np.ndarray, tolerance: float = 1e-12, max_iterations: int = 10_000
) -> tuple[np.ndarray, int]:
    """Higham alternating projections with Dykstra correction and unit diagonal."""
    y = (corr + corr.T) / 2
    delta_s = np.zeros_like(y)
    for iteration in range(1, max_iterations + 1):
        residual = y - delta_s
        eigvals, eigvecs = np.linalg.eigh((residual + residual.T) / 2)
        x = (eigvecs * np.maximum(eigvals, 0.0)) @ eigvecs.T
        delta_s = x - residual
        previous = y
        y = (x + x.T) / 2
        np.fill_diagonal(y, 1.0)
        if np.linalg.norm(y - previous, ord="fro") <= tolerance:
            return y, iteration
    raise RuntimeError(f"Higham projection did not converge in {max_iterations} iterations")


def summarize(name: str, raw_corr: np.ndarray, corrected_corr: np.ndarray,
              source_method: str, iterations: int | None = None) -> dict:
    upper = np.triu_indices_from(raw_corr, k=1)
    changes = np.abs(corrected_corr[upper] - raw_corr[upper])
    return {
        "method": name,
        "source_method": source_method,
        "iterations": iterations,
        "max_abs_correlation_change": float(changes.max()),
        "max_change_2dp": f"{changes.max():.2f}",
        "pairs_changed_gt_0_10": int(np.count_nonzero(changes > 0.10)),
        "pairs_changed_ge_0_10": int(np.count_nonzero(changes >= 0.10)),
        "corrected_corr_min": float(corrected_corr[upper].min()),
        "corrected_corr_max": float(corrected_corr[upper].max()),
        "corrected_corr_mean": float(corrected_corr[upper].mean()),
    }


def run(notebook_path: Path, output_dir: Path) -> tuple[Path, Path]:
    cov = matrix_from_notebook(notebook_path)
    raw_eigenvalues = np.linalg.eigvalsh(cov)
    raw_std = np.sqrt(np.diag(cov))
    raw_corr = cov / np.outer(raw_std, raw_std)
    np.fill_diagonal(raw_corr, 1.0)

    clipped_cov = eigenvalue_clip(cov)
    clipped_std = np.sqrt(np.diag(clipped_cov))
    clipped_corr = clipped_cov / np.outer(clipped_std, clipped_std)
    np.fill_diagonal(clipped_corr, 1.0)

    higham_corr, higham_iterations = nearest_correlation_higham(raw_corr)
    rows = [
        summarize(
            "notebook_eigenvalue_clipping",
            raw_corr,
            clipped_corr,
            "clip covariance eigenvalues to 1e-8; reconstruct; renormalize to correlation",
        ),
        summarize(
            "higham_nearest_correlation",
            raw_corr,
            higham_corr,
            "Higham alternating projections with Dykstra correction; preserve correlation diagonal",
            higham_iterations,
        ),
    ]
    frame = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "kansas_psd_comparison.csv"
    json_path = output_dir / "kansas_psd_comparison.json"
    frame.to_csv(csv_path, index=False)
    record = {
        "input_notebook": str(notebook_path),
        "input_cell": 1,
        "input_matrix": "cov_A1 (Barkley Table A1)",
        "notebook_diagnostic_cell": 62,
        "raw_covariance_eigenvalues": raw_eigenvalues.tolist(),
        "raw_negative_eigenvalue_count": int(np.count_nonzero(raw_eigenvalues < 0)),
        "raw_off_diagonal_abs_correlation_gt_1_count": int(
            np.count_nonzero(np.abs(raw_corr[np.triu_indices(12, 1)]) > 1.0)
        ),
        "higham_iterations": higham_iterations,
        "results": rows,
    }
    json_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return csv_path, json_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    here = Path(__file__).resolve().parent
    parser.add_argument("--notebook", type=Path, default=here / "kansas_analysis.ipynb")
    parser.add_argument("--out-dir", type=Path, default=here.parent / "outputs" / "kansas_covariance")
    args = parser.parse_args()
    csv_path, json_path = run(args.notebook, args.out_dir)
    print(pd.read_csv(csv_path).to_string(index=False))
    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
