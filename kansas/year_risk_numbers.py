"""Recompute Kansas PoB-vs-BBS comparisons over source notebook year/a pairs.

Outputs are exploratory/audit-only, never canonical manuscript assets:
`outputs/kansas_year_risk/`.
The computation uses the Kansas notebook's hard-coded Barkley summary inputs,
its Gurobi optimizer, its release-year availability rule, and the exact
strategy-comparison block from notebook cell 17. The notebook defines a win
for its 93% summary as PoB utility minus BBS utility > 0.01 utility units.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "kansas_analysis.ipynb"
OUT = HERE.parent / "outputs" / "kansas_year_risk"
OUT.mkdir(parents=True, exist_ok=True)

src = nbformat.read(SOURCE, as_version=4)
cell17 = "".join(src.cells[17].source)
start = cell17.index("# 3. Strategy comparison: BB vs BBS vs PoB at multiple a values")
end = cell17.index("# 4. Which varieties are in PoB at a=0.5 vs a=0.8 vs a=0.95?")
block = "a_report = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99]\n" + cell17[start:end]
block += r'''
# Save exact per-pair utilities, then summarize multiple definitions of premium.
strat_df.to_csv(OUT_CSV, index=False)
summaries = []
for label, sub in [("all_a_values", strat_df), ("a_le_0p95", strat_df[strat_df.a <= .95])]:
    gap = sub.gain_PoB_bbs
    bbs = sub.u_bbs
    pob = sub.u_PoB
    summaries.append({
        "scope": label, "n_year_a_pairs": len(sub),
        "strict_PoB_win_n": int((gap > 0).sum()),
        "PoB_win_over_0p01_n": int((gap > .01).sum()),
        "strict_PoB_win_pct": 100*(gap > 0).mean(),
        "PoB_win_over_0p01_pct": 100*(gap > .01).mean(),
        "mean_PoB_minus_BBS_utility": gap.mean(),
        "median_PoB_minus_BBS_utility": gap.median(),
        "mean_PoB_utility": pob.mean(), "mean_BBS_utility": bbs.mean(),
        "ratio_of_mean_utilities_pct": (pob.mean()/bbs.mean()-1)*100 if bbs.mean() else float("nan"),
        "mean_pairwise_relative_difference_pct": 100*((pob-bbs)/bbs.abs()).mean(),
        "pooled_gain_share_from_PoB_over_BBS_pct": 100*gap.sum()/(pob.sub(sub.u_bb).sum()) if (pob-sub.u_bb).sum() else float("nan"),
    })
pd.DataFrame(summaries).to_csv(SUMMARY_CSV, index=False)
strat_df.groupby("a", as_index=False).agg(
    n_years=("year", "count"),
    strict_win_n=("gain_PoB_bbs", lambda x: int((x > 0).sum())),
    win_over_0p01_n=("gain_PoB_bbs", lambda x: int((x > .01).sum())),
    strict_win_pct=("gain_PoB_bbs", lambda x: 100*(x > 0).mean()),
    win_over_0p01_pct=("gain_PoB_bbs", lambda x: 100*(x > .01).mean()),
    mean_utility_gap=("gain_PoB_bbs", "mean"),
).to_csv(OUT / "by_a_summary.csv", index=False)
'''
block = "from pathlib import Path\nOUT = Path(r'" + str(OUT) + "')\n" + \
        "OUT_CSV = r'" + str(OUT / "year_a_strategy_results.csv") + "'\n" + \
        "SUMMARY_CSV = r'" + str(OUT / "summary_metrics.csv") + "'\n" + block

run_nb = nbformat.v4.new_notebook(metadata=src.metadata)
for idx in range(9):
    c = nbformat.from_dict(src.cells[idx])
    if c.cell_type == "code":
        c.execution_count = None
        c.outputs = []
    run_nb.cells.append(c)
run_nb.cells.append(nbformat.v4.new_code_cell(block))
old_cwd = Path.cwd()
os.chdir(OUT)
try:
    executed = NotebookClient(run_nb, timeout=600, kernel_name="python3", allow_errors=False).execute()
    nbformat.write(executed, OUT / "executed_audit_cells.ipynb")
finally:
    os.chdir(old_cwd)

import pandas as pd
summary = pd.read_csv(OUT / "summary_metrics.csv")
summary.to_json(OUT / "summary_metrics.json", orient="records", indent=2)
manifest = {
    "source_notebook": "kansas/kansas_analysis.ipynb",
    "source_cells_setup": list(range(9)),
    "source_cell": 17,
    "source_cell_scope": "strategy comparison subsection only",
    "solver": "same solve_PoB defined in Kansas notebook; Gurobi if available",
    "win_definition_in_notebook": "u_PoB-u_BBS > 0.01 utility units",
    "risk_weight_values": [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99],
    "outputs": ["year_a_strategy_results.csv", "summary_metrics.csv", "by_a_summary.csv", "executed_audit_cells.ipynb"],
    "note": "Exploratory source-notebook reconstruction; not a change to paper claims or figures.",
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
print(summary.to_string(index=False))
