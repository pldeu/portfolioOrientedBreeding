"""Kansas adoption figures (paper Figures 13 and 14) from the Kansas notebook, offline.

Usage: python fig_adoption.py [out_dir]   (default: ../outputs/kansas_adoption)

The notebook source cells are executed in an isolated namespace and working
directory. Figures 13 and 14 (fig_killer_final_v3_a.png, _b.png) are written to out_dir.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "kansas_analysis.ipynb"
OUTPUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent / "outputs" / "kansas_adoption"
OUTPUT.mkdir(parents=True, exist_ok=True)
NOTEBOOK_SIDE_OUTPUTS = OUTPUT / "notebook_side_outputs"
NOTEBOOK_SIDE_OUTPUTS.mkdir(parents=True, exist_ok=True)
os.chdir(NOTEBOOK_SIDE_OUTPUTS)
plt.show = lambda *args, **kwargs: None

# These are the final notebook cells that supply the exact Figure 4 inputs.
# Cell 60 supplies the Barkley Table A1 data and conversion functions; cell 6
# supplies Table 1 shares; cell 19 supplies the full share table. Cell 84's
# effective-release derivation is executed in isolation below to avoid that
# cell's unrelated plotting and prediction operations. No web/scraping cells
# are executed.
CELL_IDS = [60, 6, 19, 119, 122, 126, 127, 131, 133, 134, 136, 137]
nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
namespace: dict[str, object] = {
    "__name__": "__kansas_figure_rebuild__",
    "np": np,
    "pd": pd,
    "plt": plt,
}
logs: list[str] = []
for cell_id in CELL_IDS:
    source = "".join(nb["cells"][cell_id].get("source", []))
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture), contextlib.redirect_stderr(capture):
        exec(compile(source, f"kansas.ipynb cell {cell_id}", "exec"), namespace)
    logs.append(f"CELL {cell_id}: executed ({len(source)} source chars)\n{capture.getvalue()}")
    # Cell 119 returns the adopted dominant trio under the name `trio`; later
    # analysis cells in the original sequential notebook refer to this alias.
    if cell_id == 119:
        namespace["dominant_trio"] = namespace["trio"]
    if cell_id == 60:
        namespace["cmap_stack"] = namespace["plt"].cm.tab20(
            namespace["np"].linspace(0, 1, len(namespace["varieties_A1"]))
        )
    if cell_id == 19:
        # Exact effective-release derivation from cell 84, isolated from that
        # cell's later unrelated prediction/plotting operations.
        effective = {}
        for variety in namespace["varieties_A1"]:
            if variety not in namespace["all_planted"]:
                continue
            for yi, year in enumerate(namespace["planted_years"]):
                if namespace["all_planted"][variety][yi] > 0:
                    effective[variety] = year
                    break
            else:
                effective[variety] = namespace["release_years"].get(variety, 9999)
        namespace["effective_release"] = effective

# Cell 137 writes both figures (drawn at the paper's text width) to the canonical filenames in the output cwd.
for panel in ("a", "b"):
    generated = NOTEBOOK_SIDE_OUTPUTS / f"fig_killer_final_v3_{panel}.png"
    if not generated.exists():
        raise FileNotFoundError(f"Cell 137 did not create {generated}")
    generated.replace(OUTPUT / generated.name)
panel_a_path, panel_b_path = OUTPUT / "fig_killer_final_v3_a.png", OUTPUT / "fig_killer_final_v3_b.png"


(OUTPUT / "execution_log.txt").write_text("\n".join(logs), encoding="utf-8")
print("wrote", panel_a_path, panel_b_path)
