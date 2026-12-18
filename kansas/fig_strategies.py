"""Kansas strategy comparison (paper Figure 15) from the Kansas notebook.

Usage: python fig_strategies.py [out_dir]   (default: ../outputs/kansas_strategies)

Executes setup cells 0 to 8, then the first plotting block of cell 35 (metric units,
600 dpi, drawn at the paper's text width of 6.3 in with 11 pt text) through a Jupyter kernel.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import nbformat
import numpy as np
from nbclient import NotebookClient
from PIL import Image


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "kansas_analysis.ipynb"
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent / "outputs" / "kansas_strategies"
OUT.mkdir(parents=True, exist_ok=True)
os.chdir(OUT)

source_nb = nbformat.read(SOURCE, as_version=4)
run_nb = nbformat.v4.new_notebook(metadata=source_nb.metadata)
for idx in list(range(9)) + [35]:
    cell = nbformat.from_dict(source_nb.cells[idx])
    if cell.cell_type == "code":
        cell.execution_count = None
        cell.outputs = []
        if idx == 35:
            marker = "# PLOT 2: Strategy disagreement map"
            if marker not in cell.source:
                raise RuntimeError("Expected second-plot boundary not found in Kansas cell 35")
            cell.source = cell.source.split(marker, 1)[0]
    run_nb.cells.append(cell)

executed = NotebookClient(
    run_nb, timeout=None, kernel_name="python3", allow_errors=False  # cell 1 solves many portfolios; can take > 10 min
).execute()
executed_path = OUT / "kansas_pub_strategy_cells_executed.ipynb"
nbformat.write(executed, executed_path)
generated = OUT / "plot_pub_strategies.png"
print("wrote", generated)
