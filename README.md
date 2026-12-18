# Portfolio-oriented breeding: code and data

This repository contains the code and data behind the paper about *Portfolio-oriented breeding*. It reproduces the simulation of 194,481 incumbent-variety pairs under four uncertainty conditions, every number and figure of the paper derived from it, the three illustrative scenarios, the Kansas winter wheat illustration and the simulation appendix.

## Contents

| Folder | Content |
|---|---|
| `simulation/` | The model and the full simulation run: breeding strategies (`GurobiPortfolioOptimizer.py`), farmer model and figures for single scenarios (`experiment_core.py`, `subplot_registry.py`), perfect-information benchmark (`exact_clairvoyance.py`) and the grid runner with its checks (`run_final.py`). `fixtures/` holds the incumbent pairs used by the pre-run checks. |
| `analysis/` | Scripts that turn the simulation results into the paper's numbers, decision rule, figures and illustrative scenarios. |
| `simulation_appendix/` | The simulation appendix (*Portfolio-oriented breeding in a simulated breeding program*): the main experiment with simulated progeny and a realistic Kansas wheat breeding program with noisy trials and estimated covariances. Scripts, Kansas weather and yield data (`data/`) and the simulated candidate lines (`cand/`). |
| `kansas/` | The Kansas analysis notebook (`kansas_analysis.ipynb`, with the published variety statistics of Barkley et al. 2010 written into its first cells) and scripts that produce the Kansas figures and numbers from it. |
| `data/` | `simulation_results.parquet`: the full simulation output (777,924 rows = 194,481 pairs x 4 conditions, 79 columns). `simulation_run/`: configuration, check results and summary of that run. |

All scripts write to a new output folder and do not overwrite existing results. `outputs/` is ignored by git.

## Installation

```
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name python3
```

The breeding strategies are solved with Gurobi, which needs a licence; free academic licences are available at gurobi.com/academia. The code was run with Python 3.13 and the package versions in `requirements.txt`.

## Reproducing the paper from the stored simulation results

Run from the repository root. Each step takes a few minutes or less on a laptop.

```
# 1. Paper numbers and the per-pair gain table (writes gains_v4.parquet and paper_numbers_v4.json)
python analysis/paper_numbers.py --merged data/simulation_results.parquet --out outputs/paper_numbers

# 2. Illustrative scenarios 1 to 3 (tables and figures)
python analysis/scenarios.py --out outputs/scenarios

# 3. Decision rule: hold-out metrics, leaves, cut-off sweep, exhaustive depth-2 search
python analysis/decision_rule.py --gains outputs/paper_numbers/gains_v4.parquet --out outputs/decision_rule --search --scenarios outputs/scenarios/scenarios_v4.json

# 4. Simulation figures for all four conditions
python analysis/figures.py --gains outputs/paper_numbers/gains_v4.parquet --out outputs/figures
```

| Paper item | Output |
|---|---|
| Figures 3 to 5 and the scenario tables (Section 4.1) | `outputs/scenarios/sc1.png` to `sc3.png`, `scenario_tables.tex`, `scenarios_v4.json` |
| Gains, dominance shares and the uncertainty table (Sections 4.2 to 4.4 and 4.6) | `outputs/paper_numbers/paper_numbers_v4.json` |
| Decision rule, Table 7 and Figure 11 (Section 4.5) | `outputs/decision_rule/` (`metrics.csv`, `classes.csv`, `leaves.csv`, `no_leaf_rivals.csv`, `sweep_train.csv`, `search.txt`) |
| Figure 6 | `outputs/figures/ecdf_norm_det.pdf` |
| Figure 7 and its appendix versions | `outputs/figures/gain_distributions_<condition>.pdf` |
| Figures 8 to 10 and their appendix versions | `outputs/figures/heatmap_*_<condition>.png` |
| Appendix figures by uncertainty condition | `outputs/figures/ecdf_raw_conditions.pdf`, `dominance_conditions.pdf` |

`<condition>` is `det` (no uncertainty), `breeding`, `planting` or `both`.

Figures are drawn at their printed size, so their text prints at 11 pt like the body text: the ECDF of Figure 6 at 0.65 of the text width, the heatmaps at 0.8 and all others at the full text width (6.3 in).

## Kansas wheat illustration

Run from the `kansas/` folder:

```
python fig_adoption.py          # Figures 13 and 14: adoption and its predictors
python fig_strategies.py        # Figure 15: strategy comparison across risk-preference weights
python fig_disagreement.py      # Figure 16: strategy disagreement map (444,600 grid points; about 8 min with --jobs=2)
python summary_numbers.py       # descriptive numbers: effective number of varieties, correlations of the dominant trio
python covariance_psd.py        # nearest positive semidefinite correction of the published covariance matrix
python year_risk_numbers.py     # PoB against the most stable single variety across years and risk-preference weights
```

Outputs go to `outputs/kansas_*`. The scripts run selected cells of `kansas_analysis.ipynb`; `fig_strategies.py` and `year_risk_numbers.py` do so through a Jupyter kernel, so `ipykernel` must be installed. In Figure 14, the two XGBoost rows are model fits that vary slightly between runs and package versions; the correlation rows are deterministic. The Kansas data are the published summary statistics of Barkley et al. (2010): mean yields, the variance-covariance matrix of 12 varieties and annual planted shares in Kansas, 1993 to 2006. The plot-level trial data are not needed and not included.

## Simulation appendix

The appendix checks whether PoB still beats BeatBest, BeatBestS and MaxMarket when the release is the best of a finite set of simulated lines chosen on noisy field trials and its covariances are estimated. Run from the repository root (Git Bash on Windows):

```
bash simulation_appendix/run_all.sh
```

| Stage | Script | Output | Time (11 workers) |
|---|---|---|---|
| Main experiment with simulated progeny, 4,984 incumbent pairs x 20 progeny sets | `sim_replicate.py` | `out_replicate/` | about 45 min |
| Realistic program, envirotype model known / per-line covariances | `sim_realistic.py --info model trial` | `out_info/` | about 7 min |
| Envirotype covariate with correlation 0.8 and 0.6 | `sim_realistic.py --info estimated:0.22 estimated:0.375` | `out_info_est/` | about 5 min |
| Trial data only: 28 reference varieties in every climate division and year | `sim_realistic.py --info reference:28` | `out_info_ref/` | about 5 min |
| Statewide reference varieties (12 varieties, 1993 to 2006); not used in the paper | `sim_realistic.py --info statewide:12` | `out_info_statewide/` | a few minutes |
| Clairvoyance: best line of each candidate set chosen with the true values | `clairvoyance.py` | `out_clair/clair.csv` | a few minutes |
| Appendix tables and figure | `make_appendix_tables.py` | `tables/replication.tex`, `tables/realistic.tex`, `tables/realistic_diff.tex`, `figures/pob_vs_rivals.pdf` | seconds |
| Division vs statewide reference varieties (side note) | `compare_trial_versions.py` | `tables/trial_versions.tex`, `figures/trial_versions_*.pdf` | seconds |

All outputs are written inside `simulation_appendix/` and ignored by git; a stage whose output exists is skipped, and the script stops at the first failing stage. Pair positions and the paper's Clairvoyance values come from `data/simulation_results.parquet`. `multi_env.py` holds the farmer's allocation problem (Gurobi) used by all stages.

Inputs:

- `cand/*.csv.gz`: simulated candidate lines (AlphaSimR 3.0.1, seed 1; rep 0 is the calibration set, reps 1 to 200 the candidate sets of 2,000 lines). They were generated with `Rscript alphasimr_candidates.R 200 cand/candidates_rho0.csv 0`, `... cand/candidates_rho-0.4.csv -0.4` (F1 progeny, main experiment) and `... cand/dh_rho0.csv 0 dh` (doubled haploids, realistic program), then gzipped. R and AlphaSimR are only needed to regenerate them.
- `data/`: May Palmer drought index by Kansas climate division (NOAA nClimDiv) and Kansas winter wheat yields by district and statewide (USDA NASS Quick Stats), 1950 onwards. `fetch_kansas_1950.py` downloads them again; it needs a free NASS API key in the environment variable `NASS_API_KEY`.

## Rerunning the simulation

`data/simulation_results.parquet` is the output of this run; rerunning it is only needed to check it. From `simulation/`:

```
python run_final.py run ../outputs/sim_smoke --pair-step 389 --chunk 100 --workers 4   # 500 pairs, about 15 minutes
python run_final.py run ../outputs/sim_full --workers 16                                 # full grid
python run_final.py finalise ../outputs/sim_full                                         # merged.csv and summary
```

The full grid needs about 140 CPU hours (2.6 s per pair with one Gurobi thread per worker); the stored results were computed with 48 workers in about 3 hours. A run first solves a set of fixture pairs and checks that MaxMarket clears its utility constraint, that PoB is never below 200 random feasible targets, that Clairvoyance is an upper bound, that every target lies in the genotype box, that the tie rule keeps each strategy's goal, and that the closed-form uncertainty penalties match Monte Carlo. It refuses to start if a check fails. A further check against earlier internal code versions (gate e in `run_final.py`) is skipped because those versions are not part of this repository. Interrupted runs continue with `--resume`. The run exits with a non-zero code if any check, chunk or row fails. A rerun reproduces Base, PoB and Clairvoyance to solver precision; BeatBest, BeatBestS and MaxMarket can differ in the fifth decimal, because their solvers stop within a relative optimality gap of 1e-4 and the search path depends on the number of threads.

Model parameters (`run_final.py`): p = 0.5, c = 0.1, genetic correlation 0, breeding budget R = 0.1, risk aversion 19.25, both incumbents on the grid {0, 0.05, ..., 1}^2. Conditions: no uncertainty; breeding uncertainty (SD 0.05); planting uncertainty (SD 0.50); both. The risk-aversion value 19.25 is an input to the simulation; its calibration is described in the paper's appendix.
