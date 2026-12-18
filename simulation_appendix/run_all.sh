#!/usr/bin/env bash
# Runs behind the simulation appendix, in sequence (each uses all cores), then the tables. A stage whose final output
# exists is skipped; stops at the first failure.
#   out_replicate  main experiment with simulated progeny (Table "replication")
#   out_info       realistic program, Kansas 1950-2019: budget s_c 0.15 (= paper's R = 0.1) and 0.5, breeder information
#                  model / trial (Table "realistic"); out_info_est: estimated envirotypes; out_info_ref: environments characterised by
#                  28 reference varieties in every division and year (trial data only); out_info_statewide: the
#                  same with the statewide yields of 12 varieties 1993-2006 only (the paper's Kansas panel), not used
# Inputs: ../data/simulation_results.parquet (pair positions), cand/*.csv.gz (AlphaSimR lines, alphasimr_candidates.R),
# data/ (Kansas PDSI and NASS yields, fetch_kansas_1950.py).
set -euo pipefail
cd "$(dirname "$0")"
[ -f out_replicate/metrics.json ] || python sim_replicate.py out_replicate --pairs 5000 --reps 20 --case-reps 200 --workers 11 > out_replicate.log 2>&1
[ -f out_info/reps.csv ] || python sim_realistic.py out_info --pairs 2000 --reps 20 --s-c 0.15 0.5 --info model trial --workers 11 > out_info.log 2>&1
[ -f out_info_est/reps.csv ] || python sim_realistic.py out_info_est --pairs 2000 --reps 20 --s-c 0.15 0.5 --info estimated:0.22 estimated:0.375 --workers 11 > out_info_est.log 2>&1
[ -f out_info_ref/reps.csv ] || python sim_realistic.py out_info_ref --pairs 2000 --reps 20 --s-c 0.15 0.5 --info reference:28 --workers 11 > out_info_ref.log 2>&1
[ -f out_info_statewide/reps.csv ] || python sim_realistic.py out_info_statewide --pairs 2000 --reps 20 --s-c 0.15 0.5 --info statewide:12 --workers 11 > out_info_statewide.log 2>&1
[ -f out_clair/clair.csv ] || python clairvoyance.py --workers 11 > out_clair.log 2>&1
python make_appendix_tables.py
python compare_trial_versions.py   # side note: division vs statewide reference varieties
echo "all done"
