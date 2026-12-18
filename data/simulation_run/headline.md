# Headline

Finalise exit code 0. Raw gain = U_s - U_base (main measure). Normalised gain = (U_s - U_base)/(U_clair - U_base), same condition, rows with |U_clair - U_base| < 1e-6 excluded. Shares on normalised gains: strict (g_PoB - g_R > 1e-9) and relative 20% ((g_PoB - g_R)/(|g_R| + 1e-9) >= 0.2).

## deterministic

rows 194481 (expected 194481), errors 0, timeouts 0, gate failures 0; Clairvoyance - Base: mean 0.132964, median 0.106766; degenerate rows excluded from normalised gains: 15040 (kept 179441)

| strategy | raw mean | raw median | norm mean | norm median | PoB - s raw mean | PoB - s raw median | PoB beats s strict | PoB beats s rel20 | tie rule changed genotype |
|---|---|---|---|---|---|---|---|---|---|
| BeatBest | 0.0444521 | 0.0424575 | 0.37051 | 0.309866 | 0.0215979 | 0.00243009 | 0.845621 | 0.396754 | 165375 |
| BeatBestS | 0.0602259 | 0.0375587 | 0.444549 | 0.40774 | 0.00582415 | 7.34066e-07 | 0.838008 | 0.311211 | 124362 |
| PoB | 0.06605 | 0.0528528 | 0.497872 | 0.507976 |  |  |  |  |  |
| MaxMarket | 0.0101272 | 8.8506e-05 | 0.0953647 | 0.00104581 | 0.0559228 | 0.0313509 | 0.956392 | 0.859335 | 152322 |
| all rivals | | | | | | | 0.829677 | 0.0449228 | |

## breeding_sd0.05

rows 194481 (expected 194481), errors 0, timeouts 0, gate failures 0; Clairvoyance - Base: mean 0.133165, median 0.107234; degenerate rows excluded from normalised gains: 6680 (kept 187801)

| strategy | raw mean | raw median | norm mean | norm median | PoB - s raw mean | PoB - s raw median | PoB beats s strict | PoB beats s rel20 | tie rule changed genotype |
|---|---|---|---|---|---|---|---|---|---|
| BeatBest | 0.032986 | 0.0339558 | 0.256255 | 0.216933 | 0.0206856 | 0.00242946 | 0.776993 | 0.386808 | 165375 |
| BeatBestS | 0.0475478 | 0.0254067 | 0.317885 | 0.238011 | 0.00612376 | 7.34066e-07 | 0.800033 | 0.323678 | 124362 |
| PoB | 0.0536716 | 0.0416875 | 0.367131 | 0.353392 |  |  |  |  |  |
| MaxMarket | -0.00293257 | -1.77008e-09 | -0.0243805 | -9.848e-07 | 0.0566042 | 0.0322654 | 0.948078 | 0.870704 | 152322 |
| all rivals | | | | | | | 0.762573 | 0.0646535 | |

## planting_s0.5

rows 194481 (expected 194481), errors 0, timeouts 0, gate failures 0; Clairvoyance - Base: mean 2.01086, median 2.19727; degenerate rows excluded from normalised gains: 0 (kept 194481)

| strategy | raw mean | raw median | norm mean | norm median | PoB - s raw mean | PoB - s raw median | PoB beats s strict | PoB beats s rel20 | tie rule changed genotype |
|---|---|---|---|---|---|---|---|---|---|
| BeatBest | 0.037537 | 0.0400788 | 0.0135558 | 0.0286104 | 0.00691148 | 2.64994e-06 | 0.561119 | 0.326968 | 165375 |
| BeatBestS | 0.00809625 | 0 | -0.0129914 | 0 | 0.0363523 | 5.03413e-07 | 0.676806 | 0.278809 | 124362 |
| PoB | 0.0444485 | 0.0603688 | 0.0100226 | 0.0340697 |  |  |  |  |  |
| MaxMarket | -0.0482304 | 2.46405e-05 | -0.0401935 | 9.23487e-06 | 0.0926789 | 0.0660477 | 0.639924 | 0.551108 | 152322 |
| all rivals | | | | | | | 0.423512 | 0.0760743 | |

## both_s0.5_sd0.05

rows 194481 (expected 194481), errors 0, timeouts 0, gate failures 0; Clairvoyance - Base: mean 2.011, median 2.19751; degenerate rows excluded from normalised gains: 0 (kept 194481)

| strategy | raw mean | raw median | norm mean | norm median | PoB - s raw mean | PoB - s raw median | PoB beats s strict | PoB beats s rel20 | tie rule changed genotype |
|---|---|---|---|---|---|---|---|---|---|
| BeatBest | 0.026071 | 0.032992 | 0.0078324 | 0.0202797 | 0.00599916 | 1.78367e-06 | 0.558039 | 0.326793 | 165375 |
| BeatBestS | -0.00458176 | 0 | -0.0193904 | 0 | 0.0366519 | 5.0699e-07 | 0.677593 | 0.279436 | 124362 |
| PoB | 0.0320701 | 0.0508664 | 0.00383207 | 0.0247804 |  |  |  |  |  |
| MaxMarket | -0.0612902 | -0.0242012 | -0.0468518 | -0.00933979 | 0.0933603 | 0.0666037 | 0.640793 | 0.550434 | 152322 |
| all rivals | | | | | | | 0.421404 | 0.0782596 | |

## Timing per pair

plan 0.533335 s, total mean 2.59979 s, max 9.17299 s

