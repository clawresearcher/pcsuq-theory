# Round 24: small official PCS n_boot=100, seeds 0–4

Official PCS pickles regenerated for Energy, Airfoil, Computer, and Naval with `n_boot=100` and `n_runs=5`, then evaluated with `pcs-official` and `pcs-plus-official` on seeds 0–4. This is the first multi-seed stability check for PCS-UQ+.

| dataset | seeds | PCS cov | PCS width | PCS gamma | PCS+ cov | PCS+ width | PCS+ beta | PCS+ gamma | width improvement % | cov delta | worst subgroup PCS | worst subgroup PCS+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| data_airfoil | 5 | 0.9595 | 0.2196 | 1.5416 | 0.9588 | 0.2188 | 0.1521 | 1.4478 | 0.3454 | -0.000664 | 0.9236 | 0.9216 |
| data_computer | 5 | 0.9519 | 10.5382 | 407.0511 | 0.9506 | 0.0990 | 1.5279 | 1.9743 | 99.0606 | -0.0013 | 0.8970 | 0.8647 |
| data_energy_efficiency | 5 | 0.9623 | 0.0611 | 1.3336 | 0.9623 | 0.0579 | 0.1597 | 1.0700 | 5.2319 | 0.0000 | 0.9169 | 0.9006 |
| data_naval_propulsion | 5 | 0.9502 | 0.000714 | 11.0427 | 0.9527 | 0.000604 | 0.000123 | 3.0179 | 15.4208 | 0.0025 | 0.9213 | 0.9137 |

## Aggregate

- Mean width improvement across these datasets: `30.01%`; median: `10.33%`.
- Mean coverage delta: `0.0001`.

## Computer per-seed diagnosis

Computer is not a wrapper bug. In the official PCS pickles, model selection picks QRF for seeds 0–3 and ExpectileGAM for seed 4. QRF gives degenerate one-sided raw intervals on many validation rows, so multiplicative calibration can become impossible or nearly impossible.

| seed | selected model | PCS gamma | PCS width | PCS+ beta | PCS+ gamma | PCS+ width | width improvement % | impossible one-sided miss frac |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | QRF | 1000.0 | 26.4572 | 0.9600 | 2.0833 | 0.0955 | 99.64 | 0.0525 |
| 1 | QRF | 1000.0 | 25.3379 | 0.9600 | 2.0408 | 0.0913 | 99.64 | 0.0586 |
| 2 | QRF | 7.6190 | 0.1943 | 0.8400 | 2.3055 | 0.0979 | 49.61 | 0.0445 |
| 3 | QRF | 19.0476 | 0.5085 | 0.7350 | 2.4024 | 0.0998 | 80.37 | 0.0494 |
| 4 | ExpectileGAM | 8.5886 | 0.1933 | 4.1447 | 1.0394 | 0.1104 | 42.86 | 0.0000 |

For QRF seeds, 4.5–5.9% of validation rows are impossible misses under pure multiplicative PCS because the true value lies outside the interval on a side where the raw radius is exactly zero (`median == lower` or `median == upper`). A 95% calibration target therefore forces gamma to the cap or to a very large value. PCS+ fixes the geometry by adding a nonzero beta floor.

## Artifacts

- `/root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round24_small_nboot100_s0to4`
- `/root/repos/pcsuq-theory-private/notes/clear-plus/runner_official_pcs_plus_round24_small_nboot100_s0to4_raw.csv`
- `/root/repos/pcsuq-theory-private/notes/clear-plus/runner_official_pcs_plus_round24_small_nboot100_s0to4_summary.csv`
- `/root/repos/pcsuq-theory-private/notes/clear-plus/round24_small_nboot100_s0to4_pcsplus_summary.csv`
