# Round 12 Energy PCS Bootstrap Scaling Report

Date: 2026-07-04
Owner: Codex for Anthony Ozerov. No commit or push.

## Executive Verdict

CLEAR+ gains are stable for width and pinball as official PCS `n_boot` increases on `data_energy_efficiency`, seed index `0`, but the coverage *advantage over CLEAR* is not monotone. CLEAR+ is narrower at every tested count, with width improvement from `6.38%` to `11.25%`, and pinball is lower at every count. Coverage is higher than CLEAR at `n_boot=5` and `10`, equal at `25`, and lower by one test point (`-0.006494`) at `50` and `100`; CLEAR+ still remains above nominal 95% coverage at all counts.

The selected official PCS top model is stable (`QXGB`) across `n_boot=5,10,25,50,100`. PCS gamma decreases as expected as bootstrap raw intervals widen. CLEAR+ beta is mostly stable (`0.3` through `n_boot=50`) but changes to `0.1` at `n_boot=100`; beta choice should therefore be treated as mildly sensitive at higher PCS bootstrap counts.

## Artifacts

- Generated official PCS root: `notes/clear-plus/official_pcs_generation_round12_energy_nboot/`
- Manifest: `notes/clear-plus/official_pcs_generation_round12_energy_nboot_manifest.json`
- Manifest copy under generation root: `notes/clear-plus/official_pcs_generation_round12_energy_nboot/official_pcs_generation_round12_energy_nboot_manifest.json`
- Runner outputs: `notes/clear-plus/runner_official_round12_energy_nboot<B>_*` for `B in 5,10,25,50,100`
- Combined all-group scaling CSV: `notes/clear-plus/runner_official_round12_energy_nboot_scaling_rows.csv`
- Subgroup scaling CSV: `notes/clear-plus/runner_official_round12_energy_nboot_subgroup_rows.csv`
- Raw interval width CSV: `notes/clear-plus/runner_official_round12_energy_nboot_raw_interval_widths.csv`

## Commands And Exit Codes

Setup commands:

```bash
mkdir -p notes/clear-plus/official_pcs_generation_round12_energy_nboot
```

Exit code: `0`.

```bash
for b in 5 10 25 50; do mkdir -p "notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot${b}/logs" "notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot${b}/models"; ln -sfn /root/repos/clear-official/data "notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot${b}/data"; done
```

Exit code: `0`.

```bash
mkdir -p notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot100/logs notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot100/models
ln -sfn /root/repos/clear-official/data notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot100/data
```

Each command exited `0`.

Exact generation and runner commands:

n_boot=5 generation, exit 0, wall 3.1s
```bash
/usr/bin/time -f 'WALL_SECONDS=%e' taskset -c 0-4 timeout 5m prlimit --as=4000000000 --rss=4000000000 --cpu=300 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 PYTHONPATH=/root/repos/clear-official/PCS_UQ/src .venv-pcsuq-oob/bin/python /root/repos/clear-official/src/pcs/train_pcs_quantile.py --datasets data_energy_efficiency --seed_index 0 --n_boot 5 --n_jobs 1 --project_root /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot5 --alphas 0.05 --top_k 1 --n_runs 1 --log_file /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot5/logs/data_energy_efficiency_qpcs_nboot5.log
```
n_boot=5 runner, exit 0, wall 2.91s
```bash
/usr/bin/time -f 'WALL_SECONDS=%e' taskset -c 0-4 timeout 5m prlimit --as=4000000000 --rss=4000000000 --cpu=300 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 .venv-pcsuq-oob/bin/python notes/clear-plus/clear_plus_benchmark.py --datasets data_energy_efficiency --seed-indices 0 --methods clear clear-plus --clear-component-source official-pcs-external --official-pcs-models-dir /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot5/models/pcs_top1_qpcs_1_standard --official-pcs-confidence 95 --official-aleatoric-n-bootstraps 3 --official-pcs-run-key-template 'run_{seed_index}' --out-prefix notes/clear-plus/runner_official_round12_energy_nboot5
```
n_boot=10 generation, exit 0, wall 3.1s
```bash
/usr/bin/time -f 'WALL_SECONDS=%e' taskset -c 0-4 timeout 5m prlimit --as=4000000000 --rss=4000000000 --cpu=300 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 PYTHONPATH=/root/repos/clear-official/PCS_UQ/src .venv-pcsuq-oob/bin/python /root/repos/clear-official/src/pcs/train_pcs_quantile.py --datasets data_energy_efficiency --seed_index 0 --n_boot 10 --n_jobs 1 --project_root /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot10 --alphas 0.05 --top_k 1 --n_runs 1 --log_file /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot10/logs/data_energy_efficiency_qpcs_nboot10.log
```
n_boot=10 runner, exit 0, wall 2.7s
```bash
/usr/bin/time -f 'WALL_SECONDS=%e' taskset -c 0-4 timeout 5m prlimit --as=4000000000 --rss=4000000000 --cpu=300 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 .venv-pcsuq-oob/bin/python notes/clear-plus/clear_plus_benchmark.py --datasets data_energy_efficiency --seed-indices 0 --methods clear clear-plus --clear-component-source official-pcs-external --official-pcs-models-dir /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot10/models/pcs_top1_qpcs_1_standard --official-pcs-confidence 95 --official-aleatoric-n-bootstraps 3 --official-pcs-run-key-template 'run_{seed_index}' --out-prefix notes/clear-plus/runner_official_round12_energy_nboot10
```
n_boot=25 generation, exit 0, wall 3.7s
```bash
/usr/bin/time -f 'WALL_SECONDS=%e' taskset -c 0-4 timeout 5m prlimit --as=4000000000 --rss=4000000000 --cpu=300 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 PYTHONPATH=/root/repos/clear-official/PCS_UQ/src .venv-pcsuq-oob/bin/python /root/repos/clear-official/src/pcs/train_pcs_quantile.py --datasets data_energy_efficiency --seed_index 0 --n_boot 25 --n_jobs 1 --project_root /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot25 --alphas 0.05 --top_k 1 --n_runs 1 --log_file /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot25/logs/data_energy_efficiency_qpcs_nboot25.log
```
n_boot=25 runner, exit 0, wall 3.01s
```bash
/usr/bin/time -f 'WALL_SECONDS=%e' taskset -c 0-4 timeout 5m prlimit --as=4000000000 --rss=4000000000 --cpu=300 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 .venv-pcsuq-oob/bin/python notes/clear-plus/clear_plus_benchmark.py --datasets data_energy_efficiency --seed-indices 0 --methods clear clear-plus --clear-component-source official-pcs-external --official-pcs-models-dir /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot25/models/pcs_top1_qpcs_1_standard --official-pcs-confidence 95 --official-aleatoric-n-bootstraps 3 --official-pcs-run-key-template 'run_{seed_index}' --out-prefix notes/clear-plus/runner_official_round12_energy_nboot25
```
n_boot=50 generation, exit 0, wall 5.21s
```bash
/usr/bin/time -f 'WALL_SECONDS=%e' taskset -c 0-4 timeout 5m prlimit --as=4000000000 --rss=4000000000 --cpu=300 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 PYTHONPATH=/root/repos/clear-official/PCS_UQ/src .venv-pcsuq-oob/bin/python /root/repos/clear-official/src/pcs/train_pcs_quantile.py --datasets data_energy_efficiency --seed_index 0 --n_boot 50 --n_jobs 1 --project_root /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot50 --alphas 0.05 --top_k 1 --n_runs 1 --log_file /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot50/logs/data_energy_efficiency_qpcs_nboot50.log
```
n_boot=50 runner, exit 0, wall 3.71s
```bash
/usr/bin/time -f 'WALL_SECONDS=%e' taskset -c 0-4 timeout 5m prlimit --as=4000000000 --rss=4000000000 --cpu=300 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 .venv-pcsuq-oob/bin/python notes/clear-plus/clear_plus_benchmark.py --datasets data_energy_efficiency --seed-indices 0 --methods clear clear-plus --clear-component-source official-pcs-external --official-pcs-models-dir /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot50/models/pcs_top1_qpcs_1_standard --official-pcs-confidence 95 --official-aleatoric-n-bootstraps 3 --official-pcs-run-key-template 'run_{seed_index}' --out-prefix notes/clear-plus/runner_official_round12_energy_nboot50
```
n_boot=100 generation, exit 0, wall 8.11s
```bash
/usr/bin/time -f 'WALL_SECONDS=%e' taskset -c 0-4 timeout 5m prlimit --as=4000000000 --rss=4000000000 --cpu=300 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 PYTHONPATH=/root/repos/clear-official/PCS_UQ/src .venv-pcsuq-oob/bin/python /root/repos/clear-official/src/pcs/train_pcs_quantile.py --datasets data_energy_efficiency --seed_index 0 --n_boot 100 --n_jobs 1 --project_root /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot100 --alphas 0.05 --top_k 1 --n_runs 1 --log_file /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot100/logs/data_energy_efficiency_qpcs_nboot100.log
```
n_boot=100 runner, exit 0, wall 3.71s
```bash
/usr/bin/time -f 'WALL_SECONDS=%e' taskset -c 0-4 timeout 5m prlimit --as=4000000000 --rss=4000000000 --cpu=300 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 .venv-pcsuq-oob/bin/python notes/clear-plus/clear_plus_benchmark.py --datasets data_energy_efficiency --seed-indices 0 --methods clear clear-plus --clear-component-source official-pcs-external --official-pcs-models-dir /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot100/models/pcs_top1_qpcs_1_standard --official-pcs-confidence 95 --official-aleatoric-n-bootstraps 3 --official-pcs-run-key-template 'run_{seed_index}' --out-prefix notes/clear-plus/runner_official_round12_energy_nboot100
```

## Generation Status

| n_boot | exit | wall_s | official_s | pickle | size | top | ranking | PCS gamma | GAM | raw test width mean/median | cal test width mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0 | 3.1 | 1.21925 | /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot5/models/pcs_top1_qpcs_1_standard/data_energy_efficiency_pcs_results_95.pkl | 144572 | QXGB | QXGB=0.997881, ExpectileGAM=0.988888, QRF=0.972150 | 4.5962013 | True, lam=0.00398107170553 | 0.728737/0.606875 | 3.34942 |
| 10 | 0 | 3.1 | 1.38778 | /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot10/models/pcs_top1_qpcs_1_standard/data_energy_efficiency_pcs_results_95.pkl | 144572 | QXGB | QXGB=0.997881, ExpectileGAM=0.988888, QRF=0.972150 | 2.6610517 | True, lam=0.00398107170553 | 0.990776/0.84278 | 2.63651 |
| 25 | 0 | 3.7 | 2.09422 | /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot25/models/pcs_top1_qpcs_1_standard/data_energy_efficiency_pcs_results_95.pkl | 144572 | QXGB | QXGB=0.997881, ExpectileGAM=0.988888, QRF=0.972150 | 1.780923 | True, lam=0.00398107170553 | 1.37382/1.07464 | 2.44666 |
| 50 | 0 | 5.21 | 3.48892 | /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot50/models/pcs_top1_qpcs_1_standard/data_energy_efficiency_pcs_results_95.pkl | 144572 | QXGB | QXGB=0.997881, ExpectileGAM=0.988888, QRF=0.972150 | 1.6052186 | True, lam=0.00398107170553 | 1.56533/1.14168 | 2.5127 |
| 100 | 0 | 8.11 | 6.28977 | /root/repos/pcsuq-theory-private/notes/clear-plus/official_pcs_generation_round12_energy_nboot/nboot100/models/pcs_top1_qpcs_1_standard/data_energy_efficiency_pcs_results_95.pkl | 144572 | QXGB | QXGB=0.997881, ExpectileGAM=0.988888, QRF=0.972150 | 1.4485556 | True, lam=0.00398107170553 | 1.60686/1.20086 | 2.32763 |

Raw and calibrated test interval width summaries:

| n_boot | raw mean | raw median | raw min | raw max | calibrated mean | calibrated median |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 0.728737 | 0.6068753 | 0.08395309 | 2.526559 | 3.349422 | 2.789321 |
| 10 | 0.9907759 | 0.8427797 | 0.200777 | 4.087637 | 2.636506 | 2.24268 |
| 25 | 1.373816 | 1.07464 | 0.2481949 | 5.716793 | 2.446661 | 1.913852 |
| 50 | 1.565331 | 1.141685 | 0.3340734 | 7.050733 | 2.512699 | 1.832654 |
| 100 | 1.606861 | 1.200863 | 0.3327963 | 6.721733 | 2.327628 | 1.739517 |

Full split-level width summaries are in `notes/clear-plus/runner_official_round12_energy_nboot_raw_interval_widths.csv` and the manifest.

## Runner Metrics

| n_boot | method | coverage | mean width | norm width | pinball | beta | lambda | gamma | PCS gamma | aleatoric_s | job_s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | clear | 0.94805195 | 2.1367409 | 0.058556889 | 0.037025913 | 0 | 1 | 1.5313654 | 4.5962013 | 0.33427 | 0.89835 |
| 5 | clear-plus | 0.95454545 | 1.9869356 | 0.054451509 | 0.034714007 | 0.3 | 1 | 0.99579922 | 4.5962013 | 0.33427 | 0.89835 |
| 10 | clear | 0.94805195 | 1.9859024 | 0.054423196 | 0.035310611 | 0 | 1 | 1.1949293 | 2.6610517 | 0.33385 | 0.92554 |
| 10 | clear-plus | 0.95454545 | 1.8341293 | 0.050263888 | 0.033394283 | 0.3 | 1 | 0.81086508 | 2.6610517 | 0.33385 | 0.92554 |
| 25 | clear | 0.96753247 | 2.1975133 | 0.060222343 | 0.034600545 | 0 | 1 | 1.1071485 | 1.780923 | 0.34414 | 0.961 |
| 25 | clear-plus | 0.96753247 | 1.950258 | 0.053446369 | 0.033023874 | 0.3 | 1 | 0.75449839 | 1.780923 | 0.34414 | 0.961 |
| 50 | clear | 0.98051948 | 2.1544212 | 0.059041415 | 0.035869768 | 0 | 0.3 | 1.9550269 | 1.6052186 | 0.41612 | 1.1972 |
| 50 | clear-plus | 0.97402597 | 1.9708577 | 0.054010899 | 0.033621147 | 0.3 | 0.3 | 1.1579722 | 1.6052186 | 0.41612 | 1.1972 |
| 100 | clear | 0.98051948 | 2.0743124 | 0.05684605 | 0.03329634 | 0 | 0.3 | 1.9236133 | 1.4485556 | 0.40182 | 1.1739 |
| 100 | clear-plus | 0.97402597 | 1.9420423 | 0.05322122 | 0.03258779 | 0.1 | 0.1 | 2.0293672 | 1.4485556 | 0.40182 | 1.1739 |

## CLEAR+ Minus CLEAR

| n_boot | coverage delta | width delta | norm width delta | pinball delta | width improvement % | subgroup avg coverage delta | subgroup avg norm width delta | worst subgroup coverage delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0.0064935065 | -0.14980532 | -0.00410538 | -0.0023119055 | 7.0109257 | 0.0062786812 | -0.0044269053 | -0.022340426 |
| 10 | 0.0064935065 | -0.15177313 | -0.0041593074 | -0.0019163284 | 7.6425269 | 0.0062391334 | -0.0044741 | 0.021276596 |
| 25 | 0 | -0.24725528 | -0.0067759738 | -0.0015766711 | 11.251594 | -0.00046359787 | -0.0070865992 | -0.013677812 |
| 50 | -0.0064935065 | -0.18356351 | -0.0050305155 | -0.0022486208 | 8.5203166 | -0.0065782571 | -0.0053950631 | -0.021276596 |
| 100 | -0.0064935065 | -0.13227004 | -0.0036248298 | -0.00070855048 | 6.3765728 | -0.0072058769 | -0.003865299 | -0.037487335 |

Width-improvement formula: `100*(CLEAR width - CLEAR+ width)/CLEAR width`.

## Subgroup Diagnostics

| n_boot | method | subgroup avg coverage | subgroup avg norm width | worst subgroup coverage |
| --- | --- | --- | --- | --- |
| 5 | clear | 0.94830114 | 0.059476239 | 0.87234043 |
| 5 | clear-plus | 0.95457982 | 0.055049333 | 0.85 |
| 10 | clear | 0.94875999 | 0.055402602 | 0.85106383 |
| 10 | clear-plus | 0.95499912 | 0.050928502 | 0.87234043 |
| 25 | clear | 0.96853906 | 0.061197554 | 0.92857143 |
| 25 | clear-plus | 0.96807546 | 0.054110955 | 0.91489362 |
| 50 | clear | 0.98060435 | 0.059935582 | 0.93617021 |
| 50 | clear-plus | 0.9740261 | 0.054540519 | 0.91489362 |
| 100 | clear | 0.98123197 | 0.057609378 | 0.95238095 |
| 100 | clear-plus | 0.9740261 | 0.053744079 | 0.91489362 |

Subgroup average normalized width deltas are negative at every tested count. Worst subgroup coverage is lower for CLEAR+ at `n_boot=5,25,50,100`, but higher at `n_boot=10`; at `n_boot=100`, CLEAR worst subgroup coverage is `0.952381` and CLEAR+ worst subgroup coverage is `0.914894`.

## Beta Stability

CLEAR+ beta is `0.3` at `n_boot=5,10,25,50` and `0.1` at `n_boot=100`. The beta choice is therefore stable across the required grid, but not stable once the optional `n_boot=100` point is included. CLEAR lambda is `1.0` through `n_boot=25`, then `0.3` at `50` and `100`; CLEAR+ lambda is `1.0` through `25`, `0.3` at `50`, and `0.1` at `100`.

## Beta=0 Identity And Alignment

| n_boot | split alignment | beta=0 identity | max interval diff | max lambda/gamma/beta diff |
| --- | --- | --- | --- | --- |
| 5 | pass | pass | 0 | 0/0/0 |
| 10 | pass | pass | 0 | 0/0/0 |
| 25 | pass | pass | 0 | 0/0/0 |
| 50 | pass | pass | 0 | 0/0/0 |
| 100 | pass | pass | 0 | 0/0/0 |

All generated pickles also passed required-key inspection with `run_0`, split sizes `train=460`, `val=154`, `calib=154`, `test=154`, top model `QXGB`, and no missing required keys.

## Verification

Compile:

```bash
.venv-pcsuq-oob/bin/python -m py_compile notes/clear-plus/clear_plus_benchmark.py notes/clear-plus/official_pcs_external_benchmark.py clear.py
```

Exit code: `0`.

JSON validation:

```bash
for f in notes/clear-plus/runner_official_round12_energy_nboot5_meta.json notes/clear-plus/runner_official_round12_energy_nboot10_meta.json notes/clear-plus/runner_official_round12_energy_nboot25_meta.json notes/clear-plus/runner_official_round12_energy_nboot50_meta.json notes/clear-plus/runner_official_round12_energy_nboot100_meta.json notes/clear-plus/official_pcs_generation_round12_energy_nboot_manifest.json notes/clear-plus/official_pcs_generation_round12_energy_nboot/official_pcs_generation_round12_energy_nboot_manifest.json; do .venv-pcsuq-oob/bin/python -m json.tool "$f" >/tmp/$(basename "$f").jsoncheck; done
```

Exit code: `0`.

Pickle inspection command exited `0` and printed one pass row per `n_boot`; runner split-alignment and external beta=0 identity assertion command exited `0` and printed pass rows for all five counts.

Local behavior smoke was not rerun because `clear_plus_benchmark.py` was not modified in this round; Round 11 already reran it after the integration patch. Ruff was attempted and unavailable:

```bash
ruff --version
```

Exit code: `127`; `ruff` is not installed as a shell command.

```bash
.venv-pcsuq-oob/bin/python -m ruff --version
```

Exit code: `1`; no `ruff` module in `.venv-pcsuq-oob`.

## Resource And Runtime Notes

All generation and runner commands used `.venv-pcsuq-oob/bin/python`, `taskset -c 0-4`, `timeout 5m`, `prlimit --as=4000000000 --rss=4000000000 --cpu=300`, `n_jobs=1`, and thread env vars set to `1`. Official aleatoric bootstraps were fixed at `3` throughout.

No command hit the timeout or memory limit. Optional `n_boot=100` was attempted because `n_boot=50` generation and runner consumption were comfortably fast; it succeeded with generation wall `8.11s` and runner wall `3.71s`.

## Interpretation

This remains a current-environment official-source scaling smoke, not final paper reproduction. On this dataset and seed, the promising Round 10 CLEAR+ signal persists in the most operational sense: CLEAR+ consistently narrows intervals and lowers pinball while keeping coverage above nominal. It does not consistently improve marginal or worst-subgroup coverage relative to CLEAR once PCS bootstrap count reaches `50` or `100`.

## Recommendation

Next round should be an all-17 single-seed small-`n_boot` runner smoke, staged at `n_boot=10` first with official aleatoric bootstraps still fixed at `3`. This probe shows the energy signal is not a fragile `n_boot=5` artifact, and the all-17 question is now more valuable than another one-dataset scaling point. Use the same bounded command pattern and stop on failures rather than escalating to multi-seed yet.
