# Aligned OOB 17

The completed benchmark compares six policies on 17 datasets and ten seeds.
It is practical two-stage OOB (`two_stage_oob=true`,
`strict_response_exclusion=false`), not strict leave-one-response-out
cross-fitting.

Run one uncapped dataset/seed job:

```bash
/root/.venvs/pcsuq-oob/bin/python experiments/aligned-oob-17/oob_pilot_runner.py \
  --dataset data_airfoil --seed 777 \
  --data-root /root/repos/PCS_UQ/experiments/data/regression \
  --out-dir /path/to/output --b-ep 1000 --b-al 100 --n-jobs 8
```

The historical runner filename is retained because the frozen TALENT source
tree imports its learner helpers through a symlink. It is now the only aligned
OOB runner. It performs the outer 80/20 split, temporary 75/25 learner
screening, shared epistemic and aleatoric OOB fits, and all six policy
evaluations. Compact NPZs retain only components needed to reconstruct every
interval exactly.

Collect all 170 completed jobs:

```bash
/root/.venvs/pcsuq-oob/bin/python experiments/aligned-oob-17/collect.py \
  --jobs-root /path/to/output/jobs --output-dir /path/to/aggregate
```

For the minimal three-array SCF submission, dry-run, status, and collection
workflow, see [`scf/README.md`](scf/README.md).

Run either fixed-XGBoost split-conformal allocation with the single runner:

```bash
/root/.venvs/pcsuq-oob/bin/python experiments/aligned-oob-17/split-conformal/run.py \
  --inner-train-fraction 0.5 --output-dir /path/to/split-results
```

Use `0.75` for the appendix sensitivity. The protected 50/50 and 75/25
snapshots remain in `results/` unchanged. The canonical aligned result remains
`results/aggregate/combined_rows.csv` (1,020 rows). It contains the historical
five-feature Computer ablation and must retain that caveat; new runs default
to every ordered column in `X.csv`.

The artifact-only Insurance diagnosis is in
`analyses/insurance-clear/`. The existing `analyses/feature-scope/` script is a
small read-only sensitivity analysis. Historical protocol reports and frozen
result/audit files remain as provenance; obsolete pilots and one-off audit
executables were removed.
