# Aligned-17 sensitivities

## Computer feature-scope mismatch

The completed aligned OOB run used the historical five-feature Computer policy,
while the fixed-XGBoost 75/25 sensitivity loads all 21 `X.csv` features. The
deletion sensitivity below belongs to the former 75/25 plot, not the corrected
paper-primary 50/50 split arm.

A paired deletion sensitivity shows that Computer does not cause the fixed-XGB
baseline's wide intervals:

| Variant | Fixed-XGB split macro ratio | Fixed-XGB split mean dataset ratio | Additive OOB macro / mean ratio | CLEAR macro / mean ratio |
|---|---:|---:|---:|---:|
| All 17 | 1.310 | 1.312 | 1.077 / 1.046 | 1.006 / 0.990 |
| Exclude Computer | 1.336 | 1.351 | 1.079 / 1.047 | 1.007 / 0.990 |

Excluding Computer makes this 75/25 fixed-XGBoost split result look **worse**,
not better.
The mismatched Computer row therefore masks part of its inefficiency. Ratios
among the methods sharing the old OOB artifact barely move.

This is a deletion sensitivity, not a corrected full-feature aligned-17 result.
A true corrected result requires rerunning the OOB methods on Computer with all
21 features; the separate TALENT run already shows that full-feature Computer
returns PCS width to the paper/repository scale.

## Reproduce

```bash
python experiments/aligned-oob-17/analyses/feature-scope/computer_feature_sensitivity.py \
  --oob-rows experiments/aligned-oob-17/results/aggregate/combined_rows.csv \
  --split-rows experiments/aligned-oob-17/results/split-conformal-alt-75-25/raw.csv \
  --out experiments/aligned-oob-17/analyses/feature-scope/computer_feature_sensitivity.csv
```
