# Insurance CLEAR diagnosis

This is an artifact-only reconstruction; it fits no models. Run:

```bash
/root/.venvs/pcsuq-oob/bin/python experiments/aligned-oob-17/analyses/insurance-clear/analyze.py
```

The script reads the ten preserved seed-777--786 NPZs and the original
Insurance response CSV. It recreates the sklearn outer pool/test order,
allows at most `2e-12` response CSV round-trip error, and reconstructs stored
CLEAR and PCS test intervals exactly (`max_abs_diff == 0`). Canonical claims
below therefore use frozen stored components and parameters, not a modern
source replay of lambda selection.

## Result

Across the ten seeds, CLEAR has coverage `0.9067164`, mean width `14464.0061`,
two-sided pinball `537.9219`, and interval score `21516.8772`. PCS has coverage
`0.9123134`, mean width `9773.9546`, pinball `564.2653`, and interval score
`22570.6133`. CLEAR is about `1.48` times as wide, while its held-out pinball
and score are about `4.7%` better. CLEAR wins held-out pinball on 8/10 seeds.

On the OOB calibration rows, CLEAR pinball is `546.1659` versus `587.3280` for
the exact stored PCS endpoint; CLEAR wins all ten seeds. Mean stored lambda is
`1.541895`, mean gamma is `0.855057`, and about `55.7%` of effective CLEAR test
width is aleatoric. Mean left/right radii are `4278.8 / 10185.2` for CLEAR and
`4126.7 / 5647.3` for PCS. Mean lower/upper tail pinball is `201.0 / 874.9` for
CLEAR and `177.1 / 951.5` for PCS. The response skew is `1.516`; nine seeds
select ExpectileGAM and one selects QXGB.

## Why the endpoint does not fix width

Current CLEAR uses side radius

`gamma * (aleatoric + lambda * epistemic)`.

CLEAR gamma is not floored. As `lambda -> infinity`, conformal rescaling drives
the effective aleatoric coefficient toward zero and approaches a recalibrated
epistemic-only policy. On Insurance every PCS gamma exceeds the PCS floor of
one, so that limit equals the stored PCS intervals. The finite grid stops at
100 and has no literal infinity endpoint, but adding this endpoint would not
change Insurance selection under the stated pinball objective: its calibration
loss is worse on every seed.

This is an objective mismatch, not a broken lambda search. Minimizing
two-sided pinball (equivalently, interval score up to the positive constant
factor `4/alpha` under this report's halved pinball definition) does not
minimize mean width. Adding PCS can guarantee no worse calibration loss, not
no worse width, and supplies no held-out guarantee.

The verdict is plain: Insurance is a right-skewed loss/width tradeoff. CLEAR
spends much more width on the upper tail and reduces upper-tail loss enough to
improve its optimization target. It is bad only under the mean-width headline.
If mean width is the target, selection must change—for example to width
minimization or a loss-tolerance/Pareto rule—not merely add an endpoint.

The held-out response-quartile decomposition—forming quartiles within each
seed and then macro-averaging metrics over seeds—shows where the aggregate gain
comes from:

| response quartile | CLEAR/PCS width | CLEAR/PCS pinball | CLEAR coverage | PCS coverage |
|---|---:|---:|---:|---:|
| Q1 | 1.540 | 1.600 | 0.912 | 0.976 |
| Q2 | 1.479 | 1.501 | 0.978 | 0.996 |
| Q3 | 1.482 | 1.108 | 0.942 | 0.936 |
| Q4 | 1.425 | 0.719 | 0.796 | 0.742 |

CLEAR is worse in the lower three quartiles; its 28% top-quartile pinball gain
more than pays for those losses. This is not just a smoker-group effect: the
CLEAR/PCS pinball ratio is 0.925 for non-smokers but 1.066 for smokers.

Replaying current source with the actual serialized 411-point `LAMBDA_GRID`
recovers the stored lambda/gamma choices and test intervals to maximum absolute
difference `7.28e-12`; stored parameters reconstruct bitwise. The earlier
~311-unit discrepancy came from incorrectly replaying the unrelated 4,011-point
default grid, not from source drift.
