# Comparability audit evidence

Date: 2026-07-11
Repository: `/root/repos/pcsuq-theory-private`
Branch reported by Git: `pcsuq-plus-experiments`
Purpose: trace every material claim in the mathematical comparability audit to current code, source references, or a bounded read-only calculation

## Scope and safeguards

This round did not edit production Python, tests, wrappers, benchmark scripts, or prior reports. It did not reset, checkout, stash, revert, commit, push, install dependencies, run real-data fitting, or run a heavy benchmark. Numeric diagnostics used one process with OMP, OpenBLAS, MKL, and NumExpr thread caps set to one.

The requested `conda` environment could not be invoked because `conda` is not on `PATH`; the existing repository-local `.venv-pcsuq-oob/bin/python` was used for the two bounded diagnostics. This environment reported NumPy `2.4.6`.

## PI-priority correction evidence (2026-07-11)

This correction round preserves the original code/source observations and bounded diagnostics below. It changes conclusions and gates where the first audit over-weighted theorem cleanliness or froze an unevaluated implementation choice.

The controlling project guidance was read completely:

- `/root/.hermes/skills/research/prediction-interval-method-development/SKILL.md:1-75` requires held-out coverage/efficiency validation, direct integer score ranks, explicit floors/caps, honest approximate-OOB labeling, and empirical comparison of approximate versus paired-pipeline OOB. Most importantly, lines 44-45 prohibit demanding a separate tuning/calibration split solely for a conservative theorem and prohibit a blind numeric gamma floor across additive and multiplicative geometries.
- `/root/.hermes/skills/research/prediction-interval-method-development/references/pcs-clear-compositional-calibration.md:1-90` gives the direct-rank and `k=n+1` semantics at lines 35-55, the paired-pipeline in-sample-residual concern at lines 71-82, and the explicit same-calibration-sample PI priority at lines 84-86.

The corrected decisions and their evidence are:

| Corrected decision | Evidence / rationale |
|---|---|
| Primary aligned split is `60/20/20` with same-`C` beta/lambda/gamma selection | The skill explicitly accepts same-sample structural tuning when empirical calibration is assessed on untouched held-out rows across seeds. The optional `60/10/10/20` protocol measures disjoint-tuning sensitivity; it is not required to support the primary scientific claim. |
| Direct integer finite-sample rank remains the default | The original ordered-sequence calculation below proves the NumPy probability-level off-by-one and `k=n+1` failure. Direct indexing is exact common score-policy semantics; it does not create a requirement for `V`. |
| Bootstrap count is manifest-controlled | The roadmap says to freeze B after stability/resource pilots at `.hermes/plans/2026-07-11_154856-pcs-clear-benchmark-roadmap.md:260-268`. Existing project evidence reports that PCS source uses `B=1000`, while lower B changed Airfoil behavior: `B=100` coverage `0.932226`, `B=300` `0.928571`, and `B=1000` `0.922259` in `notes/pcsuq-plus/hermes-active-handoff.md:93-103`. This establishes material B sensitivity, not a universal best value. |
| Aleatoric and studentized learners are manifest policies | The official CLEAR source exposes dataset/model mappings among QRF/QXGB/GAM, as recorded below; the first audit ran no cross-dataset experiment establishing one universal QXGB configuration. The studentized scale is a defining method-specific component, so shared center/residual arrays do not imply that cloning the center learner is optimal. |
| Current OOB CLEAR is relabeled, while paired-pipeline is only a candidate | The perturbation diagnostic below proves indirect dependence but does not estimate its calibration bias. The paired alternative has in-sample pipeline-local residuals, which may be under-dispersed. The skill therefore requires a bounded empirical comparison before primary selection. |
| Gamma policy remains explicit and unresolved for scientific freeze | Current/source evidence proves different floors/caps. The score migration retained intended PCS non-shrink behavior, while additive gamma is dimensionful; therefore paper PCS, unconstrained aligned, and geometric nonshrink policies must remain distinct until bounded comparison and PI choice. |
| Cache gates are separated | Shared artifact/interface correctness gates generic cache design. Performance choices for B/learners/gamma gate scientific manifests, and the unresolved OOB decision gates only the final native-OOB schema and native runs. |

No new production code, test, wrapper, benchmark code, or benchmark result was produced to make these corrections.

## Repository state observed before writing

Exact command:

```bash
git status --short --branch
```

Relevant output:

```text
## pcsuq-plus-experiments...origin/main
 M AGENTS.md
 M clear.py
 M methods.py
 M plot.py
 M regression.py
 M simple_example.py
 M simple_example_p1.png
 M simple_example_p2.png
 M simple_example_p3.png
 M simple_example_p4.png
 M simulate.py
?? .hermes/
?? __pycache__/
?? figs/simple_example/
?? notes/
?? test_unified_uq.py
?? unified_uq.py
```

The existing dirty tree was treated as authoritative.

## Files and exact lines inspected

### Required repository instructions and implementation

| File | Lines inspected | Evidence used |
|---|---|---|
| `AGENTS.md` | 1-105 (complete) | Project commands, architecture, and repository-specific constraints |
| `unified_uq.py` | 1-1722 (complete, in bounded chunks) | All formulas, factories, training, split/OOB flows, grids, scores, calibration, and prediction |
| `regression.py` | 1-74 (complete) | PCS compatibility factory defaults and forwarded arguments |
| `clear.py` | 1-90 (complete) | CLEAR/CLEAR+ factory selection and defaults |
| `methods.py` | 1-242 (complete) | Every current wrapper and registry entry |
| `linregmulti.py` | 1-67 (complete) | `run_linreg` model/radius/gamma behavior |
| `test_unified_uq.py` | 1-846 (complete, in bounded chunks) | Current identities, goldens, score reference, OOB assertions, wrapper tests, and missing tests |

### Key current-code locations

| Claim | Current-code evidence |
|---|---|
| Default lambda grid has 4,011 candidates | `unified_uq.py:28-30` |
| CLEAR epistemic aggregation uses median plus `higher` lower/upper | `unified_uq.py:44-49`, `1080-1085` |
| Current conformal helper removes NaN, clips level at one, and calls NumPy `higher` | `unified_uq.py:87-95` |
| Required-side zero/nonpositive radii produce `+inf` | `unified_uq.py:98-129` |
| Adaptive beta range uses a probability passed to NumPy `higher`, plus two linear 0.9 quantiles | `unified_uq.py:141-173` |
| PCS raw ensemble lower/upper quantiles use NumPy defaults | `unified_uq.py:189-200`, `824-844` |
| PCS gamma score policy has a floor; legacy policy has floor/cap/tolerance | `unified_uq.py:1162-1195` |
| PCS+ selection key is `(pinball,width,beta)` | `unified_uq.py:1248-1317` |
| Additive calibration is empirical-coverage binary search bounded by calibration response range | `unified_uq.py:1320-1346` |
| CLEAR combines `a + lambda*e + beta` | `unified_uq.py:1142-1160` |
| CLEAR candidate gamma uses current helper and selection key contains pinball only | `unified_uq.py:1397-1446` |
| CLEAR split/OOB mode dispatch and exact-pool check | `unified_uq.py:1505-1574` |
| Final bounds and test-time component path | `unified_uq.py:1594-1698` |
| PCS mutates global RNG and uses `seed+b` bootstrap draws | `unified_uq.py:789-821` |
| CLEAR uses `default_rng` and independent epistemic/aleatoric draws | `unified_uq.py:856-917` |
| Split CLEAR residual uses full-ensemble training center | `unified_uq.py:881-897` |
| OOB CLEAR residual uses OOB center, then independently bootstraps its label/feature table | `unified_uq.py:881-925` |
| OOB epistemic prediction masks direct in-bag fits | `unified_uq.py:1018-1037` |
| OOB aleatoric prediction masks direct in-bag outer fits | `unified_uq.py:1039-1073` |
| Test prediction uses all CLEAR fits | `unified_uq.py:1080-1114`, `1688-1698` |
| Current OOB test verifies direct masks and exact stored labels/features, not indirect independence | `test_unified_uq.py:484-621` |
| Current zero-count failure | `unified_uq.py:1005-1016`; `test_unified_uq.py:623-638` |
| Current beta-zero and zero-aleatoric identities | `test_unified_uq.py:272-286`, `365-371`, `640-659`, `766-788` |

### Required plans and prior reports

These files were read completely:

- `/root/.hermes/skills/research/prediction-interval-method-development/SKILL.md:1-75`
- `/root/.hermes/skills/research/prediction-interval-method-development/references/pcs-clear-compositional-calibration.md:1-90`
- `.hermes/plans/2026-07-11_154856-pcs-clear-benchmark-roadmap.md:1-274`
- `notes/unified-uq/benchmark-comparability-goal.md:1-52`
- `notes/unified-uq/oob-clear-implementation-brief.md:1-44`
- `notes/unified-uq/oob-clear-report.md:1-308`
- `notes/unified-uq/refactor-report.md:1-240`
- `notes/unified-uq/score-quantile-report.md:1-208`
- `notes/unified-uq/final-cleanup-report.md:1-246`

Material contrasts found:

- The roadmap requires shared center/epistemic artifacts and separate aligned/native/paper tracks at `.hermes/plans/2026-07-11_154856-pcs-clear-benchmark-roadmap.md:13-39`.
- The roadmap's earlier Phase 0 exit language says “no residual leakage” at lines 43-60, but it does not analyze indirect two-stage dependence.
- The comparability goal requires the same center, bootstrap indices, rank, non-shrink policy, and metrics at `notes/unified-uq/benchmark-comparability-goal.md:9-20`.
- The OOB implementation brief explicitly prohibited nested per-epistemic aleatoric refitting at `notes/unified-uq/oob-clear-implementation-brief.md:9-20`.
- The OOB report accurately documents direct masks and OOB residual labels at `notes/unified-uq/oob-clear-report.md:16-46`, but its “prevents residual leakage” conclusion at lines 5-9 is too strong under the indirect-dependence audit.
- The score report documents the probability-level/NumPy `higher` convention at `notes/unified-uq/score-quantile-report.md:24-50`; the all-`n,alpha` rank derivation below shows that convention is not the requested integer order statistic.
- The final cleanup report explicitly says additive/studentized preset redesign was skipped at `notes/unified-uq/final-cleanup-report.md:227-232`.

### Original PCS source

| File | Lines inspected | Evidence used |
|---|---|---|
| `/root/repos/PCS_UQ/src/PCS/regression/pcs_uq.py` | 1-338 (complete) | Split PCS selection, bootstrap RNG, NumPy default ensemble quantiles, binary gamma |
| `/root/repos/PCS_UQ/src/PCS/regression/pcs_oob.py` | 1-216 (complete) | OOB masks, global RNG draws, OOB/full test aggregation |
| `/root/repos/PCS_UQ/src/conformal_methods/regression/split_conformal.py` | 1-101 (complete) | Absolute residual and direct sorted rank |
| `/root/repos/PCS_UQ/src/conformal_methods/regression/studentized_conformal.py` | 1-73 (complete) | In-sample scale target, normalized residual, direct sorted rank |
| `/root/repos/PCS_UQ/experiments/configs/regression_consts.py` | 1-75 (complete) | Candidate model pool and hyperparameters |
| `/root/repos/PCS_UQ/experiments/configs/regression_configs.py` | 1-69 (complete) | Baseline learner choices, split sizes, PCS `B=1000` |
| `/root/repos/PCS_UQ/experiments/scripts/run_regression_exp.py` | 1-259 | External split, 5,000-row training cap, metrics, aggregation, seed handling |

Specific source facts:

- PCS split source uses an internal prediction-check split and then bootstraps the training portion: `pcs_uq.py:48-71`.
- PCS source `resample(..., random_state=seed+i)` and default NumPy quantiles: `pcs_uq.py:124-178`, `184-215`.
- PCS source multiplicative gamma is binary-searched over `[1,1000]`: `pcs_uq.py:217-251`.
- Source additive conformal selects `sorted(abs residual)[ceil((n+1)(1-alpha))-1]`: `split_conformal.py:61-69`.
- Source studentized conformal fits its scale to in-sample absolute training residuals and uses the same direct rank: `studentized_conformal.py:37-55`.
- Source paper experiment configuration uses `B=1000`: `regression_configs.py:50-58`.

### Official CLEAR source

| File | Lines inspected | Evidence used |
|---|---|---|
| `/root/repos/clear-official/src/clear/clear.py` | 1-1045 (complete, in chunks) | Model factories, aleatoric/epistemic fitting, residual flow, gamma/lambda calibration, prediction |
| `/root/repos/clear-official/src/clear/utils.py` | 411-470 | Official epistemic median and `higher` quantiles |
| `/root/repos/clear-official/src/pcs/train_pcs_quantile.py` | 1-362 | Standard/conformalized splits, QRF/QXGB/GAM candidates, PCS pickle fields |
| `/root/repos/clear-official/src/experiments/benchmark_real_data.py` | 140-460, 470-760, 870-1160, 1219-1410 | Source pickle consumption, residual aleatoric flow, validation/calibration reuse/separation, metrics |

Specific source facts:

- Official CLEAR's default lambda grid is at `clear.py:90-98`.
- Official aleatoric outer bootstrap reseeds by `random_state+bootstrap_idx`, augments residual features with center predictions, and fits three quantile models on the same rows: `clear.py:234-292`.
- Residual labels are `y-median_preds`: `clear.py:294-342`.
- Residual prediction augments features and adds the center back: `clear.py:426-552`.
- Combined deviations, epsilon-protected scores, finite-sample level, `higher` gamma, and pinball lambda selection are at `clear.py:583-614`, `631-831`.
- Official epistemic bootstrap fitting and full test aggregation are at `clear.py:857-941`.
- Final source bounds are at `clear.py:943-1044`.
- Official real-data CLEAR consumes raw PCS components, fits aleatoric models on training rows, calibrates on validation, and predicts from external PCS+aleatoric components: `benchmark_real_data.py:223-330`.
- Standard versus conformalized source calibration is shown at `benchmark_real_data.py:528-580`, `1294-1409`.

### Paper LaTeX references

The source manifests were read at:

- `/root/.hermes/user-files/pcsuq-clear-reference-tex/reference_tex/pcsuq/00README.json:1-33`
- `/root/.hermes/user-files/pcsuq-clear-reference-tex/reference_tex/clear/00README.json:1-149`

Material paper lines:

| Paper claim | TeX evidence |
|---|---|
| PCS prediction-check, full-pool bootstraps, OOB sets, multiplicative interval and empirical coverage | `pcsuq/sections/PCS_regression.tex:23-59` |
| PCS `k=1`, `B=1000` | `pcsuq/sections/PCS_regression.tex:107-121` |
| PCS 80/20 external split; conformal methods evenly split the 80% pool | `pcsuq/sections/regression_results.tex:9-19` |
| PCS baseline learner pool, bagged ensemble, alpha, response-range normalization, ten splits | `pcsuq/sections/regression_results.tex:53-71` |
| PCS reported split-XGBoost and studentized-bagged baselines are globally oracle-selected | `pcsuq/sections/regression_results.tex:78-86` |
| PCS 75/25 conformal sensitivity | `pcsuq/appendix/regression_results.tex:154-166` |
| CLEAR center/epistemic construction | `clear/main.tex:177-192` |
| CLEAR residual quantile and median bagging definition | `clear/main.tex:194-200` |
| CLEAR asymmetric interval and lambda interpretation | `clear/main.tex:202-222` |
| CLEAR algorithm uses train, validation, calibration with `D_cal=D_val`, exact requested count, and pinball lambda tuning | `clear/main.tex:224-264` |
| CLEAR notes small-calibration overfitting risk | `clear/main.tex:418-425` |

### Existing benchmark harnesses

Inspected current PCS harnesses:

- `notes/pcsuq-plus/oob_paper_repro.py`: split/model-selection/training/metric functions and configuration, especially lines 150-180, 186-255, 281-402, 880-995.
- `notes/pcsuq-plus/pcs_oob_exact_harness.py`: split/model-selection/RNG/original-local comparison, especially lines 97-170, 183-302, 314-345, 390-442, 447-661.
- `notes/pcsuq-plus/table_s2_reproduction/reproduce_pcs_oob_table_s2.py`: source candidate pool, split, original/local paths, especially lines 83-176, 206-309, 347-449.

Inspected current CLEAR harness material:

- `notes/clear-plus/clear_plus_benchmark.py`: split, source bridge, metrics, candidate selection, all method runners, grids/defaults, and configuration, especially lines 228-256, 298-323, 636-721, 833-1058, 1214-1395, 1493-1783, 2108-2209.
- `notes/clear-plus/source_audit_requirements.md:1-63` (complete).
- `notes/clear-plus/round3_source_audit_report.md:1-227` (complete).

Harness evidence used in the audit:

- `split_clear_paper` is 60/20/20 after optional train-val truncation: `clear_plus_benchmark.py:228-256`.
- Metric helpers filter to finite rows: `clear_plus_benchmark.py:686-721`; `pcs_oob_exact_harness.py:314-345`; `oob_paper_repro.py:150-180`.
- Local PCS candidate selection and top-R2 behavior: `clear_plus_benchmark.py:833-950`.
- Local PCS split/OOB paths: `clear_plus_benchmark.py:962-1058`.
- Additive baseline defaults to fixed XGBoost and uses the PCS additive compatibility mode: `clear_plus_benchmark.py:1214-1272`.
- Local CLEAR can map the selected PCS model family but still refits its own epistemic collection: `clear_plus_benchmark.py:1292-1395`.
- Harness defaults use 100 PCS and 100 CLEAR bootstraps, but `methods.py` wrappers use 100 and 50: `clear_plus_benchmark.py:2123-2129`, `2179-2195`; `methods.py:21-40`, `101-137`.
- Explicit paper-parity harness callers set `gamma_policy="legacy_binary"`: `oob_paper_repro.py:388-402`; `pcs_oob_exact_harness.py:425-442`; `reproduce_pcs_oob_table_s2.py:269-301`.

## Actual wrapper evidence

The complete wrapper matrix in the audit is sourced from:

- PCS, PCS+, additive, studentized, and studentized-linear: `methods.py:21-78`.
- Two-group Gaussian simple interval: `methods.py:81-91`.
- classical linear-regression interval: `methods.py:94-98` and `linregmulti.py:5-67`.
- CLEAR/CLEAR+ split: `methods.py:101-137`.
- CLEAR/CLEAR+ OOB pool concatenation: `methods.py:140-210`.
- custom CQR and its probability-level NumPy `higher` call: `methods.py:213-225`.
- registry names and alias: `methods.py:228-242`.
- model-factory details and intercept defaults: `unified_uq.py:648-767`.

## Bounded order-statistic calculation

The first requested environment command was:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  conda run -n pcsuq python - <<'PY'
# bounded rank calculation
PY
```

Output:

```text
/bin/bash: line 1: conda: command not found
```

The exact fallback command was:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv-pcsuq-oob/bin/python - <<'PY'
import math
import numpy as np
from unified_uq import _conformal_quantile

print('numpy', np.__version__)
for n, alpha in [(2,0.5),(3,0.5),(4,0.4),(5,0.5),(9,0.2),(10,0.2),
                 (16,0.2),(19,0.1),(20,0.1),(99,0.1),(100,0.1)]:
    scores=np.arange(1,n+1,dtype=float)
    intended=min(math.ceil((n+1)*(1-alpha)),n)
    level=min((1-alpha)*(1+1/n),1.0)
    np_rank=int(np.quantile(scores,level,method='higher'))
    print({'n':n,'alpha':alpha,'level':level,'intended_rank':intended,
           'actual_rank':np_rank,'delta':np_rank-intended})

for alpha in (0.01,0.05,0.1,0.2,0.5):
    diffs=[]
    for n in range(1,201):
        intended=min(math.ceil((n+1)*(1-alpha)),n)
        actual=int(_conformal_quantile(np.arange(1,n+1,dtype=float),alpha))
        if actual != intended:
            diffs.append((n,intended,actual))
    print({'alpha':alpha,'mismatch_count_n_1_200':len(diffs),
           'first_10':diffs[:10]})
PY
```

Output:

```text
numpy 2.4.6
{'n': 2, 'alpha': 0.5, 'level': 0.75, 'intended_rank': 2, 'actual_rank': 2, 'delta': 0}
{'n': 3, 'alpha': 0.5, 'level': 0.6666666666666666, 'intended_rank': 2, 'actual_rank': 3, 'delta': 1}
{'n': 4, 'alpha': 0.4, 'level': 0.75, 'intended_rank': 3, 'actual_rank': 4, 'delta': 1}
{'n': 5, 'alpha': 0.5, 'level': 0.6, 'intended_rank': 3, 'actual_rank': 4, 'delta': 1}
{'n': 9, 'alpha': 0.2, 'level': 0.888888888888889, 'intended_rank': 8, 'actual_rank': 9, 'delta': 1}
{'n': 10, 'alpha': 0.2, 'level': 0.8800000000000001, 'intended_rank': 9, 'actual_rank': 9, 'delta': 0}
{'n': 16, 'alpha': 0.2, 'level': 0.8500000000000001, 'intended_rank': 14, 'actual_rank': 14, 'delta': 0}
{'n': 19, 'alpha': 0.1, 'level': 0.9473684210526315, 'intended_rank': 18, 'actual_rank': 19, 'delta': 1}
{'n': 20, 'alpha': 0.1, 'level': 0.9450000000000001, 'intended_rank': 19, 'actual_rank': 19, 'delta': 0}
{'n': 99, 'alpha': 0.1, 'level': 0.9090909090909092, 'intended_rank': 90, 'actual_rank': 91, 'delta': 1}
{'n': 100, 'alpha': 0.1, 'level': 0.909, 'intended_rank': 91, 'actual_rank': 91, 'delta': 0}
{'alpha': 0.01, 'mismatch_count_n_1_200': 1, 'first_10': [(199, 198, 199)]}
{'alpha': 0.05, 'mismatch_count_n_1_200': 9, 'first_10': [(39, 38, 39), (59, 57, 58), (79, 76, 77), (99, 95, 96), (119, 114, 115), (139, 133, 134), (159, 152, 153), (179, 171, 172), (199, 190, 191)]}
{'alpha': 0.1, 'mismatch_count_n_1_200': 19, 'first_10': [(19, 18, 19), (29, 27, 28), (39, 36, 37), (49, 45, 46), (59, 54, 55), (69, 63, 64), (79, 72, 73), (89, 81, 82), (99, 90, 91), (109, 99, 100)]}
{'alpha': 0.2, 'mismatch_count_n_1_200': 39, 'first_10': [(9, 8, 9), (14, 12, 13), (19, 16, 17), (24, 20, 21), (29, 24, 25), (34, 28, 29), (39, 32, 33), (44, 36, 37), (49, 40, 41), (54, 44, 45)]}
{'alpha': 0.5, 'mismatch_count_n_1_200': 99, 'first_10': [(3, 2, 3), (5, 3, 4), (7, 4, 5), (9, 5, 6), (11, 6, 7), (13, 7, 8), (15, 8, 9), (17, 9, 10), (19, 10, 11), (21, 11, 12)]}
```

The enumeration above capped the “intended” rank at `n` only to isolate the interior off-by-one behavior. The low-alpha guarantee case was checked separately with the correct `+inf` convention.

Exact command:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv-pcsuq-oob/bin/python - <<'PY'
import math
import numpy as np
from unified_uq import _conformal_quantile
for n, alpha in [(9,0.05),(9,0.1),(19,0.01),(19,0.05),(3,0.2)]:
    t=(n+1)*(1-alpha)
    k=math.ceil(t)
    intended='+inf' if k>n else k
    actual=_conformal_quantile(np.arange(1,n+1,dtype=float),alpha)
    print({'n':n,'alpha':alpha,'t':t,'intended':intended,
           'actual_value':actual})
PY
```

Output:

```text
{'n': 9, 'alpha': 0.05, 't': 9.5, 'intended': '+inf', 'actual_value': 9.0}
{'n': 9, 'alpha': 0.1, 't': 9.0, 'intended': 9, 'actual_value': 9.0}
{'n': 19, 'alpha': 0.01, 't': 19.8, 'intended': '+inf', 'actual_value': 19.0}
{'n': 19, 'alpha': 0.05, 't': 19.0, 'intended': 19, 'actual_value': 19.0}
{'n': 3, 'alpha': 0.2, 't': 3.2, 'intended': '+inf', 'actual_value': 3.0}
```

No stochastic model benchmark was run for this finding; it follows directly from NumPy's installed behavior on ordered sequences.

## Bounded indirect-dependence diagnostic

Purpose: determine whether changing only `y_i` can change second-stage training labels/features in an aleatoric outer replicate whose direct bootstrap rows exclude `i`.

Exact command:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  .venv-pcsuq-oob/bin/python - <<'PY'
import numpy as np
from test_unified_uq import RecordingQuantileLinear, clear_fixture
from unified_uq import RegressionUQ

X, y = clear_fixture()
X, y = X[:24], y[:24]

def fit(target):
    m = RegressionUQ(method='clear', alpha=0.2, n_bootstraps=30,
        model='linear', random_state=73, n_jobs=1,
        lambda_grid=[0.0, 1.0], calibration_mode='oob')
    m._make_al_model = lambda q, seed: RecordingQuantileLinear(q)
    m.train(X, target)
    return m

base = fit(y)
perturbed_y = y.copy(); perturbed_y[0] += 10.0
perturbed = fit(perturbed_y)
assert all(np.array_equal(a,b) for a,b in
           zip(base.aleatoric_bootstrap_indices_,
               perturbed.aleatoric_bootstrap_indices_))
rows=[]
for b, idx in enumerate(base.aleatoric_bootstrap_indices_):
    if 0 not in idx:
        dy = (perturbed.al_median_models_[b].y_fit_
              - base.al_median_models_[b].y_fit_)
        dx = (perturbed.al_median_models_[b].X_fit_[:, -1]
              - base.al_median_models_[b].X_fit_[:, -1])
        rows.append((b, len(idx), int(np.count_nonzero(np.abs(dy)>1e-12)),
                     float(np.max(np.abs(dy))),
                     int(np.count_nonzero(np.abs(dx)>1e-12)),
                     float(np.max(np.abs(dx)))))
print('aleatoric_replicates_excluding_i', len(rows))
print('first_excluding_replicate', rows[0])
print('all_excluding_replicates_with_changed_labels',
      sum(r[2] > 0 for r in rows), 'of', len(rows))
print('all_excluding_replicates_with_changed_center_features',
      sum(r[4] > 0 for r in rows), 'of', len(rows))
PY
```

Output:

```text
aleatoric_replicates_excluding_i 6
first_excluding_replicate (0, 24, 24, 2.7151572726729416, 24, 2.7151572726729416)
all_excluding_replicates_with_changed_labels 6 of 6
all_excluding_replicates_with_changed_center_features 6 of 6
```

Interpretation supported by this diagnostic: direct exclusion of row 0 from an aleatoric bootstrap does not make that fitted second-stage model invariant to `y_0`. The calculation does **not** estimate typical leakage bias, test coverage impact, or asymptotic behavior; the audit makes no numerical claim about those quantities.

## Derivation checks independent of code comments

### Beta-zero identities

From the common radii:

```text
PCS+ beta=0:   e_side + 0 = e_side
CLEAR+ beta=0: a_side + lambda*e_side + 0 = a_side + lambda*e_side.
```

Current code tests exact equality at `test_unified_uq.py:272-286`, `365-371`, and `640-659`.

### Zero-aleatoric identity

With `a_left=a_right=0`, `lambda=1`, and `beta=0`, CLEAR radii equal PCS radii. Current fixed-component test is `test_unified_uq.py:766-788`.

### Additive/studentized identities

These follow algebraically from the common score definition:

- unit radii give absolute-residual scores and additive bounds;
- radii `s(x)` give normalized residuals and studentized bounds; and
- a constant positive `s_0` cancels between normalized-score quantile and final multiplication.

No current aligned-artifact test covers these identities; this absence is why they are acceptance requirements rather than reported current passes.

## Evidence limits and claim discipline

- No claim of exact paper parity is made for current `methods.py` wrappers.
- No claim that the indirect OOB dependence causes a particular coverage bias is made.
- No claim that `higher` is uniquely correct for ensemble component quantiles is made; it is selected as the proposed one-artifact convention and matches official CLEAR source.
- No claim that PCS-UQ+ or CLEAR+ appears in the cited source papers is made; they are explicitly treated as local extensions.
- No claim that `B=100`, `B=1000`, or any other bootstrap count is universally optimal is made; the manifest value must follow a predeclared sensitivity/resource decision.
- No claim that one QXGB configuration is universally best for CLEAR aleatoric learning, or that the selected center family is automatically best for studentized scale learning, is made.
- No claim that the paired-bootstrap CLEAR candidate should replace the approximate-OOB method before the bounded empirical comparison is made.
- No elementary split-conformal guarantee is claimed for adaptively selected same-`C` lambda/beta policies in primary `aligned_split_v1`.
- No real-data or heavy benchmark result was generated in this round.

## Validation record

The repository-local scientific environment did not contain PyYAML:

```text
ModuleNotFoundError: No module named 'yaml'
```

No dependency was installed. The Hermes system Python already provided a YAML parser and was used only to parse the document.

Exact YAML/internal-contract command:

```bash
python - <<'PY'
from pathlib import Path
import yaml
from yaml.nodes import MappingNode, SequenceNode
p = Path('notes/unified-uq/method-contract.yaml')
text = p.read_text(encoding='utf-8')

def reject_duplicate_keys(node):
    if isinstance(node, MappingNode):
        keys = [k.value for k, _ in node.value]
        assert len(keys) == len(set(keys))
        for key, value in node.value:
            reject_duplicate_keys(key); reject_duplicate_keys(value)
    elif isinstance(node, SequenceNode):
        for value in node.value:
            reject_duplicate_keys(value)

reject_duplicate_keys(yaml.compose(text))
data = yaml.safe_load(text)
assert data['schema']['version'] == '1.1.0-draft'
assert len(data['method_policies']) == 6
primary = data['aligned_split_defaults']
assert primary['row_proportions'] == {
    'train': 0.60,
    'calibration_and_structural_tuning': 0.20,
    'test': 0.20,
}
assert sum(primary['row_proportions'].values()) == 1.0
assert primary['tune_rows_present'] is False
assert primary['structural_tuning_and_gamma_share_calibration_rows'] is True
sensitivity = data['aligned_split_disjoint_tune_sensitivity_defaults']
assert sum(sensitivity['row_proportions'].values()) == 1.0
assert sensitivity['mandatory'] is False
assert 'tune_row_ids' not in data['shared_artifact']['identity_and_data']['required']
assert data['shared_artifact']['aleatoric']['learner_policy']['universal_qxgb_config_committed'] is False
assert data['shared_artifact']['studentized_scale']['learner_policy']['cloning_selected_center_is_automatically_preferred'] is False
assert data['oob_validity']['paired_pipeline_candidate']['committed_as_primary'] is False
assert data['oob_validity']['comparison_before_primary_freeze']['blocks_generic_aligned_cache_design'] is False
assert len({b['id'] for b in data['unresolved_blockers']}) == len(data['unresolved_blockers'])
for track in data['protocol_tracks'].values():
    if 'contract' in track:
        assert track['contract'] in data
for gate in data['cache_gate'].values():
    assert gate['current_gate'] == 'closed'
print('yaml_parse_unique_keys_internal_contracts: ok')
print('schema_version:', data['schema']['version'])
print('method_policy_count:', len(data['method_policies']))
print('protocol_track_count:', len(data['protocol_tracks']))
print('unresolved_blocker_count:', len(data['unresolved_blockers']))
print('cache_gates:', ','.join(data['cache_gate']))
PY
```

Output and exit status:

```text
yaml_parse_unique_keys_internal_contracts: ok
schema_version: 1.1.0-draft
method_policy_count: 6
protocol_track_count: 7
unresolved_blocker_count: 9
cache_gates: generic_aligned_cache_design,final_native_oob_cache_schema,scientific_runs
exit 0
```

Exact scoped whitespace commands:

```bash
git diff --no-index --check /dev/null notes/unified-uq/mathematical-comparability-audit.md
git diff --no-index --check /dev/null notes/unified-uq/method-contract.yaml
git diff --no-index --check /dev/null notes/unified-uq/comparability-audit-evidence.md
```

Each produced no diagnostic output. Each exited `1`, the expected `--no-index` content-difference status for a new file; exit `2` or output would have indicated a check error. An earlier pass found Markdown hard-break trailing spaces in the two reports; those were removed before this final clean pass.

Exact scoped status command:

```bash
git status --short -- \
  notes/unified-uq/mathematical-comparability-audit.md \
  notes/unified-uq/method-contract.yaml \
  notes/unified-uq/comparability-audit-evidence.md
```

Output:

```text
?? notes/unified-uq/comparability-audit-evidence.md
?? notes/unified-uq/mathematical-comparability-audit.md
?? notes/unified-uq/method-contract.yaml
```

Thus the deliverables remain three new untracked files, consistent with the dirty-worktree constraint and the prohibition on commits.
