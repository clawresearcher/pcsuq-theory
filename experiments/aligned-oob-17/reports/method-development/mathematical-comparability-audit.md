# Mathematical comparability audit for unified regression UQ

Date: 2026-07-11
Scope: analysis and contract design only; no production or benchmark implementation
Decision status: generic aligned-cache design is gated on shared interfaces and identities; scientific runs and the final native-OOB schema have additional policy gates

## PI-priority correction (2026-07-11)

This revision preserves the first audit's verified factual diagnosis while correcting the protocol decisions that followed from it. The governing scientific priority is held-out empirical calibration and efficiency across paired seeds and datasets, not obtaining the cleanest elementary conformal theorem. In particular, the primary aligned protocol does **not** introduce a mandatory tune split solely to separate structural selection from score calibration.

The corrected primary `aligned_split_v1` uses `T/C/E = 60/20/20`. Lambda, beta, and their candidate-specific gamma values may be selected on the same held-out `C` rows; `E` remains untouched and paired for empirical assessment. The separately labeled `aligned_split_disjoint_tune_sensitivity_v1` may use `T/V/C/E = 60/10/10/20` to measure the effect of disjoint tuning, but it is neither primary nor mandatory. Because CLEAR/CLEAR+ and the plus policies adapt structure on `C`, the primary protocol does not claim the elementary split-conformal theorem for those adaptively selected intervals.

The revision also changes premature implementation commitments into manifest policies or bounded decisions: bootstrap counts and component learners are predeclared rather than universally fixed; unconstrained gamma calibration is the primary aligned candidate rather than an unquestioned final choice; and strict paired-bootstrap OOB CLEAR is an alternative to compare empirically with the honestly labeled current approximate-OOB method, not an automatic replacement. Exact direct-rank semantics remain required because they define the selected score policy deterministically and remove an incidental NumPy error; that requirement does not imply an extra data split.

## Executive verdict

The six requested methods are **not currently comparable** in the sense that paired result differences can be attributed only to their defining interval constructions. The shared `RegressionUQ` bound equation is useful, and several fixed-component identities are already tested, but the current `methods.py` wrappers do not share a fitted center, epistemic ensemble, bootstrap draws, residual target, rank implementation, non-shrink rule, or tuning protocol.

The most severe findings are:

1. `_conformal_quantile` does not implement the intended finite-sample order statistic for every `n, alpha`. With NumPy `method="higher"`, its probability-level formula sometimes selects the next more conservative order statistic. When the conformal rank is `n + 1`, it selects the largest finite score instead of `+inf`, which loses the usual finite-sample guarantee.
2. `run_conformal` is not exact additive split conformal. It uses a bounded empirical-coverage binary search, corresponding approximately to the `ceil(n(1-alpha))` residual rather than `ceil((n+1)(1-alpha))`, and it can return its response-range upper bound even if the requested coverage is unattainable within that bound.
3. PCS and CLEAR do not consume one epistemic artifact. PCS uses `B=100`, global `RandomState`-style draws, OLS without an intercept, and linearly interpolated ensemble quantiles. CLEAR uses `B=50`, `default_rng`, a degree-one polynomial pipeline with redundant intercept columns in the two-group design, and `higher` ensemble quantiles. Additive and studentized wrappers use a single OLS fit rather than the bootstrap-median center.
4. PCS applies `gamma_min=1`; CLEAR has no gamma floor; additive starts at zero; the studentized wrappers inherit the PCS floor. These are protocol choices, not defining differences between the six interval geometries.
5. Plus-method beta grids and tie rules differ. PCS+ derives its adaptive beta range from PCS radii and ranks by `(pinball, width, beta)`. CLEAR+ derives its range from aleatoric plus maximum-lambda epistemic radii and ranks by pinball only, with loop order acting as the tie-break. Lambda/beta and gamma are selected on the same calibration rows. That reuse is acceptable in corrected `aligned_split_v1`; the defect is the inconsistent grids/ties and the lack of an explicit protocol/theorem label.
6. The current OOB CLEAR construction is directly OOB at both prediction stages but is not a leave-one-observation-out two-stage pipeline. A response `y_i` can affect residual labels and center features used to fit an aleatoric model that later scores row `i`. It must be called **two-stage approximately OOB**, not fully OOB or fully cross-fitted.
7. Current benchmark metric helpers silently filter nonfinite intervals. Different methods can therefore be evaluated on different test rows.

The corrected primary design is:

- an **aligned split track** with immutable `train/calibration/test` rows in a `60/20/20` allocation;
- one shared center learner selected by train-only cross-validation;
- one manifest-frozen epistemic bootstrap count shared literally within each aligned job, with literal indices, models, and raw-prediction matrices;
- one shared OOB training center for all training residual targets;
- exact direct-integer order-statistic calibration semantics, including typed `+inf` when `k=n+1`;
- lambda/beta and gamma selection on the same held-out `C` rows, followed by empirical evaluation only on untouched `E` rows;
- an aligned unconstrained-gamma candidate with no finite cap, plus an explicit nonshrink sensitivity and a bounded PI decision before scientific benchmark freeze;
- failure, not row deletion, for missing or nonfinite core artifacts;
- a **native data-efficient track** whose CLEAR policy is selected only after a bounded comparison of approximate-OOB, paired-pipeline OOB, and optionally a small nested-cross-fit reference; and
- separate source-faithful paper-reproduction tracks that are never labeled aligned.

A generic versioned component cache may be designed after the exact-rank and explicit method interfaces exist and the shared-artifact identities, protocol labels, and nonfinite policy are executable. Final native-OOB cache schema and scientific benchmark runs remain blocked on their narrower policy decisions.

## Classification vocabulary

Every result-changing difference is classified as follows.

- `fundamental`: part of the scientific definition being compared. It remains different in the aligned track.
- `protocol`: a legitimate end-to-end data-use or historical-reproduction choice. It belongs in a separate track and must be labeled.
- `incidental`: an implementation or harness choice that is not the scientific contrast. It must be identical, eliminated, or made an explicit sensitivity factor before a head-to-head result is interpreted.

An implementation defect can be both scientifically important and `incidental`: the label means it must not remain as an uncontrolled method difference.

## Common notation

Let the immutable row sets be:

- `T`: component-training rows;
- `C`: calibration and structural-tuning rows; and
- `E`: test/evaluation rows.

Primary `aligned_split_v1` requires `T`, `C`, and `E` to be pairwise disjoint, with proportions `60/20/20`. The optional disjoint-tuning sensitivity additionally defines `V` and uses `T/V/C/E = 60/10/10/20`. The same preprocessing map `P_T`, fitted only on `T`, is applied to every set and every method.

For a row with covariates `x`, define:

- `c(x)`: the shared prediction center;
- `e_L(x), e_R(x) >= 0`: shared epistemic left/right radii;
- `a_L(x), a_R(x) >= 0`: CLEAR-specific aleatoric left/right radii, shared by CLEAR and CLEAR+;
- `s(x) >= 0`: the studentized conditional scale;
- `lambda >= 0`: the CLEAR epistemic weight;
- `beta >= 0`: an additive floor inside a multiplicatively scaled radius; and
- `gamma >= 0`: the final calibration multiplier.

For a policy `m`, write its pre-calibration radii as `h_L^m(x), h_R^m(x)`. Every requested method then has bounds

```text
L_m(x) = c(x) - gamma_m h_L^m(x)
U_m(x) = c(x) + gamma_m h_R^m(x).
```

### Shared epistemic component

Let `f_b`, `b=1,...,B`, be clones of the selected center learner fitted using the literal shared bootstrap index vectors `I_b`. For a non-training row, all `B` predictions are eligible. For training row `i`, the OOB set is `O_i = {b: i not in I_b}`.

The aligned artifact uses one declared ensemble-quantile convention for all methods:

```text
c(x)   = median_b f_b(x)
qL_e(x)= higher_quantile_b(alpha/2, f_b(x))
qU_e(x)= higher_quantile_b(1-alpha/2, f_b(x))
e_L(x) = max(c(x)-qL_e(x), 0)
e_R(x) = max(qU_e(x)-c(x), 0).
```

For training residual construction, the same formulas are evaluated only over `O_i`, producing `c_oob(x_i)`. The literal OOB mask and counts are part of the artifact. This choice removes the current PCS/CLEAR difference between NumPy's default linear ensemble quantiles and CLEAR's `higher` quantiles. It is an aligned-protocol convention, not a claim that `higher` is the only scientifically valid ensemble quantile.

### CLEAR aleatoric component

On `T`, define the one shared residual target

```text
r_i = y_i - c_oob(x_i).
```

CLEAR and CLEAR+ share the same bootstrapped lower/median/upper residual-quantile fits and their bootstrap indices. For each outer fit, quantile crossing is removed before aggregation. The current/official source aggregation is retained: aggregate lower, median, and upper predictions separately by median, then form nonnegative deviations. After adding `c(x)` back to residual predictions, this gives `a_L(x)` and `a_R(x)`. The final interval center remains `c(x)`, not the aleatoric median.

The aleatoric learner family, hyperparameters, outer-bootstrap count `B_al`, numeric-thread policy, and seed schedule are explicit fields in the protocol manifest and are shared literally by CLEAR and CLEAR+. There is no silent fallback. Candidate/source-faithful policies include the official CLEAR mappings among quantile random forest, quantile XGBoost, and GAM where supported; the current local quantile-regression/polynomial implementation may remain a clearly labeled diagnostic. A bounded synthetic and cheap real-data pilot, together with source rationale and resource evidence, determines the predeclared scientific policy. The first audit did not establish that one QXGB configuration is universally appropriate for all real datasets. Within each outer replicate, the three quantile models share the same bootstrap rows.

### Studentized scale component

The studentized scale learner has its own explicit manifest policy and is fitted on `T` to `abs(r_i)`. Its prediction is

```text
s(x) = abs(g(x)).
```

There is no silent epsilon, silent fallback, or undeclared positive floor. A positive residual with `s(x)=0` has score `+inf`. The fitted scale object and its raw predictions are stored. This is a method-specific component: its learner family and hyperparameters need not equal the center family and must be justified by a predeclared policy or bounded pilot. Its training rows, center residual target, preprocessing, and seed contract remain aligned with the shared artifact.

## Calibration scores and exact ranks

For any nonnegative asymmetric radii `h_L, h_R`, the smallest nonnegative scale covering calibration row `i` is

```text
             (c_i-y_i)/h_Li,  if y_i < c_i and h_Li > 0
S_i(h) =     (y_i-c_i)/h_Ri,  if y_i > c_i and h_Ri > 0
             0,               if y_i = c_i
             +inf,            if the required-side distance is positive
                               and its radius is nonpositive.
```

NaN in any required input is an artifact failure in the aligned contract. It is not removed before ranking.

For `n=|C|` scores sorted as `S_(1) <= ... <= S_(n)`, the intended split-conformal rank is

```text
k = ceil((n+1)(1-alpha)).
```

`alpha` must be stored as a canonical decimal string in the protocol manifest, and `k` must be computed with exact decimal/rational arithmetic and ceiling. Computing the rank from an unconstrained binary float can itself turn a mathematical integer into the next integer on boundary cases.

The exact policy is:

```text
gamma = S_(k), if k <= n
gamma = +inf,  if k = n+1.
```

The `+inf` case is the exact result of the selected finite-sample score policy when `alpha < 1/(n+1)`. A benchmark configuration encountering it must produce a typed `unattainable_alpha_for_calibration_size` result; it must not silently use the largest finite score. Direct indexing eliminates incidental NumPy off-by-one behavior and gives every method common deterministic calibration semantics. It does not by itself justify a mandatory tuning split, and after adaptive same-`C` structural selection it is not being used to claim an elementary split-conformal theorem.

An `empirical_rank_sensitivity` may separately use a predeclared empirical order statistic such as `ceil(n(1-alpha))`, but it must carry a distinct protocol label. The approved aligned default remains the finite-sample direct rank above.

### What current `_conformal_quantile` actually selects

Current code sets

```text
ell = min((1-alpha)(1+1/n), 1) = min((n+1)(1-alpha)/n, 1)
```

and calls `np.quantile(scores, ell, method="higher")`. For sorted values, NumPy `higher` uses zero-based index

```text
j = ceil(ell (n-1)),
```

so the one-based actual rank is

```text
r_current = ceil(ell (n-1)) + 1.
```

When `(n+1)(1-alpha) < n`, `r_current` is either the intended `k` or `k+1`; it is never smaller. Examples using scores `1,...,n` include:

| `n` | `alpha` | intended | current |
|---:|---:|---:|---:|
| 3 | 0.5 | 2nd | 3rd |
| 4 | 0.4 | 3rd | 4th |
| 9 | 0.2 | 8th | 9th |
| 19 | 0.1 | 18th | 19th |
| 99 | 0.1 | 90th | 91st |
| 10 | 0.2 | 9th | 9th |
| 100 | 0.1 | 91st | 91st |

For `alpha=0.1`, 19 of `n=1,...,200` differ; for `alpha=0.2`, 39 differ. At low alpha, the direction changes scientifically: `n=9, alpha=0.05` requires rank 10 and hence `+inf`, while current code returns the maximum finite score (9 in the diagnostic sequence).

This is an `incidental` calibration defect and a shared-interface blocker. Sharing the same defective helper across PCS and CLEAR does not make it acceptable, and additive calibration does not currently share it anyway. Correcting it implements the chosen score policy exactly; it is not a rationale for reducing `C` or introducing `V` in the primary protocol.

The same probability-level/`higher` misunderstanding also affects `_default_beta_grid` at its adjusted residual quantile. The aligned contract therefore uses direct integer order-statistic selection everywhere; it never emulates an order statistic by passing `k/n` to NumPy `higher`.

## Six methods in the common representation

### PCS-UQ

```text
h_L(x) = e_L(x)
h_R(x) = e_R(x)
S_i    = S_i(e_L,e_R)
[L,U]  = [c-gamma e_L, c+gamma e_R].
```

`lambda=1`, `beta=0`, and the aleatoric radii are zero. Under the primary aligned gamma candidate, gamma is the exact calibration order statistic with lower bound zero and no finite cap; the declared nonshrink and paper policies remain separately labeled. The epistemic bootstrap spread is fundamental.

### PCS-UQ+

```text
h_L(x;beta) = e_L(x) + beta
h_R(x;beta) = e_R(x) + beta
S_i(beta)   = S_i(h_L(beta),h_R(beta))
[L,U]       = [c-gamma(e_L+beta), c+gamma(e_R+beta)].
```

`lambda=1`. The presence and tuning of `beta` are fundamental; the candidate grid, tuning rows, objective, and tie rule are protocol and must be frozen.

### CLEAR

```text
h_L(x;lambda) = a_L(x) + lambda e_L(x)
h_R(x;lambda) = a_R(x) + lambda e_R(x)
S_i(lambda)   = S_i(h_L(lambda),h_R(lambda))
[L,U]         = [c-gamma(a_L+lambda e_L),
                 c+gamma(a_R+lambda e_R)].
```

`beta=0`. Residual quantile radii and adaptive `lambda` are fundamental. The center and epistemic component are literally the PCS artifact in the aligned track.

### CLEAR+

```text
h_L(x;lambda,beta) = a_L(x) + lambda e_L(x) + beta
h_R(x;lambda,beta) = a_R(x) + lambda e_R(x) + beta
S_i(lambda,beta)   = S_i(h_L(lambda,beta),h_R(lambda,beta))
[L,U]               = [c-gamma h_L, c+gamma h_R].
```

Both `lambda` and `beta` are structural parameters. CLEAR+ shares every fitted component with CLEAR; only the policy search differs.

### Additive split conformal

Set `h_L=h_R=1`. Then

```text
S_i = |y_i-c_i|
q   = S_(ceil((n+1)(1-alpha)))
[L,U] = [c-q, c+q].
```

Thus additive conformal is exactly the common scale-score representation with `gamma=q` and unit symmetric radii. It has no epistemic, aleatoric, lambda, or beta contribution to the radius. Its shared center can still be the bootstrap-median center.

### Studentized conformal

Set `h_L=h_R=s(x)`. Then

```text
S_i = |y_i-c_i| / s_i
q   = S_(ceil((n+1)(1-alpha)))
[L,U] = [c-q s(x), c+q s(x)].
```

A required positive residual with zero scale scores `+inf`. Studentized conformal differs fundamentally from additive conformal only through its conditional scale component; it does not require a different center, split, rank, gamma floor, or metric policy.

## Exact identities

The aligned contract must make these algebraic and bitwise identities executable:

1. `PCS-UQ+(beta=0) = PCS-UQ` for the same center, epistemic radii, gamma policy, and rows.
2. `CLEAR+(beta=0) = CLEAR` for the same lambda grid, components, gamma policy, and rows.
3. `CLEAR(a_L=a_R=0, lambda=1, beta=0) = PCS-UQ` for the same components and gamma policy.
4. Additive conformal is the common bound equation with unit radii.
5. Studentized conformal with `s(x)=1` is additive conformal.
6. Studentized conformal with a constant positive `s_0` gives the same final bounds as additive conformal: normalized scores divide by `s_0`, their selected quantile is `q_abs/s_0`, and multiplication by `s_0` cancels.

Current tests cover identities 1-3 for selected fitted/fixed cases. They do not cover aligned additive/studentized components or the exact rank edge cases.

## Actual `methods.py` wrapper audit

The table describes code as it exists, not comments or intended future behavior.

| Wrapper / registry name | Factory and estimator | Intercept / features | `B` and RNG | Fit and calibration rows | Center / test aggregation | Residual or scale learner | Gamma and tuning policy |
|---|---|---|---|---|---|---|---|
| `run_pcs` / `pcs` | `PCS_Regression(method=pcs)`; `LinearRegression(fit_intercept=False)` | Assumes an intercept is already a feature | Default `B=100`; calls global `np.random.seed(seed+b)` with seed 100 | Bootstrap fits on `X_train`; calibrates on `X_calib` | Median of bootstrap predictions; lower/upper use NumPy default linear `nanquantile`; all models at test | None; aleatoric radii zero | Score helper, `gamma=max(1,Q)`, no score cap; beta 0, lambda 1 |
| `run_pcs_plus` / `pcs-plus`, `pcsuq-plus` | Same OLS PCS factory with `multiplicative_plus` | Same | Same `B=100`, seed 100 | Same | Same | None | Adaptive 21-point beta grid derived from calibration residuals and PCS radii; per-beta gamma uses defective score rank and floor 1; selects `(pinball,width,beta)` |
| `run_conformal` / `conformal` | PCS compatibility mode; one `LinearRegression(fit_intercept=False)` | Assumes explicit intercept feature | `n_boot=None`; seed is irrelevant to fitting | One center fit on `X_train`; calibration on `X_calib` | Single-model prediction, so raw lower=center=upper | None | Additive binary coverage search on `[0, max(y_calib)-min(y_calib)]`; approximate `ceil(n(1-alpha))` rank, not exact conformal rank |
| `run_studentized` / `studentized` | PCS compatibility mode; one no-intercept OLS center | Scale pipeline adds degree-2 polynomial features with bias, followed by intercept-fitting OLS; redundant constants when input already has an intercept | `n_boot=None` | Center and scale fit on `X_train`; scale target is in-sample absolute center residual; gamma on `X_calib` | Single shared center; scale prediction clipped below at zero | Quadratic-polynomial OLS absolute-residual model | Multiplicative PCS score helper with off-rank behavior and `gamma_min=1`; not the source `StudentizedConformal` rank |
| `run_studentized_linear` / `studentized-linear` | Same center; `LinearRegression(fit_intercept=True)` scale | Center expects explicit intercept; scale also fits an intercept | `n_boot=None` | Same | Same | Linear absolute-residual model, predictions clipped at zero | Same defective score helper and floor 1 |
| `run_clear` / `clear` | `CLEAR_Regression(method=clear)`; `model='poly', degree=1` for both stages | Epistemic pipeline uses polynomial bias plus intercept-fitting OLS; aleatoric pipeline uses polynomial bias plus intercept-fitting `QuantileRegressor(alpha=1e-4)`; redundant constants in current two-group `X` | `B=50`; `default_rng(100)` alternates model seeds and independent bootstrap index draws | Epistemic and aleatoric fits on `X_train`; split calibration on `X_calib` | Epistemic center is median; epistemic bounds use `higher`; aleatoric components aggregate lower/median/upper fits by median; all models at test | Residual target uses **in-sample full-ensemble** center on training rows; feature `[X,c_train]` | 4,011 lambda values; beta 0; defective score helper, no gamma floor/cap; pinball-only selection, first loop candidate wins ties |
| `run_clear_plus` / `clear-plus` | Same fitted CLEAR components | Same | Same `B=50`, `default_rng(100)` | Same | Same | Same | Lambda x adaptive 21-point beta search; beta range depends on max-lambda CLEAR radii; pinball-only selection; no gamma floor |
| `run_clear_oob` / `clear-oob` | Same degree-one polynomial CLEAR | Same | Default wrapper `B=50`, `default_rng(100)` | Concatenates train+calibration into one non-test pool; calibrates on same pool with masked components | OOB center/components for pool; all fitted models at test | OOB center residual labels, but indirect dependence remains | Same CLEAR lambda/gamma policy; beta 0 |
| `run_clear_plus_oob` / `clear-plus-oob` | Same | Same | Same | Same combined pool | Same | Same approximate-OOB residual pipeline | Same lambda x beta search |
| `run_simple` / `simple` | Closed-form two-group normal interval | Group means/SDs read from column 1 | No bootstrap/RNG | Uses only training rows; ignores calibration rows | Group-specific mean; population SD (`ddof=0`) | Group SD | Gaussian `z_(1-alpha/2)`; no empirical calibration |
| `run_linreg` / `linreg` | `LinRegMultiplicative`; no-intercept OLS | Assumes explicit intercept; directly inverts `X'X` | None | Fits train, binary-search calibration on calib | OLS center; Gaussian hat-matrix epistemic standard error | Training RMSE | Legacy coverage binary search, gamma in `[1,1000]` |
| `run_cqr` / `cqr` | Custom L-BFGS-B linear quantile coefficients | No internally fitted intercept; depends on input columns | Deterministic optimizer | Lower/upper quantile fits on train; scores on calib | Separate lower/upper quantile predictions | Direct conditional quantiles | Uses the same probability-level plus NumPy `higher` pattern and can pass a level above one for small calibration sets |

The six-method benchmark must not use `simple`, `linreg`, `cqr`, or the second studentized variant as substitutes for the six declared policies. They remain separate methods or diagnostics.

### Major current incidental differences

- **Center learner:** PCS/additive/studentized use one no-intercept OLS specification; CLEAR uses a bootstrapped median of degree-one polynomial OLS fits. The original CLEAR real-data pipeline may instead use PCS quantile candidates such as QRF/QXGB, and the PCS paper uses a broad mean-model pool. These are not the six methods' defining radius differences.
- **Center prediction:** additive/studentized use a single fitted prediction while PCS/CLEAR use ensemble medians.
- **Bootstrap count and draws:** PCS defaults to 100 and CLEAR to 50; their RNG algorithms and draw sequences differ.
- **Ensemble quantiles:** PCS currently uses linear interpolation; CLEAR uses `higher`.
- **Intercept handling:** current synthetic wrappers use an explicit intercept column for no-intercept OLS, while CLEAR polynomial pipelines add bias and fit intercepts again.
- **Residual targets:** split CLEAR uses in-sample ensemble residuals; studentized uses in-sample single-model residuals.
- **Gamma policy:** floors, caps, rank implementations, and binary versus order-statistic calibration differ.
- **Structural tuning:** grids, objectives, tie-breaks, and reuse of the calibration set differ.
- **Metrics:** research harnesses filter invalid rows rather than require identical evaluation rows.

## Difference classification

| Quantity | Classification | Required treatment |
|---|---|---|
| PCS epistemic radii versus additive unit radii versus studentized scale versus CLEAR aleatoric+epistemic radii | `fundamental` | Remain method-specific |
| Presence of beta in plus methods | `fundamental` | Remain; beta-zero identities required |
| Adaptive lambda in CLEAR family | `fundamental` | Remain; grid/tuning protocol frozen |
| Residual quantile learner for CLEAR and conditional scale learner for studentized | `fundamental` | Remain method-specific, but exact factories/hyperparameters frozen |
| Split versus full-pool OOB data use | `protocol` | Separate tracks, never pooled as aligned rows |
| CLEAR standard `D_val=D_cal` versus conformalized separate validation/calibration | `protocol` | Separate source-reproduction tracks; aligned primary uses the same held-out `C` for structure and gamma, with disjoint `V/C` only as sensitivity |
| PCS legacy binary gamma, source RNG, B=1000, source candidate pool and oracle baseline choices | `protocol` | Paper reproduction only |
| CLEAR official PCS pickle/model-selection flow and source dependency versions | `protocol` | Paper reproduction only |
| Center model/predictions across six aligned methods | `incidental` | Must be literally shared |
| Epistemic bootstrap indices/models/raw predictions across PCS/CLEAR families | `incidental` | Must be literally shared |
| PCS/CLEAR `B`, RNG, ensemble quantile convention | `incidental` | One manifest value and one stored draw matrix |
| Intercept and preprocessing differences | `incidental` | One fitted preprocessor; reject redundant constant/intercept specifications |
| Current conformal-rank implementation | `incidental` defect | Replace with direct integer order statistic before benchmarking |
| Gamma lower/upper bounds | `protocol` requiring aligned choice | Compare the common unconstrained direct-rank candidate with declared nonshrink behavior; retain paper PCS floor/cap in reproduction |
| Current additive binary search | `incidental` defect | Replace with exact absolute-residual order statistic |
| Current studentized floor and single-center residual target | `incidental` | Use shared center/residual and exact rank; apply only an explicitly selected gamma policy |
| Beta range generation and tie rules | `incidental` | Same beta grid for both plus methods; one lexicographic tie rule |
| Lambda grid and loop-order ties | `incidental` except presence of lambda | Freeze exact sorted grid and explicit tie rule |
| Tuning structural parameters and gamma on the same rows | `protocol` | Primary aligned choice is same-`C` tuning with held-out `E` assessment; disjoint `V/C` is a labeled sensitivity |
| Missing/nonfinite row deletion | `incidental` defect | Fail the job; never compare different row subsets |
| Current OOB CLEAR indirect dependence | `protocol/validity limitation` | Relabel honestly, compare empirically with paired-pipeline and optional nested reference, then freeze native primary |

## Exact aligned split benchmark contract

### Data, split, preprocessing, and center selection

1. Hash the unmodified dataset, row order, feature schema, and response before splitting.
2. Generate and store paired `T/C/E` row indices. The primary real-data proportions are `60/20/20`; no silent cap or subsampling is allowed. Any planned cap is a separately named protocol and is applied by stored indices before method fitting. Optional `V` indices exist only in `aligned_split_disjoint_tune_sensitivity_v1`.
3. Fit one preprocessor on `T` only. The 17 numeric PCS datasets use the identity transform. Future categorical/missing-data transforms require a schema revision and an explicit train-only fitted `ColumnTransformer`.
4. Do not include a constant feature when the learner fits an intercept. If an input already contains a constant, the manifest must set `fit_intercept=false` and the condition is asserted.
5. Select the center learner once using fixed five-fold CV inside `T`, mean validation R2, the PCS mean-model candidate pool (OLS, Ridge, Lasso, ElasticNet, RF, ExtraTrees, AdaBoost, XGBoost, MLP), exact candidate hyperparameters, and manifest order as the final exact-tie rule. Failed candidates are recorded. Quantile learners/QRF are excluded from this center pool.
6. Fit the manifest-declared `B_ep` shared epistemic bootstrap models from an explicit `(B_ep, |T|)` index matrix generated by a named `SeedSequence` substream. Estimator seeds are separate explicit substreams. One literal `B_ep` is required within an aligned job, and consumers never reconstruct indices from a library-global RNG. `B_ep=100` is acceptable for cheap plumbing pilots. Scientific 17-dataset and TALENT manifests require a predeclared B-sensitivity/resource decision and may, and likely will, use `B_ep=1000` in light of PCS source behavior and observed B sensitivity.

### Literal shared artifact

The following must be byte-identical consumers' inputs, not independently recomputed approximations:

- dataset hash, row IDs, primary `T/C/E` indices, and preprocessor object/config hash; optional `V` indices are sensitivity-only;
- center candidate pool, CV folds, scores, failures, selected learner config, and selected name;
- manifest `B_ep`, epistemic bootstrap indices, OOB masks/counts, estimator seeds, fitted models, and raw prediction matrices for `T`, `C`, and `E`; `V` matrices are optional and protocol-conditioned;
- `c_oob(T)`, `c(C)`, `c(E)` and all epistemic lower/upper/radius arrays; `c(V)` and corresponding arrays are optional sensitivity artifacts;
- residual target `r(T)=y(T)-c_oob(T)` used by CLEAR and studentized scale fitting;
- manifest `B_al` and aleatoric learner policy, plus CLEAR/CLEAR+ aleatoric bootstrap indices, seeds, fitted models, raw quantile predictions, and aggregated radii;
- the explicit studentized scale-learner policy, fitted scale model, and raw scale predictions;
- additive calibration residuals;
- alpha, direct integer rank implementation/version, inclusive-bound convention, and all candidate grids;
- evaluation responses, subgroup labels, response-range normalization, and metric implementation version.

The artifact may contain method-specific optional components, but it contains no selected method-specific `lambda`, `beta`, or `gamma`. Those belong to lightweight policy-result records.

### Structural grids and tuning

Use the sorted lambda grid

```text
Lambda = linspace(0,0.09,10) union logspace(-1,2,4001).
```

PCS policies fix `lambda=1`; additive/studentized do not use lambda.

Construct one beta grid shared by PCS-UQ+ and CLEAR+ from the shared calibration residuals:

```text
b_max = empirical 0.9 higher order statistic of |y_i-c_i| on C,
Beta[j] = b_max (j/20)^2, j=0,...,20.
```

Here the empirical 0.9 `higher` order statistic is selected directly as rank `ceil(0.9|C|)`, capped at `|C|`; it is not a conformal rank. If `b_max=0`, the unique grid is `[0]`. The grid is independent of PCS or CLEAR radii. In the disjoint-tune sensitivity only, the same construction uses `V`.

For every applicable `(lambda,beta)` candidate:

1. compute the candidate's exact-rank gamma on `C`;
2. form calibration bounds;
3. compute two-sided pinball loss and mean width on all `C` rows; and
4. select lexicographically by `(pinball_loss, mean_width, beta, lambda)`.

Unattainable/nonfinite candidates sort after finite candidates and remain in diagnostics. The selected candidate retains the gamma computed from the same `C` rows. CLEAR fixes beta 0; PCS fixes lambda 1 and beta 0; plus policies search beta as declared. This adaptive reuse is intentional, and coverage/efficiency are assessed on untouched `E` across seeds. `aligned_split_v1` therefore makes no elementary split-conformal claim for adaptively selected policies. The disjoint-tune sensitivity instead selects structure on `V` and recalibrates gamma once on `C`.

### Gamma policy

The primary aligned candidate, `aligned_gamma_unconstrained_v1`, applies the direct integer rank on `C`, a lower bound of zero, and no finite upper cap. This is the clean common calibration geometry, but it is a candidate pending a bounded empirical comparison and PI choice before the scientific benchmark manifest is frozen.

`paper_pcs_source_v1` retains the source `gamma_min=1`, `gamma_max=1000`, and bounded binary search. `nonshrink_sensitivity_v1` is separately labeled and defined geometrically: for PCS/CLEAR/studentized families with an intrinsic pre-calibration radius, take the hull of the calibrated interval and that method's declared `gamma=1` raw interval. Additive's unit radius is dimensionful and has no source-natural raw interval, so additive remains direct-rank-only in this sensitivity unless the manifest declares a scale-equivariant common reference interval (for example the shared epistemic envelope). A blind numeric `gamma>=1` across all six is forbidden. The bounded comparison must report coverage and width before the PI freezes the scientific gamma policy.

### Test aggregation

- Center and epistemic radii use all manifest-declared `B_ep` shared epistemic fits on `E`.
- CLEAR/CLEAR+ use all shared aleatoric outer fits on `E` and the same aggregation arrays.
- Additive and studentized use the exact shared `c(E)`.
- Studentized uses the stored `s(E)`.
- No method refits, reselects a center, redraws a bootstrap, or changes alpha at prediction time.

### Metrics and nonfinite policy

Every method is evaluated on the identical stored `E` row IDs using inclusive coverage `L <= y <= U`. Required paired metrics are marginal coverage, mean and median width, two-sided pinball loss, interval score, and mean/median width divided by the one shared test-response range. Runtime and memory are reported separately.

Any nonfinite response, center, required radius, selected finite-interval bound, negative width, row-ID mismatch, or missing core component fails the dataset-seed job. The only allowed infinite policy result is the typed low-alpha/unattainable calibration outcome, which is not included in finite-performance summaries. Zero test-response range yields a typed undefined normalized metric; raw metrics remain. Results retain `n_test_expected` and `n_test_evaluated`, which must be equal.

Seed aggregation is paired: retain dataset x seed rows, average seeds within dataset, and report unweighted dataset summaries. Never pool test observations across datasets. Subgroup construction is a versioned post-fit artifact and cannot change fitting.

## Native data-efficient/OOB contract

The native track asks a different question: how well does each end-to-end procedure perform under its natural data use? It is not the aligned split estimate.

- PCS-UQ/PCS-UQ+ use the full non-test pool with the shared bootstrap models, direct OOB masks, exact score rank, and all models at test.
- Current CLEAR/CLEAR+ are relabeled `clear_approx_oob` and `clear_plus_approx_oob`; no fully-OOB claim is attached to them.
- The paired-bootstrap pipeline below is implemented as a bounded alternative candidate using the same non-test pool and epistemic bootstrap indices/models, not as a committed replacement.
- Additive and studentized conformal remain explicitly split procedures using stored sub-splits of the non-test pool. Their rows are labeled split-native; their extra data-use difference is part of this track's estimand.
- Manifest `B_ep`, manifest `B_al`, alpha, metrics, and test rows remain paired wherever their components are shared.
- A pre-native-cache-freeze comparison selects the native CLEAR primary using held-out behavior, comparability, and cost; until then the generic aligned cache may proceed but the final native-OOB schema and native scientific runs may not.

For a strict observation-excluding claim, the native center learner factory and hyperparameters must be frozen before seeing the current dataset's non-test responses. A response-adaptive prediction-check on the full pool would itself let `y_i` affect which learner is used in an otherwise OOB fit. Likewise, any learned preprocessing must be fitted inside each bootstrap pipeline on its bootstrap rows; the identity transform may be shared as a fixed no-fit transform. Source PCS prediction-check remains allowed only in the paper-reproduction track, where the weaker source notion of OOB is reproduced honestly.

### Paired-bootstrap CLEAR alternative candidate

For each shared epistemic bootstrap `b` with rows `I_b`:

1. fit the pipeline preprocessor on `I_b` only (or use the declared fixed identity transform), and fit the predeclared center learner `f_b` on `I_b`;
2. on `j in I_b`, form in-bootstrap residual labels `r_jb = y_j-f_b(x_j)` and optional augmented features `[x_j,f_b(x_j)]`;
3. fit the lower/median/upper aleatoric models on the same `I_b` rows; and
4. for any `i not in I_b`, obtain both epistemic and aleatoric pipeline predictions using only pipeline `b`.

Every data-dependent choice inside pipeline `b` belongs to `I_b`; the learner factory is predeclared independently of the pool. Therefore a pipeline eligible to score row `i` is a function only of observations excluding `i`. Calibration aggregates eligible paired pipelines per row; test prediction aggregates all paired pipelines. This requires the same `B` epistemic plus `3B` aleatoric fits as current CLEAR, shares PCS bootstrap indices exactly, and avoids nested fitting.

Its cost-saving compromise is that first-stage residuals inside `I_b` are in-sample for `f_b`; that may understate aleatoric variation more severely than the current indirect response dependence affects empirical calibration. It is nevertheless strictly observation-excluding for the scored OOB row if all pipeline-local preprocessing and choices satisfy the stated exclusion rules. That formal cleanliness is not enough to make it primary.

Before native-cache freeze, run a bounded synthetic and cheap real-data comparison of `clear_approx_oob`/`clear_plus_approx_oob`, the paired-pipeline candidate, and optionally a small nested-cross-fit reference. Record held-out coverage, width, calibration-to-test gap, per-row OOB count distributions and zero counts, runtime/resource use, seed sensitivity, and response to controlled high-leverage perturbations. Select and freeze the native label and contract from that evidence plus comparability and cost. No method may be called `fully_oob` unless a strict response-perturbation invariance test passes for every eligible pipeline component.

## Exact original-paper reproduction contracts

Paper reproduction is source fidelity, not method-only comparability.

### PCS-UQ paper/source track

- Use the source 80/20 external train-test split and source seed schedule.
- Use the source mean-model candidate pool, prediction-check split, R2 ranking, top `k=1`, and source estimator defaults/dependency versions.
- Fit `B=1000` bootstraps on the full non-test pool for OOB PCS, with the source global RNG semantics and source default linear ensemble quantiles.
- Use the source empirical-coverage binary search with `gamma_min=1`, `gamma_max=1000`, and tolerance `1e-6`.
- For source split/additive/studentized baselines, preserve the paper's even split of the 80% fit pool (and separately the 75/25 appendix sensitivity), its exact baseline learners, and its oracle-across-datasets reporting choice.
- Label these rows `paper_pcs`, not aligned.

### CLEAR paper/source track

- Standard source protocol: 60% train, 20% validation/calibration, 20% test; `D_val=D_cal`.
- Conformalized source protocol: 60% train, 10% validation, 10% calibration, 20% test; select lambda on validation and recalibrate gamma on calibration.
- Consume source PCS raw interval pickles and source-selected quantile learner mappings; retain source dependency versions, `higher` epistemic quantiles, residual feature augmentation/add-back, paper lambda grid, epsilon-protected score behavior, and source seed 777 behavior where coded.
- Preserve source pinball-only lambda selection and first-minimum tie behavior.
- Label standard and conformalized rows separately.

PCS-UQ+ and CLEAR+ are local extensions, not methods defined in the cited PCS/CLEAR papers. A plus policy evaluated on source components must be labeled `paper-component extension`; it is not “exact paper parity.” There is no original-paper OOB CLEAR protocol.

## OOB CLEAR validity review

### What current code directly guarantees

For calibration row `i`, current code does ensure:

- every epistemic prediction in `c_i^oob` comes from a bootstrap model whose direct training rows exclude `i`;
- the residual label for row `j` is `y_j-c_j^oob`, with `c_j^oob` built from models excluding `j`;
- an aleatoric outer model used to predict row `i` has direct bootstrap rows excluding `i`; and
- test prediction uses all fitted models.

These are worthwhile and auditable properties.

### Indirect dependence

They do not imply that the complete second-stage fit used for row `i` is independent of `(x_i,y_i)`. For another training row `j`, the ensemble defining `c_j^oob` excludes `j`, but many of its members may include `i`. Consequently `y_i` can change both

```text
r_j = y_j-c_j^oob
```

and the augmented feature `c_j^oob` used to train an aleatoric model whose direct bootstrap excludes `i`. A bounded perturbation diagnostic confirmed the code path: among six aleatoric replicates directly excluding row 0, all six had changed second-stage labels and center features after only `y_0` was perturbed; the first replicate had all 24 stored rows change, with maximum change 2.715. This demonstrates dependence, not its typical empirical bias.

The influence is diluted for stable learners and large samples, so practical bias may be small. It can be meaningful for small samples, flexible quantile learners, high-leverage observations, or low OOB counts. More importantly, the construction is not exchangeability-clean enough to support a claim of fully OOB calibration or a finite-sample conformal guarantee.

### Terminology verdict

The current method is **two-stage approximately OOB**: each output stage is directly row-excluding, but the full learned pipeline is not. It is not fully OOB, not strictly two-stage cross-fitted, and not invalid as a heuristic estimator. The valid present labels are `clear_approx_oob` and `clear_plus_approx_oob`. Whether this honestly labeled heuristic or a stricter alternative should be the native primary is an empirical decision, not a theorem-cleanliness decision.

### What strict leave-one-observation-out would require

A literal target-specific construction would, for each `i`, form every residual label for `j != i` from first-stage fits excluding both `i` and `j`, then fit the second-stage model excluding `i`. Symbolically it needs centers `c_j^{(-i,-j)}` and a second-stage fit `g^{(-i)}` trained on `{(x_j,c_j^{(-i,-j)},y_j-c_j^{(-i,-j)}):j != i}`. Naively this is nested/target-specific fitting with roughly `O(nB)` first-stage prediction/fitting work and up to `O(n)` second-stage fits. It is not compatible with the desired `B+3B` cost.

### Alternatives and decision

| Alternative | Validity | Cost / comparability | Decision |
|---|---|---|---|
| Accept current indirect dependence | Direct-stage OOB only | Cheapest; closest to current code | Empirical candidate under `clear_approx_oob` label |
| Paired bootstrap pipelines with in-sample first-stage residuals and pipeline-local preprocessing | Strict exclusion of scored row at full-pipeline level when the learner factory is predeclared | `B+3B`; shares PCS indices/models exactly; residual targets are in-bootstrap and may understate aleatoric spread | Empirical candidate, not committed primary |
| Nested cross-fitting inside every bootstrap | Strict and better residual targets | Roughly `K*B` first-stage fits plus `3B`; substantially higher cost | Optional small reference |
| Literal leave-one-out nested bootstrap | Strictest target-specific construction | Prohibitive `n`-scaled fits/artifacts | Reject for benchmark |
| Three-way folds | Leakage-safe when stages are separated | Sacrifices data and changes bootstrap estimand | Useful diagnostic, not primary |
| Fold-wise pipeline ensembles | Strict held-fold exclusion, cheap | Epistemic spread comes from folds rather than shared PCS bootstraps | Secondary sensitivity |

The bounded comparison, not the audit alone, resolves the native-primary choice. Strict exclusion and invariance remain necessary for a `fully_oob` label, but empirical calibration, width, calibration-test gap, and the in-sample-residual limitation of the paired candidate must influence selection. The unresolved choice blocks only final native-cache schema and native scientific runs, not the primary aligned split contract or design of a generic versioned artifact.

## Blockers ordered by severity

1. **Finite-sample rank defect:** direct integer order statistic plus typed `+inf` low-alpha behavior for all aligned score policies.
2. **No shared center/epistemic artifact:** PCS, CLEAR, additive, and studentized currently fit incompatible centers/components.
3. **Additive wrapper is not exact split conformal:** replace binary coverage search in the future aligned preset.
4. **Studentized policy is accidental:** define an explicit scale-learner and score interface consuming the shared center/residual artifact.
5. **Bootstrap/RNG/ensemble-quantile mismatch:** one manifest `B_ep`, explicit index/seed matrix, and one aggregation convention within a job.
6. **Aleatoric policy is premature:** manifest `B_al` and the learner family/hyperparameters; share them across CLEAR/CLEAR+ and forbid fallback.
7. **Beta grids and tie rules differ:** one shared residual-derived beta grid and lexicographic selection.
8. **Gamma floors/caps differ:** compare the common unconstrained candidate with declared nonshrink behavior; preserve paper PCS bounds in paper mode.
9. **Silent nonfinite filtering:** fail jobs rather than changing evaluation/calibration row sets.
10. **Intercept/preprocessing mismatch:** one train-fitted preprocessor and explicit constant/intercept assertion.
11. **Track labels are insufficient:** prevent aligned, native, sensitivity, and paper-component extensions from sharing a result key.
12. **Native OOB choice remains open:** relabel current paths now and complete the bounded comparison before final native-cache schema or native scientific runs.

## Implementation and cache gates

This is the required future order; none is implemented in this audit round. Steps 1-4, 9, and 10 gate design of the generic aligned artifact: exact rank and explicit additive/studentized interfaces, the shared split/data/preprocessing/center/epistemic artifact and its identities, plus enforced metrics and labels. Steps 5-7 complete scientific component and policy behavior but need not freeze the final B/learner/gamma performance choices before generic schema design. The native comparison in step 8 gates only the final native-OOB schema and native scientific runs. Final B/learner/gamma sensitivity choices gate scientific benchmark manifests, not a generic versioned cache whose manifest records those policies.

1. Add a standalone exact-decimal order-statistic helper and exhaustive rank tests, including boundary products and `k=n+1`.
2. Add explicit aligned additive and studentized policies consuming externally supplied center/scale arrays; stop using accidental PCS compatibility modes for benchmarks.
3. Define immutable split/config objects with dataset fingerprints, primary `T/C/E` row IDs, optional sensitivity-only `V` row IDs, preprocessing, alpha, and typed failure states.
4. Implement one shared center-selection and epistemic fitting layer that exposes bootstrap indices, OOB masks, fitted models, raw matrices, centers, and radii.
5. Build the one shared OOB training residual target and make CLEAR/CLEAR+ and studentized scale training consume it.
6. Implement manifest-controlled CLEAR aleatoric and studentized scale factories with explicit families, hyperparameters, seeds, threads, and no fallback; expose raw predictions.
7. Implement same-`C` structural/gamma selection for `aligned_split_v1`, the shared beta grid, exact lambda grid, explicit lexicographic tie rule, and the optional disjoint-`V/C` sensitivity.
8. Relabel current OOB CLEAR paths, implement the paired-pipeline bounded candidate, run the prescribed cheap comparison, and freeze a native policy only from that evidence.
9. Centralize metrics and make nonfinite/missing/core row mismatch fatal.
10. Add protocol-track enums and manifest assertions that reject incompatible data flow or paper/aligned labels.
11. Run only cheap fixed-array and tiny deterministic acceptance tests.
12. Obtain PI approval of this corrected contract and its executable assertions. After the generic aligned cache gate passes, design serialization around a manifest-driven artifact; do not wait for unrelated policy sensitivities. Keep native schema and scientific-run gates separate.

## Cheap acceptance tests for each alignment change

| Change | Acceptance test |
|---|---|
| Exact rank | For `n=1..500` and canonical decimal alpha strings, compare helper output to exact-decimal ceiling plus direct sorted indexing; assert `+inf` when the rank is `n+1`; include integer-boundary and documented mismatch examples |
| Shared split/preprocessing | Construct permuted row IDs and assert every primary method receives identical `T/C/E` hashes; optional `V` exists only under the disjoint-tune sensitivity; fitting any transform outside `T` raises |
| Intercept contract | A design with both a constant feature and `fit_intercept=true` is rejected before fitting |
| Shared epistemic artifact | PCS, PCS+, CLEAR, and CLEAR+ expose identical bootstrap-index, OOB-mask, model-config, center, and epistemic-radius hashes |
| Ensemble aggregation | Hand-check a small odd/even prediction matrix against declared median and `higher` ranks for full and masked rows |
| Residual target | Assert CLEAR and studentized target arrays are bitwise `y_T-c_oob(T)` and share one hash |
| Additive policy | Bounds equal `c +/-` the exact absolute-residual order statistic; test a case where current binary rank differs |
| Studentized policy | Reconstruct bounds from stored `c,s,q`; `s=1` equals additive; constant positive `s` also yields identical bounds |
| Beta/lambda tuning | Feed candidates with exact tied pinball losses and assert lexicographic `(loss,width,beta,lambda)` selection independent of loop order |
| Same-C and disjoint sensitivity | In primary mode assert lambda/beta/gamma all use `C` and no `E` response; in sensitivity mode perturb `y_C` and assert selected structure does not change, then verify final gamma is recomputed on `C` after `V` selection |
| Gamma policies | Under the unconstrained candidate retain scores below 1 and above 1000; paper mode reproduces its floor/cap; nonshrink sensitivity follows declared interval-hull geometry and never applies a unit-dependent additive floor blindly |
| Plus identities | Beta-zero PCS+/CLEAR+ are bitwise base methods on the same bundle |
| Zero-aleatoric identity | Fixed `a=0,lambda=1,beta=0` CLEAR equals PCS scores, gamma, and bounds |
| Strict paired OOB candidate | Perturb `y_i`; for every paired pipeline whose bootstrap excludes `i`, assert its fitted rows, residual labels, features, parameters, and prediction for `i` are unchanged before allowing a strict label |
| Approximate OOB label | Current paths emit only `clear_approx_oob`/`clear_plus_approx_oob`; attempting `fully_oob` raises; primary-native remains unset until comparison freeze |
| OOB policy comparison | On bounded synthetic/cheap real data report coverage, width, calibration-test gap, OOB counts, runtime, seed sensitivity, and high-leverage perturbation response for approximate and paired candidates, plus optional nested reference |
| Nonfinite policy | Inject one NaN/inf/crossed interval and assert the whole dataset-seed result fails with row IDs; no metric has a reduced denominator |
| Test aggregation | Reconstruct every method's test bounds from stored raw arrays without model refitting and compare bitwise/numerically as declared |
| Protocol separation | Combining source legacy gamma or source RNG with `aligned_split_v1` raises; plus-on-paper-components cannot use `paper_exact` label |

## Decision

The current code is suitable for formula exploration and source diagnostics, but not yet for the proposed method-only head-to-head benchmark. The first code change should be the exact rank helper and explicit aligned additive/studentized interfaces, immediately followed by the shared `60/20/20` split, center, and epistemic artifact. Once those identities, labels, and nonfinite rules pass, generic manifest-driven cache design may begin. Scientific runs additionally require predeclared B/learner/gamma decisions; final native-OOB schema and native runs require the bounded OOB comparison and a frozen honest label. The corrected contract prioritizes empirical held-out behavior over theorem cleanliness while preserving literal component comparability.
