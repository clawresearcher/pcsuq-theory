# Refactor: Unified Simulation Entry Point

## Goal

Replace `twogroup-finite.py` and `twogroup-poisson-asymp.py` with a single `simulate.py` that accepts CLI arguments, eliminating duplicated simulation loops and ~5× duplicated plotting blocks.

## Current State

Both scripts share the same structure (defaultdict accumulators → method loop → 5 nearly-identical plot blocks) but differ in:

| Dimension | finite | poisson-asymp |
|-----------|--------|---------------|
| DGP | Gaussian noise | Poisson noise |
| n | 1000 | 9000 |
| reps | 20 (seeded per rep) | 1 (no seed) |
| p grid | {0.01,0.1,0.5,0.9,0.99} | {0.5,0.9,0.99} |
| tau1 grid | logspace(-2,2,11) | logspace(-2,2,13) |
| methods | pcs, conformal, studentized, studentized-linear | pcs, conformal, simple |
| theory overlays | yes | no (commented out) |
| output dir | figs/snr/ | poisson/ |

Neither script currently runs without errors (missing imports — see Known Issues in CLAUDE.md).

## Design

### 1. Fix imports first

Before unifying, establish a runnable baseline by fixing the missing imports in both scripts:
- `twogroup-finite.py`: add imports for `PCS_Regression` (from `regression`), `length_cov_pcs_subgroups`, `length_cov_conformal_subgroups` (define or stub in `theory.py`), `scipy.stats.norm`.
- `twogroup-poisson-asymp.py`: add `matplotlib.pyplot as plt`, `scipy.stats.norm`, `LinRegMultiplicative` (from `linregmulti`), and theory imports.

### 2. New file: `simulate.py`

Single entry point with argparse. Defaults reproduce the existing finite-sample run.

```
python simulate.py [options]

--dgp          {gaussian,poisson}          default: gaussian
--n            int                          default: 1000
--n-reps       int                          default: 20 (set 1 for asymptotic)
--p-grid       float list, space-sep        default: 0.01 0.1 0.5 0.9 0.99
--tau1-grid    "logspace:start:stop:num"    default: logspace:-2:2:11
--alphas       float list                   default: 0.05 0.2
--methods      comma-sep list               default: pcs,conformal,studentized,studentized-linear
--no-theory                                 suppress theory overlay (default: show when available)
--out-dir      path                         default: figs/snr
--seed         int                          default: 0
--results-file path                         default: <out-dir>/results.csv (save/load raw results)
```

**Seeding decision**: Use `np.random.seed(seed + rep_idx)` for reproducibility. Poisson mode should use `--n-reps 1`, which with seed=0 means a single seeded run. This is a deliberate change from the original unseeded behavior, trading exact reproduction of old poisson results for reproducibility going forward.

### 3. New file: `dgp.py` — DGP registry

```python
def make_gaussian(n, p, tau0, tau1, snr=1, seed=0) -> (X, y):
    ...

def make_poisson(n, p, tau0, tau1, seed=0) -> (X, y):
    ...

DGP_REGISTRY = {'gaussian': make_gaussian, 'poisson': make_poisson}
```

### 4. New file: `methods.py` — method registry

Each method is a callable with signature:
```python
def run_method(X_train, y_train, X_calib, y_calib, X_test, alpha) -> intervals: np.ndarray (n_test, 2)
```

Registry:
```python
METHOD_REGISTRY = {
    'pcs': run_pcs,
    'conformal': run_conformal,
    'studentized': run_studentized,
    'studentized-linear': run_studentized_linear,
    'simple': run_simple,
    'linreg': run_linreg,
}
```

### 5. Intermediate format: tidy DataFrame

Accumulate results into rows:
```
alpha, p, tau1, seed, method, group (all/0/1), metric (length/coverage), value
```

Save to CSV after simulation. Plotting reads from CSV — re-plotting is free.

### 6. New file: `plot.py` — unified plotting

One function `plot_grid(df, metric, group, alphas, p_values, tau1_range, methods, theory_df=None, yscale='log', out_path=None)` replaces the 5 repeated blocks. Called for each (metric × group) combination.

Legend placement logic (bottom row / left column axis labels, shared axes, bottom legend) lives here once.

### 7. Keep library files untouched

`theory.py`, `regression.py`, `mfb.py`, `linregmulti.py` — no changes except possibly adding `length_cov_pcs_subgroups` / `length_cov_conformal_subgroups` to `theory.py` if they don't exist.

## File changes summary

| File | Action |
|------|--------|
| `twogroup-finite.py` | Fix imports, keep as reference; eventually deletable |
| `twogroup-poisson-asymp.py` | Fix imports, keep as reference; eventually deletable |
| `simulate.py` | **New** — unified entry point |
| `dgp.py` | **New** — DGP registry |
| `methods.py` | **New** — method registry |
| `plot.py` | **New** — unified plotting |
| `theory.py` | Minor additions only if functions missing |

## Implementation order

1. Fix imports in both existing scripts (runnable baseline).
2. Implement `dgp.py`.
3. Implement `methods.py`.
4. Implement `simulate.py` (simulation loop + CSV save).
5. Implement `plot.py`.
6. Verify `python simulate.py` reproduces finite results; `python simulate.py --dgp poisson --n 9000 --n-reps 1 --p-grid 0.5 0.9 0.99 --tau1-grid logspace:-2:2:13 --no-theory --out-dir poisson` reproduces poisson results.
