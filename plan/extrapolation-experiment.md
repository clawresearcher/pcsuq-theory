## Python Implementation Plan

### Script: `extrapolation.py`

#### 1. DGPs

Six DGPs from the table. Training features `X ~ Uniform(1, 3)` (start at 1 to keep shrinking-noise DGPs nonsingular), n=10000. Split 5000 train / 5000 calib.

```python
DGP_REGISTRY = {
    'linear-const':   Y = X + N(0, 1),
    'quad-const':     Y = X^2 + N(0, 1),
    'linear-shrink':  Y = X + N(0, 1/X^2),   # sd = 1/|X|
    'quad-shrink':    Y = X^2 + N(0, 1/X^2),
    'linear-grow':    Y = X + N(0, X^2),       # sd = |X|
    'quad-grow':      Y = X^2 + N(0, X^2),
}
```

Each `make_<name>(n, seed)` returns `(X_col, Y)` where `X_col` has shape `(n, 1)`.

Test grid: `X_test = np.linspace(-20, 20, 500).reshape(-1, 1)`.

#### 2. Methods

All methods receive `(X_train, y_train, X_calib, y_calib, X_test, alpha)` and return `(n_test, 2)` interval array. They use `PCS_Regression` from `regression.py`.

| Key | n_boot | base_model | calibration | sd_estimator |
|-----|--------|-----------|-------------|--------------|
| `pcs_linear` | 100 | `LinearRegression(fit_intercept=True)` | multiplicative | None |
| `pcs_quadratic` | 100 | `Pipeline([PolynomialFeatures(2), LinearRegression()])` | multiplicative | None |
| `pcs_rf` | 30 | `RandomForestRegressor(n_estimators=20)` | multiplicative | None |
| `conformal_linear` | None | `LinearRegression(fit_intercept=True)` | additive | None |
| `studentized_rf` | None | `RandomForestRegressor(n_estimators=20)` | multiplicative | `RandomForestRegressor(n_estimators=20)` |
| `studentized_linear` | None | `LinearRegression(fit_intercept=True)` | multiplicative | `LinearRegression(fit_intercept=True)` |
| `studentized_quad` | None | `Pipeline([PolynomialFeatures(2), LinearRegression()])` | multiplicative | `Pipeline([PolynomialFeatures(2), LinearRegression()])` |

Notes:
- For `pcs_rf` with n_boot=30, each bootstrap model is a small RF (n_estimators=20) fitted on a bootstrap sample; the ensemble of 30 such RFs provides quantile spread.
- For `studentized_rf`, both base model and sd_estimator are RF; predictions are flat outside training range, so interval width is O(1) in extrapolation — matching "Studentized: RF → 1" in the table.
- The "quadratic" naming convention means both base model and sd_estimator use degree-2 polynomial features, matching the "PCS-UQ: quadratic" row convention.

#### 3. Plot layout

One figure per DGP (6 total), saved to `figs/extrapolation/<dgp_name>.png`. Each figure:
- Scatter: training points `(X_train, y_train)` in light gray (subsample 500 for clarity)
- Upper and lower interval bounds plotted as lines in the same color
- Vertical dashed lines at `x = min(X_train)` and `x = max(X_train)` to mark the training range
- True mean `E[Y|X]` overlaid as a black line
- Title: DGP name; legend: method names

#### 4. CLI

```
python extrapolation.py [--n N] [--n-train N] [--seed N] [--alpha FLOAT] \
    [--dgps ...] [--methods ...] [--out-dir DIR]
```

Defaults: n=10000, n_train=5000 (rest is calib), seed=0, alpha=0.1, all DGPs and methods, out_dir=`figs/extrapolation`.

#### 5. Implementation notes

- For shrinking-noise DGPs, use `sd = 1/np.maximum(np.abs(X), 0.1)` to prevent explosion near 0 (training range starts at 1, so this only affects test points very close to 0).
- CQR omitted per task instructions.
- No theory overlay in this plot; the goal is purely visual/empirical.
- Polynomial pipeline for quadratic methods: `Pipeline([('poly', PolynomialFeatures(degree=2, include_bias=False)), ('lr', LinearRegression(fit_intercept=True))])`.

---

We are interested in how prediction intervals for new points $x_0$ that are far from any other $(x,y)\in\mathcal{D}$ behave. Roughly speaking, as we choose $x_0$ further away from the training data, the size of the prediction intervals should increase. This rules out two common behaviors observed in conformal methods:
\begin{itemize}
    \item Interval collapse: as we choose $x_0$ further away from the training data, the size of the prediction interval goes to zero.
    \item Constant-width intervals: as we choose $x_0$ further away from the training data, the size of the prediction intervals is constant.
\end{itemize}

We turn our attention to some simple DGP's which will clarify these points. Consider $Y=X^d+\varepsilon$, where $d\in{0,1}$ and $\varepsilon|X\sim\mathcal{N}(0,1)$ or $\varepsilon|X\sim\mathcal{N}(0,1/X)$ or $\varepsilon|X\sim\mathcal{N}(0,x^2)$ show the leading-order term in the size of prediction intervals as $x$

\begin{table}
    \centering
    \begin{tabular}{l|cccccc}
    $E[Y|X=x]$  & $x$ & $x^2$ & $x$ & $x^2$ & $x$ & $x^2$\\\hline
    $\sqrt{\mathrm{Var}(\varepsilon|X=x)}$& $1$ & $1$ & $1/x$ & $1/x$ & $|x|$ & $|x|$\\
    WLS: $\sqrt{\mathrm{Var}_{\mathcal{D}}(\hat{Y}(x))}$ (leading order)& $|x|$ & $x^2$ & $|x|$ & $x^2$ & $|x|$ & $x^2$\\\hline
    Additive split conformal & $1$ & $1$ & $1$ & $1$& $1$ & $1$\\
    PCS-UQ: RF & $1$ & $1$ & $1$ & $1$ & $1$ & $1$\\
    PCS-UQ: linear & $|x|$ & $|x|$ & $|x|$ & $|x|$ & $|x|$ & $|x|$\\
    PCS-UQ: quadratic & $x^2$ & $x^2$ & $x^2$ & $x^2$ & $x^2$ & $x^2$\\
    Studentized: RF & $1$ & $1$ & $1$ & $1$ & $1$ & $1$\\
    Studentized: linear & $1$? & $|x|$? & $-|x|$ & $\pm|x|$? & $|x|$ & $|x|$\\
    Studentized: quadratic & $\pm x^2$? & ? & $-x^2$ & $-x^2$ & $|x|$? & $x^2$\\
    CQR: RF & $1$ & $1$ & $1$ & $1$ & $1$ & $1$\\
    CQR: linear & $\pm|x|?$ & ? & ? & ? & $|x|$? & ?\\
    CQR: quadratic & $\pm x^2?$ & ? & ? & ? & ? & ?\\
    \end{tabular}
    \caption{Leading order terms in the widths of prediction intervals obtained from different methods. A ``$-$'' sign indicates that intervals will collapse for large $x$. ``$\pm$'' indicates that either could happen.}
    \label{tab:extrapolation}
\end{table}
