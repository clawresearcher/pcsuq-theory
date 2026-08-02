"""Public regression engine and shared numerical helpers.

Every primary preset constructs the same five arrays (center plus left/right
aleatoric and epistemic deviations) and uses one final bound equation.  The
presets differ only in component builders and calibration policy. PCS and
CLEAR use the same exact direct finite-sample score rank by default, while
explicit additive and studentized policies can consume fitted or precomputed
centers. Fitting and interval construction live in separate internal mixins so
the public class remains readable without changing its numerical contract.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_CEILING

import numpy as np
from sklearn.linear_model import (
    ElasticNetCV as SklearnElasticNetCV,
    LassoCV as SklearnLassoCV,
)

from .components import (
    _COMPONENT_ALIASES as _COMPONENT_ALIASES,
    _clean_component_key as _clean_component_key,
    _component_dict as _component_dict,
    _component_vector as _component_vector,
    _lookup_component as _lookup_component,
    _maximum_preserve as _maximum_preserve,
    _minimum_preserve as _minimum_preserve,
    components_from_arrays as components_from_arrays,
)

def default_lambda_grid():
    """Lambda grid used in the CLEAR paper implementation."""
    return np.concatenate((np.linspace(0, 0.09, 10), np.logspace(-1, 2, 4001)))


def _as_vector(values):
    arr = np.asarray(values)
    if arr.ndim == 0:
        return arr.reshape(1)
    if arr.ndim == 1:
        return arr
    if arr.shape[1] == 1:
        return arr[:, 0]
    return arr.reshape(arr.shape[0], -1)[:, 0]


def _ensemble_bounds(preds, lower_q, upper_q):
    """Aggregate (n_models, n_samples) ensemble into median/lower/upper."""
    median = np.median(preds, axis=0)
    lower = np.quantile(preds, lower_q, axis=0, method="higher")
    upper = np.quantile(preds, upper_q, axis=0, method="higher")
    return median, np.minimum(lower, median), np.maximum(upper, median)


def _pinball_loss(y_true, q_pred, quantile):
    y_true = np.asarray(y_true, dtype=float)
    q_pred = np.asarray(q_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(q_pred)
    if mask.sum() == 0:
        return np.inf
    residual = y_true[mask] - q_pred[mask]
    loss = np.where(residual >= 0, quantile * residual, (quantile - 1) * residual)
    return float(np.mean(loss))


def _two_sided_pinball_loss(y_true, lower, upper, alpha):
    return (
        _pinball_loss(y_true, lower, alpha / 2)
        + _pinball_loss(y_true, upper, 1 - alpha / 2)
    ) / 2


# Public helper spellings retained by the legacy modules.
pinball_loss = _pinball_loss
two_sided_pinball_loss = _two_sided_pinball_loss


def _coverage_width(y_true, lower, upper):
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(lower) & np.isfinite(upper)
    if mask.sum() == 0:
        return 0.0, np.inf, 0
    coverage = np.mean((y_true[mask] >= lower[mask]) & (y_true[mask] <= upper[mask]))
    width = np.mean(upper[mask] - lower[mask])
    return float(coverage), float(width), int(mask.sum())


def _decimal_alpha(alpha):
    """Return a validated decimal alpha without losing caller precision."""
    try:
        value = alpha if isinstance(alpha, Decimal) else Decimal(str(alpha))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("alpha must be a decimal value strictly between 0 and 1.") from exc
    if not value.is_finite() or not Decimal(0) < value < Decimal(1):
        raise ValueError("alpha must be strictly between 0 and 1.")
    return value


def _conformal_rank(n, alpha):
    """Exact one-based finite-sample rank ``ceil((n + 1) * (1 - alpha))``."""
    if n <= 0:
        raise ValueError("scores must contain at least one value.")
    alpha_decimal = _decimal_alpha(alpha)
    return int(
        (Decimal(n + 1) * (Decimal(1) - alpha_decimal)).to_integral_value(
            rounding=ROUND_CEILING
        )
    )


@dataclass(frozen=True)
class ExactConformalOrder:
    """Canonical finite-sample order-statistic contract.

    ``rank`` is one-based.  A rank of ``count + 1`` is a typed unattainable
    result rather than a floating-point accident.
    """

    count: int
    rank: int
    attainable: bool
    alpha: str


def exact_conformal_order(count, alpha):
    """Return the Decimal-backed exact conformal count/rank/attainability."""
    count = int(count)
    rank = _conformal_rank(count, alpha)
    alpha_decimal = _decimal_alpha(alpha)
    return ExactConformalOrder(
        count=count,
        rank=rank,
        attainable=rank <= count,
        alpha=format(alpha_decimal, "f"),
    )


def _legacy_numpy_higher_quantile(scores, alpha):
    """Historical probability-level plus NumPy ``higher`` score quantile."""
    scores = np.asarray(scores, dtype=float)
    # Missing component rows are excluded, but +inf is a real score for an
    # observation that cannot be covered with any finite multiplier.
    scores = scores[~np.isnan(scores)]
    if scores.size == 0:
        return np.inf
    alpha_float = float(alpha)
    level = min((1 - alpha_float) * (1 + 1 / scores.size), 1.0)
    return float(np.quantile(scores, level, method="higher"))


def _conformal_quantile(scores, alpha):
    """Select the exact direct finite-sample score order statistic.

    NaN scores are an error. Positive infinity is retained as an ordinary
    ordered score, and rank ``n + 1`` returns positive infinity explicitly.
    """
    scores = np.asarray(scores, dtype=float).ravel()
    order = exact_conformal_order(scores.size, alpha)
    if np.any(np.isnan(scores)):
        raise ValueError("NaN conformal scores are not allowed.")
    if not order.attainable:
        return np.inf
    return float(np.sort(scores)[order.rank - 1])


def _required_scale_scores(y, center, left_radius, right_radius):
    """Smallest nonnegative multiplier covering each response.

    A nonpositive radius on the side required by the response produces an
    infinite score.  Responses exactly at the center always have score zero.
    """
    y = np.asarray(y, dtype=float).ravel()
    center = np.asarray(center, dtype=float).ravel()
    left_radius = np.asarray(left_radius, dtype=float).ravel()
    right_radius = np.asarray(right_radius, dtype=float).ravel()
    if any(len(values) != len(y) for values in (center, left_radius, right_radius)):
        raise ValueError("Scale-score inputs must have the same length.")

    scores = np.zeros(len(y), dtype=float)
    invalid_center = np.isnan(y) | np.isnan(center)
    scores[invalid_center] = np.nan

    left_required = (y < center) & ~invalid_center
    right_required = (y > center) & ~invalid_center
    scores[left_required] = np.divide(
        center[left_required] - y[left_required],
        left_radius[left_required],
        out=np.full(np.count_nonzero(left_required), np.inf),
        where=left_radius[left_required] > 0,
    )
    scores[right_required] = np.divide(
        y[right_required] - center[right_required],
        right_radius[right_required],
        out=np.full(np.count_nonzero(right_required), np.inf),
        where=right_radius[right_required] > 0,
    )
    scores[left_required & np.isnan(left_radius)] = np.nan
    scores[right_required & np.isnan(right_radius)] = np.nan
    return scores


def _prepare_explicit_grid(values, name):
    grid = np.asarray(values, dtype=float).ravel()
    if grid.size == 0:
        raise ValueError(f"{name} must contain at least one value.")
    if np.any(~np.isfinite(grid)):
        raise ValueError(f"{name} values must be finite.")
    return np.unique(grid)


def _default_beta_grid(y_calib, center, left_dev, right_dev, alpha, n_grid):
    if n_grid <= 1:
        return np.array([0.0])

    y_calib = np.asarray(y_calib, dtype=float)
    center = np.asarray(center, dtype=float)
    left_dev = np.asarray(left_dev, dtype=float)
    right_dev = np.asarray(right_dev, dtype=float)
    mask = (
        np.isfinite(y_calib)
        & np.isfinite(center)
        & np.isfinite(left_dev)
        & np.isfinite(right_dev)
    )
    if mask.sum() == 0:
        return np.array([0.0])

    residuals = np.abs(y_calib[mask] - center[mask])
    avg_dev = (np.maximum(left_dev[mask], 0.0) + np.maximum(right_dev[mask], 0.0)) / 2
    q = min(np.ceil((1 - alpha) * (mask.sum() + 1)) / mask.sum(), 1.0)
    candidates = [
        np.quantile(residuals, q, method="higher"),
        np.quantile(residuals, 0.9),
        np.quantile(avg_dev, 0.9),
    ]
    finite = [float(value) for value in candidates if np.isfinite(value)]
    max_beta = max(finite) if finite else 0.0
    if max_beta <= 0:
        return np.array([0.0])

    grid = max_beta * np.linspace(0.0, 1.0, n_grid) ** 2
    grid[0] = 0.0
    return np.unique(grid)


def _get_predictions_regression(X, models, oob_indices=None):
    """Collect ensemble predictions, masking non-OOB rows when requested."""
    preds = np.full((len(X), len(models)), np.nan)
    for i, model in enumerate(models):
        if oob_indices is None or oob_indices[i] is None:
            preds[:, i] = model.predict(X)
        else:
            idx = np.asarray(oob_indices[i], dtype=int)
            if idx.size:
                preds[idx, i] = model.predict(X[idx])
    return preds


def _quantile_intervals(preds, quantile, center="median"):
    """Return raw lower/center/upper ensemble quantiles row-wise."""
    if center not in {"median", "mean"}:
        raise ValueError("center must be 'median' or 'mean'.")
    lower = np.nanquantile(preds, quantile / 2, axis=1)
    mid = (
        np.nanquantile(preds, 0.5, axis=1)
        if center == "median"
        else np.nanmean(preds, axis=1)
    )
    upper = np.nanquantile(preds, 1 - quantile / 2, axis=1)
    return np.column_stack([lower, mid, upper])


def _multiplicative_plus_bounds(intervals, gamma, beta):
    """Legacy array-level spelling for the common PCS bound equation."""
    lower, median, upper = intervals[:, 0], intervals[:, 1], intervals[:, 2]
    return (
        median - gamma * ((median - lower) + beta),
        median + gamma * ((upper - median) + beta),
    )


def _calibrate_multiplicative(
    intervals, y_calib, alpha, tol=1e-6, gamma_min=1.0, gamma_max=1000.0
):
    """Legacy PCS bounded empirical-coverage gamma search."""
    left, right = gamma_min, gamma_max
    best_gamma = gamma_max
    while right - left > tol:
        gamma = (left + right) / 2
        lower, upper = _multiplicative_plus_bounds(intervals, gamma, 0.0)
        coverage, _, _ = _coverage_width(y_calib, lower, upper)
        if coverage >= 1 - alpha:
            best_gamma = gamma
            right = gamma
        else:
            left = gamma
    return best_gamma


def _calibrate_multiplicative_plus(
    intervals,
    y_calib,
    alpha,
    beta_grid=None,
    beta_grid_size=21,
    tol=1e-6,
    gamma_min=1.0,
    gamma_max=1000.0,
):
    """Legacy PCS-UQ+ array API, backed by the same candidate semantics."""
    center = intervals[:, 1]
    ep_left = center - intervals[:, 0]
    ep_right = intervals[:, 2] - center
    if beta_grid is None:
        grid = _default_beta_grid(
            y_calib, center, ep_left, ep_right, alpha, beta_grid_size
        )
    else:
        grid = _prepare_explicit_grid(beta_grid, "beta_grid")
        if np.any(grid < 0):
            raise ValueError("beta_grid values must be nonnegative.")
        grid = np.sort(np.unique(np.concatenate(([0.0], grid))))

    results = []
    best = None
    for beta in grid:
        left, right = gamma_min, gamma_max
        gamma = gamma_max
        while right - left > tol:
            candidate = (left + right) / 2
            lower, upper = _multiplicative_plus_bounds(
                intervals, candidate, beta
            )
            coverage, _, _ = _coverage_width(y_calib, lower, upper)
            if coverage >= 1 - alpha:
                gamma = candidate
                right = candidate
            else:
                left = candidate
        lower, upper = _multiplicative_plus_bounds(intervals, gamma, beta)
        coverage, width, n_valid = _coverage_width(y_calib, lower, upper)
        row = {
            "beta": float(beta),
            "gamma": float(gamma),
            "coverage": coverage,
            "mean_width": width,
            "pinball_loss": two_sided_pinball_loss(
                y_calib, lower, upper, alpha
            ),
            "n_valid": n_valid,
        }
        results.append(row)
        key = (row["pinball_loss"], row["mean_width"], row["beta"])
        if best is None or key < best[0]:
            best = (key, row)
    chosen = best[1]
    return chosen["gamma"], chosen["beta"], results


def _penalized_cv_classes():
    try:
        from celer import ElasticNetCV as CelerElasticNetCV
        from celer import LassoCV as CelerLassoCV

        CelerLassoCV(cv=3, n_jobs=1)
        CelerElasticNetCV(cv=3, n_jobs=1)
        return CelerLassoCV, CelerElasticNetCV, "celer"
    except Exception:  # noqa: BLE001
        return SklearnLassoCV, SklearnElasticNetCV, "sklearn"


class _RegressionBase:
    """One interval engine for PCS, CLEAR, additive, and studentized policies.

    Parameters specific to the selected preset are intentionally explicit in
    this constructor so direct construction is readable and legacy shims can
    forward without lossy argument translation.
    """

    def __init__(
        self,
        method,
        # Shared
        alpha=0.1,
        beta_grid=None,
        beta_grid_size=None,
        # PCS component builder and compatibility modes
        base_models=None,
        n_boot=None,
        quantile=None,
        seed=None,
        calibration_method=None,
        center="median",
        density_estimator=None,
        sd_estimator=None,
        gamma_min=1.0,
        gamma_max=1000.0,
        calibration_tol=1e-6,
        gamma_policy="score_quantile",
        # CLEAR component builder
        n_bootstraps=30,
        n_estimators=100,
        model=None,
        epistemic_model=None,
        aleatoric_model=None,
        degree=1,
        random_state=None,
        n_jobs=1,
        lambda_grid=None,
        aleatoric_on_residuals=True,
        include_epistemic_pred_feature=True,
        min_samples_leaf=10,
        xgb_tree_method="hist",
        mlp_max_iter=200,
        calibration_mode="split",
    ):
        valid_methods = {
            "additive",
            "clear",
            "clear-aleatoric",
            "clear-plus",
            "pcs",
            "pcs-plus",
            "studentized",
        }
        if method not in valid_methods:
            raise ValueError(
                f"method must be one of {sorted(valid_methods)}; got {method!r}."
            )
        self.method = method
        self.alpha_decimal = _decimal_alpha(alpha)
        self.alpha = float(self.alpha_decimal)

        # Candidate/calibration state shared by all presets.
        self.gamma = None
        self.beta = 0.0
        self.optimal_beta = 0.0
        self.optimal_lambda = None
        self.beta_grid = beta_grid
        self.beta_grid_ = None
        self.calibration_results_ = None
        self.best_pinball_loss_ = None
        self._calibration_alpha = None
        self._calibration_alpha_decimal = None

        if method.startswith("pcs") or method in {"additive", "studentized"}:
            if calibration_mode != "split":
                raise ValueError(
                    "calibration_mode is a CLEAR-only option; PCS behavior is "
                    "selected with calibrate(..., oob=True)."
                )
            self.calibration_mode = "split"
            qrf_names = {
                "qrf",
                "randomforestquantileregressor",
                "qxgb",
                "quantilexgb",
            }
            requested_clear_models = [model, epistemic_model, aleatoric_model]
            if any(
                str(value).lower() in qrf_names
                for value in requested_clear_models
                if value
            ):
                raise ValueError("QRF models are available only to CLEAR presets, never PCS.")
            if any(
                "quantile" in estimator.__class__.__name__.lower()
                for estimator in (base_models or {}).values()
            ):
                raise ValueError("QRF models are available only to CLEAR presets, never PCS.")

            if method in {"additive", "studentized"}:
                expected = method
                calibration_method = calibration_method or expected
                if calibration_method != expected:
                    raise ValueError(f"{method} requires {expected!r} calibration.")
                if gamma_policy != "score_quantile":
                    raise ValueError(
                        f"{method} uses exact score_quantile calibration; historical "
                        "policies are available only through compatibility presets."
                    )
                if (
                    method == "studentized"
                    and base_models is not None
                    and sd_estimator is None
                ):
                    raise ValueError(
                        "studentized fitted use requires an sd_estimator scale estimator."
                    )
            else:
                expected = (
                    "multiplicative_plus"
                    if method == "pcs-plus"
                    else "multiplicative"
                )
                calibration_method = calibration_method or expected
                if method == "pcs-plus" and calibration_method != "multiplicative_plus":
                    raise ValueError("pcs-plus requires multiplicative_plus calibration.")
                if method == "pcs" and calibration_method not in {
                    "multiplicative",
                    "additive",
                    "legacy_additive_binary",
                }:
                    raise ValueError(
                        "pcs supports multiplicative, additive, or "
                        "legacy_additive_binary calibration."
                    )
            if center not in {"median", "mean"}:
                raise ValueError("center must be 'median' or 'mean'.")
            if sd_estimator is not None and (
                n_boot is not None or len(base_models or {}) != 1
            ):
                raise ValueError(
                    "sd_estimator requires n_boot=None and exactly one base model."
                )

            self.base_models = copy.deepcopy(base_models or {})
            self.n_boot = n_boot
            self.quantile = self.alpha if quantile is None else quantile
            self.seed = seed
            self.calibration_method = calibration_method
            self.center = center
            self.density_estimator = density_estimator
            self.sd_estimator = sd_estimator
            self.gamma_min = float(gamma_min)
            self.gamma_max = float(gamma_max)
            self.calibration_tol = float(calibration_tol)
            valid_gamma_policies = {
                "score_quantile",
                "legacy_numpy_higher",
                "legacy_binary",
            }
            if gamma_policy not in valid_gamma_policies:
                raise ValueError(
                    "gamma_policy must be one of "
                    f"{sorted(valid_gamma_policies)}; got {gamma_policy!r}."
                )
            if (
                calibration_method == "multiplicative"
                and n_boot is None
                and len(base_models or {}) == 1
                and sd_estimator is None
            ):
                raise ValueError(
                    "Multiplicative PCS with n_boot=None and exactly one base model "
                    "has zero raw radii. Use bootstraps, multiple base models, an "
                    "sd_estimator, or additive calibration."
                )
            self.gamma_policy = gamma_policy
            self.beta_grid_size = 21 if beta_grid_size is None else int(beta_grid_size)
            if self.beta_grid_size <= 0:
                raise ValueError("beta_grid_size must be positive.")
            self.models = []
            self.oob_indices = []
            self.optimal_lambda = 1.0
            return

        # CLEAR/CLEAR+ fitted-component configuration.
        valid_calibration_modes = {"split", "oob"}
        if calibration_mode not in valid_calibration_modes:
            raise ValueError(
                "calibration_mode must be one of "
                f"{sorted(valid_calibration_modes)}; got {calibration_mode!r}."
            )
        self.calibration_mode = calibration_mode
        valid_gamma_policies = {"score_quantile", "legacy_numpy_higher"}
        if gamma_policy not in valid_gamma_policies:
            raise ValueError(
                "CLEAR gamma_policy must be one of "
                f"{sorted(valid_gamma_policies)}; got {gamma_policy!r}."
            )
        self.gamma_policy = gamma_policy
        self.calibration_method = "clear_conformal"
        self.n_bootstraps = int(n_bootstraps)
        self.n_estimators = int(n_estimators)
        self.model = "qrf" if model is None else model
        self.epistemic_model = epistemic_model
        self.aleatoric_model = aleatoric_model
        self.degree = int(degree)
        self.random_state = random_state
        self.n_jobs = int(n_jobs)
        self.lambdas = (
            np.array([1.0])
            if method == "clear-aleatoric"
            else (
                default_lambda_grid()
                if lambda_grid is None
                else np.sort(_prepare_explicit_grid(lambda_grid, "lambda_grid"))
            )
        )
        self.beta_grid_size = (
            (1 if method == "clear" else 21)
            if beta_grid_size is None
            else int(beta_grid_size)
        )
        if method in {"clear", "clear-aleatoric"}:
            if beta_grid is not None and np.any(np.asarray(beta_grid, dtype=float) != 0):
                raise ValueError(
                    f"{method} fixes beta at zero; use method='clear-plus' to tune beta."
                )
            self.beta_grid = np.array([0.0])
            self.beta_grid_size = 1
        self.aleatoric_on_residuals = bool(aleatoric_on_residuals)
        self.include_epistemic_pred_feature = bool(include_epistemic_pred_feature)
        self.min_samples_leaf = int(min_samples_leaf)
        self.xgb_tree_method = xgb_tree_method
        self.mlp_max_iter = int(mlp_max_iter)

        self.lower_q = self.alpha / 2
        self.upper_q = 1 - self.alpha / 2
        self.total_aleatoric_calib = None
        self.total_epistemic_calib = None
        self.total_beta_calib = None
        self.uncertainty_ratio_calib = None
        self.epistemic_bootstrap_indices_ = []
        self.epistemic_oob_indices_ = []
        self.aleatoric_bootstrap_indices_ = []
        self.aleatoric_oob_indices_ = []
        self.epistemic_oob_counts_ = None
        self.aleatoric_oob_counts_ = None
        self.oob_components_ = None
        self.oob_residual_targets_ = None
        self.aleatoric_residual_targets_ = None

        if self.n_bootstraps <= 0:
            raise ValueError("n_bootstraps must be positive.")
        if self.beta_grid_size <= 0:
            raise ValueError("beta_grid_size must be positive.")
        if np.any(self.lambdas < 0):
            raise ValueError("lambda_grid values must be nonnegative.")

    # Model factories live in the fitting mixin.


from ._fit import _FitMixin  # noqa: E402
from ._intervals import _IntervalMixin  # noqa: E402


class RegressionUQ(_FitMixin, _IntervalMixin, _RegressionBase):
    """Unified PCS, CLEAR, additive, and studentized regression intervals."""


__all__ = [
    "ExactConformalOrder",
    "RegressionUQ",
    "components_from_arrays",
    "default_lambda_grid",
    "exact_conformal_order",
    "pinball_loss",
    "two_sided_pinball_loss",
]
