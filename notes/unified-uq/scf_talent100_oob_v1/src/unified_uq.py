"""Compositional PCS-UQ, PCS-UQ+, CLEAR, and CLEAR+ regression intervals.

Every primary preset constructs the same five arrays (center plus left/right
aleatoric and epistemic deviations) and uses one final bound equation.  The
presets differ only in component builders and calibration policy. PCS and
CLEAR use the same exact direct finite-sample score rank by default, while
explicit additive and studentized policies can consume fitted or precomputed
centers. Historical NumPy-higher and PCS bounded-binary policies remain named
compatibility modes.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_CEILING

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import AdaBoostRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import (
    ElasticNetCV as SklearnElasticNetCV,
    LassoCV as SklearnLassoCV,
    LinearRegression,
    QuantileRegressor,
    RidgeCV,
)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures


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


_COMPONENT_ALIASES = {
    "median": {
        "median",
        "med",
        "mid",
        "center",
        "centre",
        "prediction",
        "pred",
        "q50",
        "quantile50",
        "quantile05",
        "predictionquant05",
    },
    "lower": {
        "lower",
        "lo",
        "left",
        "lowerbound",
        "lowerbounds",
        "qlo",
        "q025",
        "q05",
        "quantile025",
        "quantile05lower",
        "predictionquant0025",
        "predictionquant005",
    },
    "upper": {
        "upper",
        "hi",
        "right",
        "upperbound",
        "upperbounds",
        "qhi",
        "q975",
        "q95",
        "quantile975",
        "quantile95",
        "predictionquant0975",
        "predictionquant095",
    },
}


def _clean_component_key(key):
    return "".join(ch for ch in str(key).lower() if ch.isalnum())


def _component_vector(values, name):
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    elif arr.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")
    return arr.astype(float, copy=False)


def _component_dict(median, lower, upper, label):
    out = {
        "median": _component_vector(median, f"{label}.median"),
        "lower": _component_vector(lower, f"{label}.lower"),
        "upper": _component_vector(upper, f"{label}.upper"),
    }
    n = len(out["median"])
    if len(out["lower"]) != n or len(out["upper"]) != n:
        raise ValueError(f"{label} component arrays must have the same length.")
    return out


def _lookup_component(mapping, target, label):
    cleaned = {_clean_component_key(key): value for key, value in mapping.items()}
    for alias in _COMPONENT_ALIASES[target]:
        if alias in cleaned:
            return cleaned[alias]
    raise ValueError(f"{label} component is missing a {target!r} array.")


def _normalize_component(component, label):
    if isinstance(component, dict):
        return _component_dict(
            _lookup_component(component, "median", label),
            _lookup_component(component, "lower", label),
            _lookup_component(component, "upper", label),
            label,
        )

    arr = np.asarray(component, dtype=float)
    if arr.ndim != 2:
        raise ValueError(
            f"{label} must be a dict with median/lower/upper or an (n, 3) "
            "array ordered as lower, median, upper."
        )
    if arr.shape[1] == 3:
        lower, median, upper = arr[:, 0], arr[:, 1], arr[:, 2]
    elif arr.shape[0] == 3:
        lower, median, upper = arr[0], arr[1], arr[2]
    else:
        raise ValueError(
            f"{label} array must have three component columns ordered as "
            "lower, median, upper."
        )
    return _component_dict(median, lower, upper, label)


def _minimum_preserve(left, right):
    """Return an existing ordered input object when elementwise min needs no edit."""
    if np.all(left <= right):
        return left
    if np.all(right <= left):
        return right
    return np.minimum(left, right)


def _maximum_preserve(left, right):
    """Return an existing ordered input object when elementwise max needs no edit."""
    if np.all(left >= right):
        return left
    if np.all(right >= left):
        return right
    return np.maximum(left, right)


def components_from_arrays(
    ep_median,
    ep_lower,
    ep_upper,
    al_median,
    al_lower,
    al_upper,
):
    """Build official-style external component dictionaries.

    The explicit argument order is median/lower/upper for each component. For
    raw official PCS interval arrays, pass columns ``[:, 1]``, ``[:, 0]``, and
    ``[:, 2]`` respectively.
    """

    return {
        "epistemic": _component_dict(ep_median, ep_lower, ep_upper, "epistemic"),
        "aleatoric": _component_dict(al_median, al_lower, al_upper, "aleatoric"),
    }


def _split_component_inputs(epistemic, aleatoric):
    if aleatoric is None and isinstance(epistemic, dict):
        cleaned = {_clean_component_key(key): value for key, value in epistemic.items()}
        if "epistemic" in cleaned and "aleatoric" in cleaned:
            return cleaned["epistemic"], cleaned["aleatoric"]
    if aleatoric is None:
        raise ValueError("aleatoric components must be provided.")
    return epistemic, aleatoric


def _penalized_cv_classes():
    try:
        from celer import ElasticNetCV as CelerElasticNetCV
        from celer import LassoCV as CelerLassoCV

        CelerLassoCV(cv=3, n_jobs=1)
        CelerElasticNetCV(cv=3, n_jobs=1)
        return CelerLassoCV, CelerElasticNetCV, "celer"
    except Exception:  # noqa: BLE001
        return SklearnLassoCV, SklearnElasticNetCV, "sklearn"


class RegressionUQ:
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

    # Model factories

    def _ep_kind(self):
        return str(self.epistemic_model or self.model).lower()

    def _al_kind(self):
        return str(self.aleatoric_model or self.model).lower()

    def _make_ep_model(self, seed):
        kind = self._ep_kind()
        if kind in {"linear", "ols", "linearregression"}:
            return LinearRegression(n_jobs=self.n_jobs)
        if kind in {"ridge", "ridgecv"}:
            return RidgeCV()
        if kind in {"lasso", "lassocv"}:
            LassoCV, _, _ = _penalized_cv_classes()
            return LassoCV(cv=3, n_jobs=self.n_jobs)
        if kind in {"elasticnet", "elasticnetcv"}:
            _, ElasticNetCV, _ = _penalized_cv_classes()
            return ElasticNetCV(cv=3, n_jobs=self.n_jobs)
        if kind == "poly":
            return Pipeline(
                [
                    ("poly", PolynomialFeatures(degree=self.degree, include_bias=True)),
                    ("lr", LinearRegression(n_jobs=self.n_jobs)),
                ]
            )
        if kind in {"rf", "randomforest", "randomforestregressor"}:
            return RandomForestRegressor(
                n_estimators=self.n_estimators,
                min_samples_leaf=5,
                max_features=0.33,
                n_jobs=self.n_jobs,
                random_state=seed,
            )
        if kind in {"extratrees", "extratreesregressor", "extra_trees"}:
            return ExtraTreesRegressor(
                n_estimators=self.n_estimators,
                min_samples_leaf=5,
                max_features=0.33,
                n_jobs=self.n_jobs,
                random_state=seed,
            )
        if kind in {"adaboost", "adaboostregressor", "ada"}:
            return AdaBoostRegressor(random_state=seed)
        if kind in {"qrf", "randomforestquantileregressor"}:
            from quantile_forest import RandomForestQuantileRegressor

            return RandomForestQuantileRegressor(
                n_estimators=self.n_estimators,
                default_quantiles=0.5,
                min_samples_leaf=self.min_samples_leaf,
                n_jobs=self.n_jobs,
                random_state=seed,
            )
        if kind in {"xgb", "xgboost"}:
            from xgboost import XGBRegressor

            return XGBRegressor(
                objective="reg:squarederror",
                n_estimators=self.n_estimators,
                tree_method=self.xgb_tree_method,
                n_jobs=self.n_jobs,
                random_state=seed,
            )
        if kind in {"qxgb", "quantilexgb"}:
            from xgboost import XGBRegressor

            return XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=0.5,
                n_estimators=self.n_estimators,
                tree_method=self.xgb_tree_method,
                min_child_weight=10,
                n_jobs=self.n_jobs,
                random_state=seed,
            )
        if kind in {"mlp", "mlpregressor"}:
            return MLPRegressor(
                hidden_layer_sizes=(64,),
                random_state=seed,
                max_iter=self.mlp_max_iter,
            )
        raise ValueError(f"Unsupported epistemic model: {kind}")

    def _make_al_model(self, q, seed):
        kind = self._al_kind()
        if kind in {"linear", "ols"}:
            return QuantileRegressor(quantile=q, alpha=1e-4, solver="highs")
        if kind == "poly":
            return Pipeline(
                [
                    ("poly", PolynomialFeatures(degree=self.degree, include_bias=True)),
                    ("qr", QuantileRegressor(quantile=q, alpha=1e-4, solver="highs")),
                ]
            )
        if kind in {
            "rf",
            "qrf",
            "randomforest",
            "randomforestquantileregressor",
        }:
            from quantile_forest import RandomForestQuantileRegressor

            return RandomForestQuantileRegressor(
                n_estimators=self.n_estimators,
                default_quantiles=q,
                min_samples_leaf=self.min_samples_leaf,
                n_jobs=self.n_jobs,
                random_state=seed,
            )
        if kind in {"xgb", "qxgb", "xgboost", "quantilexgb"}:
            from xgboost import XGBRegressor

            return XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=q,
                n_estimators=self.n_estimators,
                tree_method=self.xgb_tree_method,
                min_child_weight=10,
                n_jobs=self.n_jobs,
                random_state=seed,
            )
        if kind in {"gam", "qgam", "expectilegam"}:
            from pygam import ExpectileGAM

            return ExpectileGAM(expectile=q, n_splines=10, lam=0.6)
        raise ValueError(f"Unsupported aleatoric model: {kind}")

    # Training and prediction helpers

    def train(self, X, y, seed=None, verbose=False, loo_idx=None):
        """Fit the component models for the selected preset."""
        del verbose
        self.gamma = None
        self.beta = 0.0
        self.optimal_beta = 0.0
        self.optimal_lambda = (
            1.0
            if self.method.startswith("pcs") or self.method in {"additive", "studentized"}
            else None
        )
        self.beta_grid_ = None
        self.calibration_results_ = None
        self.best_pinball_loss_ = None
        self.calibration_summary_ = None
        self._calibration_alpha = None
        self._calibration_alpha_decimal = None
        if self.method.startswith("pcs") or self.method in {"additive", "studentized"}:
            if not self.base_models:
                raise ValueError(
                    f"{self.method} fitted use requires base_models; use "
                    "calibrate_from_center() for precomputed centers."
                )
            return self._train_pcs(X, y, seed=seed, loo_idx=loo_idx)
        if seed is not None or loo_idx is not None:
            raise ValueError("seed/loo_idx train overrides are PCS-only options.")
        return self._train_clear(X, y)

    def _train_pcs(self, X, y, seed=None, loo_idx=None):
        """Fit legacy PCS bootstrap models and retain their OOB indices."""
        seed = self.seed if seed is None else seed
        if seed is not None:
            np.random.seed(seed)
        self.models = []
        self.oob_indices = []

        if self.n_boot is None:
            X_fit, y_fit = X, y
            if loo_idx is not None:
                X_fit = np.delete(X_fit, loo_idx, axis=0)
                y_fit = np.delete(y_fit, loo_idx)
            for model in self.base_models.values():
                model_fitted = model.fit(X_fit, y_fit)
                self.models.append(model_fitted)
                self.oob_indices.append(None)
                if self.sd_estimator is not None:
                    preds = model_fitted.predict(X_fit)
                    self.sd_estimator.fit(X_fit, np.abs(y_fit - preds))
        else:
            n = len(X)
            for b in range(self.n_boot):
                np.random.seed(None if seed is None else seed + b)
                boot_idx = np.random.choice(np.arange(n), n, replace=True)
                oob_idx = np.setdiff1d(np.arange(n), boot_idx)
                if loo_idx is not None:
                    boot_idx = np.delete(boot_idx, np.where(boot_idx == loo_idx))
                    oob_idx = np.setdiff1d(oob_idx, [loo_idx])
                for model in self.base_models.values():
                    model_boot = clone(model)
                    self.models.append(model_boot.fit(X[boot_idx], y[boot_idx]))
                    self.oob_indices.append(oob_idx)
        return self

    def _compute_intervals(self, X, oob=False, quantile=None, center=None):
        """Legacy raw PCS (lower, center, upper) interval helper."""
        if not (
            self.method.startswith("pcs")
            or self.method in {"additive", "studentized"}
        ):
            raise RuntimeError(
                "_compute_intervals is available only for PCS/additive/studentized presets."
            )
        quantile = self.quantile if quantile is None else quantile
        center = self.center if center is None else center
        preds = _get_predictions_regression(
            X, self.models, self.oob_indices if oob else None
        )
        intervals = _quantile_intervals(preds, quantile, center=center)
        if self.density_estimator is not None:
            densities = np.exp(self.density_estimator.score_samples(X))
            left = intervals[:, 1] - intervals[:, 0]
            right = intervals[:, 2] - intervals[:, 1]
            intervals[:, 0] = intervals[:, 1] - left * np.sqrt(densities)
            intervals[:, 2] = intervals[:, 1] + right * np.sqrt(densities)
        if self.sd_estimator is not None:
            sds = np.abs(self.sd_estimator.predict(X))
            intervals[:, 0] = intervals[:, 1] - sds
            intervals[:, 2] = intervals[:, 1] + sds
        return intervals

    def _pcs_component_devs(self, X, oob=False, quantile=None, center=None):
        intervals = self._compute_intervals(
            X, oob=oob, quantile=quantile, center=center
        )
        mid = intervals[:, 1]
        zeros = np.zeros_like(mid)
        ep_left = mid - intervals[:, 0]
        ep_right = intervals[:, 2] - mid
        return mid, zeros, zeros, ep_left, ep_right

    def _attach_shared_bundle(self, bundle):
        required = (
            "alpha",
            "component_hashes",
            "center_calibration",
            "center_test",
            "epistemic_components",
            "assert_rows",
        )
        missing = [name for name in required if not hasattr(bundle, name)]
        if missing:
            raise ValueError(
                "bundle is not a fitted shared epistemic component artifact; "
                f"missing {missing}."
            )
        manifest = getattr(bundle, "benchmark_manifest", None)
        if manifest is not None:
            manifest.validate_bundle(bundle)
        if _decimal_alpha(bundle.alpha) != self.alpha_decimal:
            raise ValueError(
                f"Method alpha {self.alpha_decimal} does not match shared bundle "
                f"alpha {bundle.alpha}."
            )
        self.shared_component_bundle_ = bundle
        self.shared_component_hashes_ = dict(bundle.component_hashes)
        return bundle

    def train_aleatoric_from_bundle(
        self,
        X_train,
        bundle,
        *,
        ensure_oob_coverage=False,
        storage_mode="retain_models",
        X_test=None,
    ):
        """Fit only CLEAR's aleatoric collections from shared OOB residuals.

        ``ensure_oob_coverage`` is an explicit low-B smoke-test aid.  It
        deterministically assigns every row to be excluded from at least one
        bootstrap.  Production and historical callers retain literal iid
        bootstrap sampling through the default ``False`` value.
        """
        valid_storage_modes = {
            "retain_models",
            "predictions_only_model_discarding",
        }
        if storage_mode not in valid_storage_modes:
            raise ValueError(
                f"storage_mode must be one of {sorted(valid_storage_modes)}; "
                f"got {storage_mode!r}."
            )
        if storage_mode == "predictions_only_model_discarding" and X_test is None:
            raise ValueError("model-discarding aleatoric training requires X_test")
        if not self.method.startswith("clear"):
            raise ValueError(
                "train_aleatoric_from_bundle() applies only to CLEAR presets."
            )
        if not self.aleatoric_on_residuals:
            raise ValueError(
                "Shared-bundle CLEAR requires residual aleatoric targets from the "
                "literal shared OOB center."
            )
        bundle = self._attach_shared_bundle(bundle)
        X_train = bundle.assert_rows("train", X_train)
        center_train = bundle.center_train_oob
        residual_train = bundle.shared_residual_train
        if len(X_train) != len(center_train) or len(X_train) != len(residual_train):
            raise ValueError(
                "Training rows, shared OOB center, and shared residual targets must "
                "have the same length."
            )

        self.gamma = None
        self.beta = 0.0
        self.optimal_beta = 0.0
        self.optimal_lambda = None
        self.beta_grid_ = None
        self.calibration_results_ = None
        self.best_pinball_loss_ = None
        self.calibration_summary_ = None
        self.ep_models_ = []
        self.epistemic_fit_count_ = 0
        self.epistemic_bootstrap_indices_ = bundle.bootstrap_indices
        self.epistemic_oob_indices_ = tuple(
            np.flatnonzero(bundle.oob_mask[b])
            for b in range(bundle.n_bootstraps)
        )
        self.epistemic_oob_counts_ = bundle.oob_counts
        self.shared_center_train_oob_ = center_train
        self.shared_residual_train_ = residual_train
        self.aleatoric_residual_targets_ = residual_train
        self.aleatoric_training_features_ = self._aleatoric_features(
            X_train, center_train
        )
        if X_test is not None:
            X_test = bundle.assert_rows("test", X_test)
            center_test = bundle.center_test
            aleatoric_test_features = self._aleatoric_features(X_test, center_test)
        else:
            center_test = None
            aleatoric_test_features = None

        if self.random_state is None:
            raise ValueError(
                "Shared-bundle aleatoric training requires an explicit random_state."
            )
        root = np.random.SeedSequence(int(self.random_state))
        index_stream, estimator_stream = root.spawn(2)
        index_rng = np.random.default_rng(index_stream)
        estimator_rng = np.random.default_rng(estimator_stream)
        self.al_lower_models_ = []
        self.al_median_models_ = []
        self.al_upper_models_ = []
        self.aleatoric_bootstrap_indices_ = []
        self.aleatoric_oob_indices_ = []
        self.aleatoric_estimator_seeds_ = []
        self.aleatoric_forced_oob_coverage_ = bool(ensure_oob_coverage)
        self.aleatoric_storage_mode_ = storage_mode
        self.aleatoric_fit_count_ = 0
        if storage_mode == "predictions_only_model_discarding":
            shape_pool = (self.n_bootstraps, len(residual_train))
            compact_pool = {
                key: np.full(shape_pool, np.nan, dtype=np.float64)
                for key in ("lower", "median", "upper")
            }
            compact_test = {
                key: np.empty((self.n_bootstraps, len(X_test)), dtype=np.float64)
                for key in ("lower", "median", "upper")
            }
        for bootstrap_index in range(self.n_bootstraps):
            estimator_seed = int(estimator_rng.integers(0, 2**31 - 1))
            idx = index_rng.integers(
                0, len(residual_train), size=len(residual_train), dtype=np.int64
            )
            if ensure_oob_coverage:
                designated = np.arange(
                    bootstrap_index,
                    len(residual_train),
                    self.n_bootstraps,
                    dtype=np.int64,
                )
                forbidden = np.zeros(len(residual_train), dtype=bool)
                forbidden[designated] = True
                replace = forbidden[idx]
                while np.any(replace):
                    idx[replace] = index_rng.integers(
                        0,
                        len(residual_train),
                        size=int(np.count_nonzero(replace)),
                        dtype=np.int64,
                    )
                    replace = forbidden[idx]
            oob_idx = np.setdiff1d(np.arange(len(residual_train)), idx)
            self.aleatoric_estimator_seeds_.append(estimator_seed)
            self.aleatoric_bootstrap_indices_.append(idx)
            self.aleatoric_oob_indices_.append(oob_idx)
            bootstrap_pool = {}
            bootstrap_test = {}
            for key, store, q in (
                ("lower", self.al_lower_models_, self.lower_q),
                ("median", self.al_median_models_, 0.5),
                ("upper", self.al_upper_models_, self.upper_q),
            ):
                model = self._make_al_model(q, estimator_seed)
                model.fit(
                    self.aleatoric_training_features_[idx], residual_train[idx]
                )
                self.aleatoric_fit_count_ += 1
                if storage_mode == "retain_models":
                    store.append(model)
                else:
                    if len(oob_idx):
                        bootstrap_pool[key] = _as_vector(
                            model.predict(self.aleatoric_training_features_[oob_idx])
                        )
                    else:
                        bootstrap_pool[key] = np.empty(0, dtype=np.float64)
                    bootstrap_test[key] = _as_vector(
                        model.predict(aleatoric_test_features)
                    )
                    del model

            if storage_mode == "predictions_only_model_discarding":
                if len(oob_idx):
                    center_oob = center_train[oob_idx]
                    lower_oob = bootstrap_pool["lower"] + center_oob
                    median_oob = bootstrap_pool["median"] + center_oob
                    upper_oob = bootstrap_pool["upper"] + center_oob
                    compact_pool["lower"][bootstrap_index, oob_idx] = np.minimum(
                        lower_oob, median_oob
                    )
                    compact_pool["median"][bootstrap_index, oob_idx] = median_oob
                    compact_pool["upper"][bootstrap_index, oob_idx] = np.maximum(
                        upper_oob, median_oob
                    )
                lower_test = bootstrap_test["lower"] + center_test
                median_test = bootstrap_test["median"] + center_test
                upper_test = bootstrap_test["upper"] + center_test
                compact_test["lower"][bootstrap_index] = np.minimum(
                    lower_test, median_test
                )
                compact_test["median"][bootstrap_index] = median_test
                compact_test["upper"][bootstrap_index] = np.maximum(
                    upper_test, median_test
                )

        oob_mask = np.ones((self.n_bootstraps, len(residual_train)), dtype=bool)
        for b, indices in enumerate(self.aleatoric_bootstrap_indices_):
            oob_mask[b, np.unique(indices)] = False
        self.aleatoric_oob_mask_ = oob_mask
        if self.aleatoric_fit_count_ != 3 * self.n_bootstraps:
            raise AssertionError("aleatoric fit count does not equal 3*n_bootstraps")
        self.aleatoric_retained_model_count_ = sum(
            len(models)
            for models in (
                self.al_lower_models_,
                self.al_median_models_,
                self.al_upper_models_,
            )
        )

        if storage_mode == "predictions_only_model_discarding":
            for label, values in compact_test.items():
                if not np.all(np.isfinite(values)):
                    raise ValueError(
                        f"Aleatoric compact test {label} predictions are nonfinite"
                    )
            joint_finite = (
                np.isfinite(compact_pool["lower"])
                & np.isfinite(compact_pool["median"])
                & np.isfinite(compact_pool["upper"])
            )
            joint_predictions = np.where(
                joint_finite, compact_pool["median"], np.nan
            )
            self.aleatoric_oob_counts_ = np.sum(
                np.isfinite(joint_predictions), axis=0
            ).astype(int)
            self._require_complete_oob(
                joint_predictions, "Aleatoric", self.n_bootstraps
            )
            self._aleatoric_raw_oob_ = compact_pool
            self.aleatoric_raw_pool_oob_masked_ = compact_pool
            pool_median = np.nanmedian(compact_pool["median"], axis=0)
            pool_lower = np.nanmedian(compact_pool["lower"], axis=0)
            pool_upper = np.nanmedian(compact_pool["upper"], axis=0)
            self._compact_aleatoric_pool_components_ = {
                "median": pool_median,
                "lower": np.minimum(pool_lower, pool_median),
                "upper": np.maximum(pool_upper, pool_median),
            }
            self._aleatoric_raw_all_ = compact_test
            self.aleatoric_raw_test_ = compact_test
            test_median = np.median(compact_test["median"], axis=0)
            test_lower = np.median(compact_test["lower"], axis=0)
            test_upper = np.median(compact_test["upper"], axis=0)
            self._compact_aleatoric_test_components_ = {
                "median": test_median,
                "lower": np.minimum(test_lower, test_median),
                "upper": np.maximum(test_upper, test_median),
            }

        self.training_summary_ = {
            "alpha": self.alpha,
            "n_bootstraps": self.n_bootstraps,
            "model": self.model,
            "epistemic_model": "shared_bundle",
            "aleatoric_model": self._al_kind(),
            "aleatoric_on_residuals": True,
            "include_epistemic_pred_feature": self.include_epistemic_pred_feature,
            "calibration_mode": self.calibration_mode,
            "component_source": "shared_epistemic_bundle",
            "epistemic_fit_count": 0,
            "aleatoric_fit_count": self.aleatoric_fit_count_,
            "aleatoric_storage_mode": storage_mode,
            "aleatoric_retained_model_count": self.aleatoric_retained_model_count_,
            "two_stage_oob": self.calibration_mode == "oob",
            "strict_response_exclusion": False if self.calibration_mode == "oob" else None,
            "forced_oob_coverage_for_low_b_smoke": bool(ensure_oob_coverage),
            "shared_center_hash": self.shared_component_hashes_["center"],
            "shared_epistemic_hash": self.shared_component_hashes_["epistemic"],
        }
        return self

    def aleatoric_components_from_bundle(self, X, bundle, *, split):
        """Predict CLEAR aleatoric components around a bundle's exact center."""
        if not self.method.startswith("clear"):
            raise ValueError(
                "aleatoric_components_from_bundle() applies only to CLEAR presets."
            )
        bundle = self._attach_shared_bundle(bundle)
        X = bundle.assert_rows(split, X)
        center = bundle.center_for(split)
        split_name = str(split).lower()
        if getattr(self, "aleatoric_storage_mode_", None) == "predictions_only_model_discarding":
            if split_name in {
                "train", "training", "train_oob", "fit_pool",
                "fit_pool_oob", "oob",
            }:
                components = self._compact_aleatoric_pool_components_
            elif split_name == "test":
                components = self._compact_aleatoric_test_components_
            else:
                raise ValueError(
                    "model-discarding aleatoric components retain only pool and test"
                )
            setattr(self, f"shared_aleatoric_{split_name}_", components)
            return components
        if not hasattr(self, "al_lower_models_") or not self.al_lower_models_:
            raise RuntimeError(
                "Call train_aleatoric_from_bundle() before predicting aleatoric "
                "components."
            )
        if split_name in {"train", "training", "train_oob", "fit_pool", "fit_pool_oob", "oob"}:
            if self.calibration_mode != "oob":
                raise ValueError(
                    "OOB aleatoric pool components require calibration_mode='oob'."
                )
            median, lower, upper = self._predict_aleatoric_oob(X, center)
            self.aleatoric_raw_pool_oob_masked_ = self._aleatoric_raw_oob_
        else:
            median, lower, upper = self._predict_aleatoric(X, center)
            setattr(self, f"aleatoric_raw_{split_name}_", self._aleatoric_raw_all_)
        for name, values in (
            ("median", median),
            ("lower", lower),
            ("upper", upper),
        ):
            bad = np.flatnonzero(~np.isfinite(values))
            if bad.size:
                preview = ", ".join(map(str, bad[:10]))
                raise ValueError(
                    f"Shared-bundle aleatoric {name} predictions are nonfinite at "
                    f"row indices [{preview}]; core predictions may not be filtered."
                )
        components = {"median": median, "lower": lower, "upper": upper}
        crossed = np.flatnonzero(
            (components["lower"] > components["median"])
            | (components["median"] > components["upper"])
        )
        if crossed.size:
            raise ValueError(
                "Shared-bundle aleatoric components crossed after reduction at "
                f"row indices {crossed[:20].tolist()}."
            )
        setattr(self, f"shared_aleatoric_{split_name}_", components)
        return components

    def _train_clear(self, X, y):
        """Fit epistemic bootstrap models and aleatoric residual quantile models."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if X.ndim != 2 or len(X) != len(y):
            raise ValueError("CLEAR training X and y must have matching rows.")
        rng = np.random.default_rng(self.random_state)
        self.epistemic_oob_counts_ = None
        self.aleatoric_oob_counts_ = None
        self.oob_components_ = None
        self.oob_residual_targets_ = None

        self.ep_models_ = []
        self.epistemic_bootstrap_indices_ = []
        self.epistemic_oob_indices_ = []
        for _ in range(self.n_bootstraps):
            seed = int(rng.integers(0, 2**31 - 1))
            idx = rng.choice(len(y), size=len(y), replace=True)
            oob_idx = np.setdiff1d(np.arange(len(y)), idx)
            model = self._make_ep_model(seed)
            model.fit(X[idx], y[idx])
            self.ep_models_.append(model)
            self.epistemic_bootstrap_indices_.append(idx)
            self.epistemic_oob_indices_.append(oob_idx)

        if self.calibration_mode == "oob":
            fhat_train, ep_lower, ep_upper = self._predict_epistemic_oob(X)
            self.oob_epistemic_center_ = fhat_train
            self.oob_epistemic_lower_ = ep_lower
            self.oob_epistemic_upper_ = ep_upper
        else:
            fhat_train, _, _ = self._predict_epistemic(X)

        self.aleatoric_residual_targets_ = y - fhat_train
        if self.calibration_mode == "oob":
            self.oob_residual_targets_ = self.aleatoric_residual_targets_
        if self.aleatoric_on_residuals:
            y_al = self.aleatoric_residual_targets_
            X_al = self._aleatoric_features(X, fhat_train)
        else:
            y_al = y
            X_al = X

        self.al_lower_models_ = []
        self.al_median_models_ = []
        self.al_upper_models_ = []
        self.aleatoric_bootstrap_indices_ = []
        self.aleatoric_oob_indices_ = []
        for _ in range(self.n_bootstraps):
            seed = int(rng.integers(0, 2**31 - 1))
            idx = rng.choice(len(y_al), size=len(y_al), replace=True)
            oob_idx = np.setdiff1d(np.arange(len(y_al)), idx)
            self.aleatoric_bootstrap_indices_.append(idx)
            self.aleatoric_oob_indices_.append(oob_idx)
            for store, q in (
                (self.al_lower_models_, self.lower_q),
                (self.al_median_models_, 0.5),
                (self.al_upper_models_, self.upper_q),
            ):
                model = self._make_al_model(q, seed)
                model.fit(X_al[idx], y_al[idx])
                store.append(model)

        if self.calibration_mode == "oob":
            al_median, al_lower, al_upper = self._predict_aleatoric_oob(
                X, fhat_train
            )
            self.oob_aleatoric_median_ = al_median
            self.oob_aleatoric_lower_ = al_lower
            self.oob_aleatoric_upper_ = al_upper
            self.oob_components_ = {
                "center": fhat_train,
                "epistemic_lower": self.oob_epistemic_lower_,
                "epistemic_upper": self.oob_epistemic_upper_,
                "aleatoric_median": al_median,
                "aleatoric_lower": al_lower,
                "aleatoric_upper": al_upper,
                "aleatoric_left": np.maximum(al_median - al_lower, 0.0),
                "aleatoric_right": np.maximum(al_upper - al_median, 0.0),
                "epistemic_left": np.maximum(
                    fhat_train - self.oob_epistemic_lower_, 0.0
                ),
                "epistemic_right": np.maximum(
                    self.oob_epistemic_upper_ - fhat_train, 0.0
                ),
            }
            self._clear_train_X_ = X.copy()
            self._clear_train_y_ = y.copy()
        else:
            self.epistemic_oob_counts_ = None
            self.aleatoric_oob_counts_ = None
            self.oob_components_ = None

        self.training_summary_ = {
            "alpha": self.alpha,
            "n_bootstraps": self.n_bootstraps,
            "n_estimators": self.n_estimators,
            "model": self.model,
            "epistemic_model": self._ep_kind(),
            "aleatoric_model": self._al_kind(),
            "aleatoric_on_residuals": self.aleatoric_on_residuals,
            "include_epistemic_pred_feature": self.include_epistemic_pred_feature,
            "calibration_mode": self.calibration_mode,
            "mlp_max_iter": self.mlp_max_iter,
            "residual_mean": float(np.mean(y - fhat_train)),
            "residual_std": float(np.std(y - fhat_train)),
            "epistemic_oob_count_min": (
                int(np.min(self.epistemic_oob_counts_))
                if self.epistemic_oob_counts_ is not None
                else None
            ),
            "epistemic_oob_count_max": (
                int(np.max(self.epistemic_oob_counts_))
                if self.epistemic_oob_counts_ is not None
                else None
            ),
            "epistemic_oob_missing": (
                int(np.count_nonzero(self.epistemic_oob_counts_ == 0))
                if self.epistemic_oob_counts_ is not None
                else None
            ),
            "epistemic_oob_finite_rows": (
                int(np.count_nonzero(self.epistemic_oob_counts_ > 0))
                if self.epistemic_oob_counts_ is not None
                else None
            ),
            "aleatoric_oob_count_min": (
                int(np.min(self.aleatoric_oob_counts_))
                if self.aleatoric_oob_counts_ is not None
                else None
            ),
            "aleatoric_oob_count_max": (
                int(np.max(self.aleatoric_oob_counts_))
                if self.aleatoric_oob_counts_ is not None
                else None
            ),
            "aleatoric_oob_missing": (
                int(np.count_nonzero(self.aleatoric_oob_counts_ == 0))
                if self.aleatoric_oob_counts_ is not None
                else None
            ),
            "aleatoric_oob_finite_rows": (
                int(np.count_nonzero(self.aleatoric_oob_counts_ > 0))
                if self.aleatoric_oob_counts_ is not None
                else None
            ),
        }
        return self

    @staticmethod
    def _require_complete_oob(predictions, component_name, n_bootstraps):
        counts = np.sum(np.isfinite(predictions), axis=0).astype(int)
        missing = np.flatnonzero(counts == 0)
        if missing.size:
            preview = ", ".join(map(str, missing[:10]))
            raise RuntimeError(
                f"{component_name} OOB prediction coverage failed: {missing.size} "
                f"row(s) have zero finite OOB predictions (indices: {preview}). "
                f"Increase n_bootstraps above {n_bootstraps} or change the seed."
            )
        return counts

    def _predict_epistemic_oob(self, X):
        """Aggregate each training row over only epistemic fits excluding it."""
        predictions = np.full((self.n_bootstraps, len(X)), np.nan)
        for b, (model, oob_idx) in enumerate(
            zip(self.ep_models_, self.epistemic_oob_indices_)
        ):
            if len(oob_idx):
                predictions[b, oob_idx] = _as_vector(model.predict(X[oob_idx]))
        self.epistemic_oob_counts_ = np.sum(
            np.isfinite(predictions), axis=0
        ).astype(int)
        self._require_complete_oob(predictions, "Epistemic", self.n_bootstraps)
        median = np.nanmedian(predictions, axis=0)
        lower = np.nanquantile(
            predictions, self.lower_q, axis=0, method="higher"
        )
        upper = np.nanquantile(
            predictions, self.upper_q, axis=0, method="higher"
        )
        return median, np.minimum(lower, median), np.maximum(upper, median)

    def _predict_aleatoric_oob(self, X, epistemic_median):
        """Aggregate each training row over only aleatoric fits excluding it."""
        X_al = self._aleatoric_features(X, epistemic_median)
        shape = (self.n_bootstraps, len(X))
        lowers = np.full(shape, np.nan)
        medians = np.full(shape, np.nan)
        uppers = np.full(shape, np.nan)
        for b, oob_idx in enumerate(self.aleatoric_oob_indices_):
            if not len(oob_idx):
                continue
            X_oob = X_al[oob_idx]
            lower = _as_vector(self.al_lower_models_[b].predict(X_oob))
            median = _as_vector(self.al_median_models_[b].predict(X_oob))
            upper = _as_vector(self.al_upper_models_[b].predict(X_oob))
            if self.aleatoric_on_residuals:
                center_oob = epistemic_median[oob_idx]
                lower = lower + center_oob
                median = median + center_oob
                upper = upper + center_oob
            lowers[b, oob_idx] = np.minimum(lower, median)
            medians[b, oob_idx] = median
            uppers[b, oob_idx] = np.maximum(upper, median)

        joint_finite = np.isfinite(lowers) & np.isfinite(medians) & np.isfinite(uppers)
        joint_predictions = np.where(joint_finite, medians, np.nan)
        self.aleatoric_oob_counts_ = np.sum(
            np.isfinite(joint_predictions), axis=0
        ).astype(int)
        self._require_complete_oob(
            joint_predictions, "Aleatoric", self.n_bootstraps
        )
        self._aleatoric_raw_oob_ = {
            "lower": lowers,
            "median": medians,
            "upper": uppers,
        }
        median = np.nanmedian(medians, axis=0)
        lower = np.nanmedian(lowers, axis=0)
        upper = np.nanmedian(uppers, axis=0)
        return median, np.minimum(lower, median), np.maximum(upper, median)

    def _aleatoric_features(self, X, epistemic_median):
        if self.aleatoric_on_residuals and self.include_epistemic_pred_feature:
            return np.column_stack([X, np.asarray(epistemic_median, dtype=float).ravel()])
        return X

    def _predict_epistemic(self, X):
        if not hasattr(self, "ep_models_") or not self.ep_models_:
            raise RuntimeError("Call train() before predicting epistemic uncertainty.")
        X = np.asarray(X, dtype=float)
        preds = np.stack([_as_vector(model.predict(X)) for model in self.ep_models_])
        return _ensemble_bounds(preds, self.lower_q, self.upper_q)

    def _predict_aleatoric(self, X, epistemic_median=None):
        if not hasattr(self, "al_lower_models_") or not self.al_lower_models_:
            raise RuntimeError("Call train() before predicting aleatoric uncertainty.")
        X = np.asarray(X, dtype=float)
        if self.aleatoric_on_residuals and epistemic_median is None:
            epistemic_median, _, _ = self._predict_epistemic(X)
        if self.aleatoric_on_residuals:
            epistemic_median = np.asarray(epistemic_median, dtype=float).ravel()
        X_al = self._aleatoric_features(X, epistemic_median)

        lowers = np.stack([_as_vector(model.predict(X_al)) for model in self.al_lower_models_])
        medians = np.stack([_as_vector(model.predict(X_al)) for model in self.al_median_models_])
        uppers = np.stack([_as_vector(model.predict(X_al)) for model in self.al_upper_models_])
        if self.aleatoric_on_residuals:
            lowers = lowers + epistemic_median
            medians = medians + epistemic_median
            uppers = uppers + epistemic_median
        uppers = np.maximum(uppers, medians)
        lowers = np.minimum(lowers, medians)
        for label, values in (
            ("lower", lowers),
            ("median", medians),
            ("upper", uppers),
        ):
            bad = np.argwhere(~np.isfinite(values))
            if bad.size:
                raise ValueError(
                    f"Aleatoric model predictions for {label} are nonfinite at "
                    f"model,row pairs {bad[:20].tolist()}."
                )
        self._aleatoric_raw_all_ = {
            "lower": lowers,
            "median": medians,
            "upper": uppers,
        }
        median = np.median(medians, axis=0)
        lower = np.median(lowers, axis=0)
        upper = np.median(uppers, axis=0)
        return median, np.minimum(lower, median), np.maximum(upper, median)

    def _component_predictions(self, X):
        ep_med, ep_lo, ep_hi = self._predict_epistemic(X)
        al_med, al_lo, al_hi = self._predict_aleatoric(X, ep_med)
        return ep_med, ep_lo, ep_hi, al_med, al_lo, al_hi

    def _component_devs(self, X):
        ep_med, ep_lo, ep_hi, al_med, al_lo, al_hi = self._component_predictions(X)
        al_left = np.maximum(al_med - al_lo, 0.0)
        al_right = np.maximum(al_hi - al_med, 0.0)
        ep_left = np.maximum(ep_med - ep_lo, 0.0)
        ep_right = np.maximum(ep_hi - ep_med, 0.0)
        if self.method == "clear-aleatoric":
            ep_left = np.zeros_like(ep_med)
            ep_right = np.zeros_like(ep_med)
        return ep_med, al_left, al_right, ep_left, ep_right

    def _prepare_beta_grid(self, y_calib, center, al_left, al_right, ep_left, ep_right):
        if self.beta_grid is not None:
            grid = _prepare_explicit_grid(self.beta_grid, "beta_grid")
            if np.any(grid < 0):
                raise ValueError("beta_grid values must be nonnegative.")
            return np.sort(np.unique(np.concatenate(([0.0], grid))))

        base_left = al_left + np.max(self.lambdas) * ep_left
        base_right = al_right + np.max(self.lambdas) * ep_right
        return _default_beta_grid(
            y_calib,
            center,
            base_left,
            base_right,
            self.alpha,
            self.beta_grid_size,
        )

    def _combined_devs(self, lam, beta, al_left, al_right, ep_left, ep_right):
        return (
            al_left + lam * ep_left + beta,
            al_right + lam * ep_right + beta,
        )

    def _bounds(
        self, center, al_left, al_right, ep_left, ep_right, lam, beta, gamma
    ):
        """Apply the common compositional bound equation."""
        left_dev, right_dev = self._combined_devs(
            lam, beta, al_left, al_right, ep_left, ep_right
        )
        return (
            center - gamma * left_dev,
            center + gamma * right_dev,
            left_dev,
            right_dev,
        )

    def _pcs_gamma_for_candidate(
        self, y, center, al_left, al_right, ep_left, ep_right, beta
    ):
        """Apply the selected PCS scale policy to one beta candidate."""
        if self.gamma_policy in {"score_quantile", "legacy_numpy_higher"}:
            left_dev, right_dev = self._combined_devs(
                1.0, beta, al_left, al_right, ep_left, ep_right
            )
            scores = _required_scale_scores(y, center, left_dev, right_dev)
            quantile = (
                _conformal_quantile
                if self.gamma_policy == "score_quantile"
                else _legacy_numpy_higher_quantile
            )
            rank_alpha = (
                self._calibration_alpha_decimal
                if self.gamma_policy == "score_quantile"
                else self._calibration_alpha
            )
            return max(self.gamma_min, quantile(scores, rank_alpha))

        # Exact pre-score-quantile behavior retained for original-paper parity.
        left, right = self.gamma_min, self.gamma_max
        best_gamma = self.gamma_max
        target = 1 - self._calibration_alpha
        while right - left > self.calibration_tol:
            gamma = (left + right) / 2
            lower, upper, _, _ = self._bounds(
                center,
                al_left,
                al_right,
                ep_left,
                ep_right,
                1.0,
                beta,
                gamma,
            )
            coverage, _, _ = _coverage_width(y, lower, upper)
            if coverage >= target:
                best_gamma = gamma
                right = gamma
            else:
                left = gamma
        return best_gamma

    def _prepare_pcs_beta_grid(self, y, center, ep_left, ep_right):
        if self.beta_grid is None:
            return _default_beta_grid(
                y,
                center,
                ep_left,
                ep_right,
                self._calibration_alpha,
                self.beta_grid_size,
            )
        grid = _prepare_explicit_grid(self.beta_grid, "beta_grid")
        if np.any(grid < 0):
            raise ValueError("beta_grid values must be nonnegative.")
        return np.sort(np.unique(np.concatenate(([0.0], grid))))

    def _calibrate_pcs_from_devs(
        self,
        y_calib,
        components,
        *,
        calibration_alpha=None,
        source="external",
    ):
        """Calibrate PCS/PCS+ from already-computed component deviations."""
        if not self.method.startswith("pcs"):
            raise ValueError("PCS component calibration requires a PCS preset.")
        if self.calibration_method == "legacy_additive_binary":
            raise ValueError(
                "legacy_additive_binary requires fitted raw interval envelopes and "
                "cannot consume shared epistemic components."
            )
        self.gamma = None
        calibration_alpha = (
            self.alpha_decimal
            if calibration_alpha is None
            else _decimal_alpha(calibration_alpha)
        )
        self._calibration_alpha_decimal = calibration_alpha
        self._calibration_alpha = float(calibration_alpha)
        center_values, al_left, al_right, ep_left, ep_right = components
        y_values = np.asarray(y_calib, dtype=float).ravel()
        if len(y_values) != len(center_values):
            raise ValueError("Calibration y and component arrays must have the same length.")
        if len(y_values) == 0:
            raise ValueError("Calibration arrays must contain at least one value.")

        if self.calibration_method == "additive":
            if np.any(~np.isfinite(y_values)) or np.any(~np.isfinite(center_values)):
                raise ValueError("NaN or infinite additive calibration inputs are invalid.")
            self.calibration_scores_ = np.abs(y_values - center_values)
            order = exact_conformal_order(len(self.calibration_scores_), calibration_alpha)
            self.calibration_count_ = order.count
            self.calibration_rank_ = order.rank
            self.calibration_attainable_ = order.attainable
            self.gamma = _conformal_quantile(
                self.calibration_scores_, calibration_alpha
            )
            self.beta = 0.0
            self.beta_grid_ = np.array([0.0])
            self.calibration_results_ = None
            self.calibration_component_source_ = source
            return self.gamma

        grid = (
            np.array([0.0])
            if self.method == "pcs"
            else self._prepare_pcs_beta_grid(
                y_values, center_values, ep_left, ep_right
            )
        )
        results = []
        best = None
        for beta in grid:
            gamma = self._pcs_gamma_for_candidate(
                y_values,
                center_values,
                al_left,
                al_right,
                ep_left,
                ep_right,
                float(beta),
            )
            if np.isfinite(gamma):
                lower, upper, _, _ = self._bounds(
                    center_values,
                    al_left,
                    al_right,
                    ep_left,
                    ep_right,
                    1.0,
                    float(beta),
                    gamma,
                )
                coverage, width, n_valid = _coverage_width(
                    y_values, lower, upper
                )
                loss = two_sided_pinball_loss(
                    y_values, lower, upper, self._calibration_alpha
                )
                status = "ok" if np.isfinite(loss) else "nonfinite_loss"
            else:
                left_dev, right_dev = self._combined_devs(
                    1.0, float(beta), al_left, al_right, ep_left, ep_right
                )
                scores = _required_scale_scores(
                    y_values, center_values, left_dev, right_dev
                )
                valid = ~np.isnan(scores)
                coverage = (
                    float(np.mean(np.isfinite(scores[valid])))
                    if valid.any()
                    else 0.0
                )
                width = np.inf
                n_valid = int(valid.sum())
                loss = np.inf
                status = "unattainable"
            row = {
                "beta": float(beta),
                "gamma": float(gamma),
                "coverage": coverage,
                "mean_width": width,
                "pinball_loss": float(loss),
                "n_valid": n_valid,
                "status": status,
            }
            results.append(row)
            key = (row["pinball_loss"], row["mean_width"], row["beta"])
            if np.isfinite(row["pinball_loss"]) and (
                best is None or key < best[0]
            ):
                best = (key, row)

        self.beta_grid_ = np.asarray(grid, dtype=float)
        self.calibration_results_ = results
        self.calibration_component_source_ = source
        if best is None:
            self.gamma = None
            self.best_pinball_loss_ = np.inf
            raise RuntimeError(
                "PCS calibration failed: every beta candidate has infinite loss; "
                "the selected score quantile is unattainable with the required-side "
                "radii. For PCS+, include a positive beta candidate."
            )

        chosen = best[1]
        self.gamma = chosen["gamma"]
        self.beta = chosen["beta"]
        self.optimal_beta = self.beta
        self.optimal_lambda = 1.0
        self.best_pinball_loss_ = chosen["pinball_loss"]
        return self.gamma

    def _calibrate_pcs(
        self, X, y, oob=False, X_calib=None, y_calib=None, alpha=None,
        quantile=None, center=None
    ):
        if not self.models:
            raise RuntimeError("Call train before calibrate.")
        if (X_calib is None) != (y_calib is None):
            raise ValueError("Provide both X_calib and y_calib or neither.")
        if X_calib is None:
            X_calib, y_calib = X, y
        calibration_alpha = self.alpha_decimal if alpha is None else _decimal_alpha(alpha)
        components = self._pcs_component_devs(
            X_calib, oob=oob, quantile=quantile, center=center
        )

        if self.calibration_method == "legacy_additive_binary":
            self.gamma = None
            self._calibration_alpha_decimal = calibration_alpha
            self._calibration_alpha = float(calibration_alpha)
            raw = self._compute_intervals(
                X_calib, oob=oob, quantile=quantile, center=center
            )
            self.gamma = self._calibrate_additive(raw, y_calib)
            self.beta = 0.0
            self.beta_grid_ = np.array([0.0])
            self.calibration_results_ = None
            return self.gamma
        return self._calibrate_pcs_from_devs(
            y_calib,
            components,
            calibration_alpha=calibration_alpha,
            source="fitted_oob" if oob else "fitted",
        )

    def _calibrate_additive(self, intervals, y):
        """Legacy additive split-conformal coverage search."""
        lower, upper = intervals[:, 0], intervals[:, 2]
        target = 1 - self._calibration_alpha
        mask = ~np.isnan(lower) & ~np.isnan(upper)
        if mask.sum() == 0:
            return 0.0
        coverage = np.mean((y[mask] >= lower[mask]) & (y[mask] <= upper[mask]))
        if coverage >= target:
            return 0.0
        left, right = 0.0, np.max(y) - np.min(y)
        best_gamma = right
        while right - left > 1e-6:
            gamma = (left + right) / 2
            lb, ub = lower - gamma, upper + gamma
            mask = ~np.isnan(lb) & ~np.isnan(ub)
            coverage = (
                np.mean((y[mask] >= lb[mask]) & (y[mask] <= ub[mask]))
                if mask.sum()
                else 0.0
            )
            if coverage >= target:
                best_gamma = gamma
                right = gamma
            else:
                left = gamma
        return best_gamma

    @staticmethod
    def _strict_center_vector(values, name):
        arr = np.asarray(values, dtype=float)
        if arr.ndim == 0:
            arr = arr.reshape(1)
        elif arr.ndim != 1:
            raise ValueError(f"{name} must be a one-dimensional array.")
        if np.any(~np.isfinite(arr)):
            raise ValueError(f"{name} must contain only finite values; NaN is invalid.")
        return arr

    def calibrate_from_center(self, y_calib, center_calib, scale=None):
        """Calibrate explicit additive/studentized policies from fixed arrays."""
        if self.method not in {"additive", "studentized"}:
            raise ValueError(
                "calibrate_from_center() applies only to additive or studentized methods."
            )
        y = self._strict_center_vector(y_calib, "y_calib")
        center = self._strict_center_vector(center_calib, "center_calib")
        if len(y) != len(center):
            raise ValueError("Calibration y and center must have the same length.")
        if len(y) == 0:
            raise ValueError("Calibration arrays must contain at least one value.")

        self.gamma = None
        self._calibration_alpha = self.alpha
        self._calibration_alpha_decimal = self.alpha_decimal
        if self.method == "additive":
            if scale is not None:
                raise ValueError("scale is available only for the studentized method.")
            scores = np.abs(y - center)
        else:
            if scale is None:
                raise ValueError("studentized calibration requires scale.")
            scale_values = self._strict_center_vector(scale, "scale")
            if len(scale_values) != len(y):
                raise ValueError("Calibration y, center, and scale must have the same length.")
            if np.any(scale_values < 0):
                raise ValueError("studentized scale must be nonnegative.")
            scores = _required_scale_scores(
                y, center, scale_values, scale_values
            )

        self.calibration_scores_ = scores
        order = exact_conformal_order(len(scores), self.alpha_decimal)
        self.calibration_count_ = order.count
        self.calibration_rank_ = order.rank
        self.calibration_attainable_ = order.attainable
        q = _conformal_quantile(scores, self.alpha_decimal)
        if self.method == "studentized" and not np.isfinite(q):
            self.unattainable_gamma_ = q
            raise RuntimeError(
                "Studentized calibration is unattainable: the selected score is "
                "infinite, including when a positive residual requires zero scale."
            )
        self.gamma = q
        self.beta = 0.0
        self.optimal_beta = 0.0
        self.optimal_lambda = 1.0
        self.beta_grid_ = np.array([0.0])
        self.calibration_results_ = None
        return self.gamma

    def predict_from_center(self, center, scale=None):
        """Predict explicit additive/studentized intervals from fixed arrays."""
        if self.method not in {"additive", "studentized"}:
            raise ValueError(
                "predict_from_center() applies only to additive or studentized methods."
            )
        if self.gamma is None:
            raise RuntimeError("Call calibrate_from_center() before predict_from_center().")
        center_values = self._strict_center_vector(center, "center")
        if self.method == "additive":
            if scale is not None:
                raise ValueError("scale is available only for the studentized method.")
            radius = np.full(len(center_values), self.gamma, dtype=float)
        else:
            if scale is None:
                raise ValueError("studentized prediction requires scale.")
            scale_values = self._strict_center_vector(scale, "scale")
            if len(scale_values) != len(center_values):
                raise ValueError("Prediction center and scale must have the same length.")
            if np.any(scale_values < 0):
                raise ValueError("studentized scale must be nonnegative.")
            radius = self.gamma * scale_values
        return np.column_stack([center_values - radius, center_values + radius])

    def fit_studentized_scale_from_bundle(self, X_train, bundle, sd_estimator=None):
        """Fit one caller-supplied scale learner on absolute shared residuals."""
        if self.method != "studentized":
            raise ValueError(
                "fit_studentized_scale_from_bundle() requires method='studentized'."
            )
        bundle = self._attach_shared_bundle(bundle)
        X_train = bundle.assert_rows("train", X_train)
        estimator = self.sd_estimator if sd_estimator is None else sd_estimator
        if estimator is None:
            raise ValueError("A caller-supplied sd_estimator is required.")
        targets = np.abs(bundle.shared_residual_train)
        if len(X_train) != len(targets):
            raise ValueError(
                "Scale training rows must match shared_residual_train length."
            )
        fitted = clone(estimator)
        fitted.fit(X_train, targets)
        self.sd_estimator = fitted
        self.fitted_sd_estimator_ = fitted
        self.scale_fit_targets_ = targets.copy()
        self.scale_fit_targets_.setflags(write=False)
        self.shared_residual_train_ = bundle.shared_residual_train
        return self

    def _studentized_scale_from_bundle(self, X, bundle, split):
        if self.method != "studentized":
            raise ValueError("Bundle scale prediction requires method='studentized'.")
        if not hasattr(self, "fitted_sd_estimator_"):
            raise RuntimeError(
                "Call fit_studentized_scale_from_bundle() before bundle calibration "
                "or prediction."
            )
        X = bundle.assert_rows(split, X)
        raw = self._strict_center_vector(
            self.fitted_sd_estimator_.predict(X), f"raw_scale_{split}"
        )
        scale = np.abs(raw)
        setattr(self, f"raw_scale_{split}_", raw)
        setattr(self, f"scale_{split}_", scale)
        return scale

    def calibrate_from_bundle(self, y_calib, bundle, *, X=None, aleatoric=None):
        """Calibrate the selected policy from one literal shared bundle."""
        bundle = self._attach_shared_bundle(bundle)
        if self.method.startswith("pcs"):
            return self.calibrate_from_components(
                y_calib, bundle.epistemic_components("calibration")
            )
        if self.method.startswith("clear"):
            if aleatoric is None:
                if X is None:
                    raise ValueError(
                        "CLEAR bundle calibration requires shared aleatoric "
                        "components or calibration X rows."
                    )
                aleatoric = self.aleatoric_components_from_bundle(
                    X, bundle, split="calibration"
                )
            return self.calibrate_from_components(
                y_calib,
                bundle.epistemic_components("calibration"),
                aleatoric,
            )
        if self.method == "additive":
            return self.calibrate_from_center(y_calib, bundle.center_calibration)
        if X is None:
            raise ValueError(
                "Studentized bundle calibration requires calibration X rows for "
                "the fitted scale estimator."
            )
        scale = self._studentized_scale_from_bundle(X, bundle, "calibration")
        return self.calibrate_from_center(
            y_calib, bundle.center_calibration, scale=scale
        )

    def calibrate_oob_from_bundle(self, y_pool, bundle, *, X=None, aleatoric=None):
        """Calibrate a named all-OOB policy on the bundle's full fit pool."""
        bundle = self._attach_shared_bundle(bundle)
        if getattr(bundle, "protocol_mode", None) != "oob":
            raise ValueError(
                "calibrate_oob_from_bundle() requires a full-pool OOB bundle."
            )
        if self.method == "studentized":
            raise ValueError("Studentized methods are not part of the aligned OOB pilot.")
        if self.method.startswith("pcs"):
            return self.calibrate_from_components(
                y_pool, bundle.epistemic_components("train_oob")
            )
        if self.method.startswith("clear"):
            if aleatoric is None:
                if X is None:
                    raise ValueError(
                        "CLEAR OOB calibration requires the shared aleatoric OOB "
                        "components or exact fit-pool X rows."
                    )
                aleatoric = self.aleatoric_components_from_bundle(
                    X, bundle, split="train_oob"
                )
            return self.calibrate_from_components(
                y_pool,
                bundle.epistemic_components("train_oob"),
                aleatoric,
            )
        return self.calibrate_from_center(y_pool, bundle.center_train_oob)

    def predict_from_bundle(
        self,
        bundle,
        *,
        X=None,
        aleatoric=None,
        return_mid=False,
        return_components=False,
    ):
        """Evaluate the selected calibrated policy on a bundle's test arrays."""
        bundle = self._attach_shared_bundle(bundle)
        if self.method.startswith("pcs"):
            return self.predict_from_components(
                bundle.epistemic_components("test"),
                return_mid=return_mid,
                return_components=return_components,
            )
        if self.method.startswith("clear"):
            if aleatoric is None:
                if X is None:
                    raise ValueError(
                        "CLEAR bundle prediction requires shared aleatoric "
                        "components or test X rows."
                    )
                aleatoric = self.aleatoric_components_from_bundle(
                    X, bundle, split="test"
                )
            return self.predict_from_components(
                bundle.epistemic_components("test"),
                aleatoric,
                return_mid=return_mid,
                return_components=return_components,
            )
        if self.method == "additive":
            intervals = self.predict_from_center(bundle.center_test)
            return (intervals, bundle.center_test) if return_mid else intervals
        if X is None:
            raise ValueError(
                "Studentized bundle prediction requires test X rows for the fitted "
                "scale estimator."
            )
        scale = self._studentized_scale_from_bundle(X, bundle, "test")
        intervals = self.predict_from_center(bundle.center_test, scale=scale)
        return (intervals, bundle.center_test) if return_mid else intervals

    # Calibration and prediction

    def _pcs_devs_from_epistemic(self, epistemic):
        epistemic = _normalize_component(epistemic, "epistemic")
        ep_med = epistemic["median"]
        ep_lo = _minimum_preserve(epistemic["lower"], ep_med)
        ep_hi = _maximum_preserve(epistemic["upper"], ep_med)
        zeros = np.zeros_like(ep_med)
        normalized = {
            "epistemic": {"median": ep_med, "lower": ep_lo, "upper": ep_hi}
        }
        return (
            ep_med,
            zeros,
            zeros,
            np.maximum(ep_med - ep_lo, 0.0),
            np.maximum(ep_hi - ep_med, 0.0),
            normalized,
        )

    def _component_devs_from_components(self, epistemic, aleatoric):
        epistemic, aleatoric = _split_component_inputs(epistemic, aleatoric)
        epistemic = _normalize_component(epistemic, "epistemic")
        aleatoric = _normalize_component(aleatoric, "aleatoric")

        ep_med = epistemic["median"]
        ep_lo = _minimum_preserve(epistemic["lower"], ep_med)
        ep_hi = _maximum_preserve(epistemic["upper"], ep_med)
        al_med = aleatoric["median"]
        al_lo = _minimum_preserve(aleatoric["lower"], al_med)
        al_hi = _maximum_preserve(aleatoric["upper"], al_med)

        if len(al_med) != len(ep_med):
            raise ValueError("epistemic and aleatoric components must have the same length.")

        al_left = np.maximum(al_med - al_lo, 0.0)
        al_right = np.maximum(al_hi - al_med, 0.0)
        ep_left = np.maximum(ep_med - ep_lo, 0.0)
        ep_right = np.maximum(ep_hi - ep_med, 0.0)
        if self.method == "clear-aleatoric":
            ep_left = np.zeros_like(ep_med)
            ep_right = np.zeros_like(ep_med)
        normalized = {
            "epistemic": {"median": ep_med, "lower": ep_lo, "upper": ep_hi},
            "aleatoric": {"median": al_med, "lower": al_lo, "upper": al_hi},
        }
        return ep_med, al_left, al_right, ep_left, ep_right, normalized

    def _calibrate_from_devs(self, y, ep_med, al_left, al_right, ep_left, ep_right, source):
        self.gamma = None
        self._calibration_alpha = self.alpha
        y = np.asarray(y, dtype=float).ravel()
        ep_med = np.asarray(ep_med, dtype=float).ravel()
        al_left = np.asarray(al_left, dtype=float).ravel()
        al_right = np.asarray(al_right, dtype=float).ravel()
        ep_left = np.asarray(ep_left, dtype=float).ravel()
        ep_right = np.asarray(ep_right, dtype=float).ravel()
        n = len(y)
        if any(len(arr) != n for arr in (ep_med, al_left, al_right, ep_left, ep_right)):
            raise ValueError("Calibration y and component deviations must have the same length.")

        beta_grid = self._prepare_beta_grid(y, ep_med, al_left, al_right, ep_left, ep_right)
        self.beta_grid_ = beta_grid
        self.conformal_level_ = min((1 - self.alpha) * (1 + 1 / len(y)), 1.0)
        self.calibration_component_source_ = source

        best_key = None
        best_row = None
        results = []

        for beta in beta_grid:
            for lam in self.lambdas:
                left_dev, right_dev = self._combined_devs(
                    lam, beta, al_left, al_right, ep_left, ep_right
                )
                scores = _required_scale_scores(y, ep_med, left_dev, right_dev)
                quantile = (
                    _conformal_quantile
                    if self.gamma_policy == "score_quantile"
                    else _legacy_numpy_higher_quantile
                )
                gamma = quantile(scores, self.alpha_decimal)
                if np.isfinite(gamma):
                    lower, upper, _, _ = self._bounds(
                        ep_med,
                        al_left,
                        al_right,
                        ep_left,
                        ep_right,
                        lam,
                        beta,
                        gamma,
                    )
                    coverage, width, n_valid = _coverage_width(y, lower, upper)
                    loss = _two_sided_pinball_loss(y, lower, upper, self.alpha)
                    status = "ok" if np.isfinite(loss) else "nonfinite_loss"
                else:
                    valid = ~np.isnan(scores)
                    coverage = (
                        float(np.mean(np.isfinite(scores[valid])))
                        if valid.any()
                        else 0.0
                    )
                    width = np.inf
                    n_valid = int(valid.sum())
                    loss = np.inf
                    status = "unattainable"
                row = {
                    "lambda": float(lam),
                    "beta": float(beta),
                    "gamma": float(gamma),
                    "coverage": float(coverage),
                    "mean_width": float(width),
                    "pinball_loss": float(loss),
                    "n_valid": int(n_valid),
                    "status": status,
                }
                results.append(row)

                key = (row["pinball_loss"],)
                if np.isfinite(row["pinball_loss"]) and (
                    best_key is None or key < best_key
                ):
                    best_key = key
                    best_row = row

        self.calibration_results_ = results
        if best_row is None:
            self.best_pinball_loss_ = np.inf
            raise RuntimeError(
                "CLEAR calibration failed: every lambda/beta candidate is "
                "unattainable or has infinite loss."
            )

        self.optimal_lambda = best_row["lambda"]
        self.beta = best_row["beta"]
        self.optimal_beta = best_row["beta"]
        self.gamma = best_row["gamma"]
        selected_left, selected_right = self._combined_devs(
            self.optimal_lambda,
            self.beta,
            al_left,
            al_right,
            ep_left,
            ep_right,
        )
        self.calibration_scores_ = _required_scale_scores(
            y, ep_med, selected_left, selected_right
        )
        self.best_pinball_loss_ = best_row["pinball_loss"]

        self.total_aleatoric_calib = self.gamma * float(np.mean(al_left + al_right))
        self.total_epistemic_calib = (
            self.gamma * self.optimal_lambda * float(np.mean(ep_left + ep_right))
        )
        self.total_beta_calib = self.gamma * 2 * self.beta
        denom = float(np.mean(al_left + al_right))
        self.uncertainty_ratio_calib = (
            self.optimal_lambda * float(np.mean(ep_left + ep_right)) / denom
            if denom > 0
            else np.inf
        )
        self.calibration_summary_ = {
            "calibration_mode": (
                "oob" if source == "fitted_oob" else "split"
            ),
            "component_source": source,
            "n_rows": n,
            "n_finite_component_rows": int(
                np.count_nonzero(
                    np.isfinite(ep_med)
                    & np.isfinite(al_left)
                    & np.isfinite(al_right)
                    & np.isfinite(ep_left)
                    & np.isfinite(ep_right)
                )
            ),
            "n_missing_component_rows": int(
                np.count_nonzero(
                    ~(
                        np.isfinite(ep_med)
                        & np.isfinite(al_left)
                        & np.isfinite(al_right)
                        & np.isfinite(ep_left)
                        & np.isfinite(ep_right)
                    )
                )
            ),
            "lambda": self.optimal_lambda,
            "beta": self.beta,
            "gamma": self.gamma,
        }
        return self

    def calibrate(
        self,
        X,
        y,
        oob=None,
        X_calib=None,
        y_calib=None,
        alpha=None,
        quantile=None,
        center=None,
    ):
        """Calibrate with the selected preset's explicit gamma policy."""
        if self.method in {"additive", "studentized"}:
            if (X_calib is None) != (y_calib is None):
                raise ValueError("Provide both X_calib and y_calib or neither.")
            if X_calib is not None:
                X, y = X_calib, y_calib
            if not self.models:
                raise RuntimeError("Call train before calibrate.")
            if alpha is not None:
                self.alpha_decimal = _decimal_alpha(alpha)
                self.alpha = float(self.alpha_decimal)
            raw = self._compute_intervals(
                X, oob=bool(oob), quantile=quantile, center=center
            )
            center_values = raw[:, 1]
            scale_values = (
                None
                if self.method == "additive"
                else np.abs(np.asarray(self.sd_estimator.predict(X), dtype=float).ravel())
            )
            return self.calibrate_from_center(y, center_values, scale=scale_values)
        if self.method.startswith("pcs"):
            return self._calibrate_pcs(
                X,
                y,
                oob=oob,
                X_calib=X_calib,
                y_calib=y_calib,
                alpha=alpha,
                quantile=quantile,
                center=center,
            )
        if X_calib is not None or y_calib is not None or alpha is not None:
            raise ValueError("PCS calibration overrides are not available for CLEAR.")
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        if self.calibration_mode == "split":
            if oob is True:
                raise ValueError(
                    "CLEAR was trained with calibration_mode='split'; OOB "
                    "calibration is a mode mismatch. Retrain with "
                    "calibration_mode='oob'."
                )
            ep_med, al_left, al_right, ep_left, ep_right = self._component_devs(X)
            source = "fitted"
        else:
            if oob is False:
                raise ValueError(
                    "CLEAR was trained with calibration_mode='oob'; split "
                    "calibration is a mode mismatch. Omit oob or pass oob=True."
                )
            if not hasattr(self, "_clear_train_X_") or self.oob_components_ is None:
                raise RuntimeError("Call train() in OOB mode before calibrate().")
            if (
                X.shape != self._clear_train_X_.shape
                or y.shape != self._clear_train_y_.shape
                or not np.array_equal(X, self._clear_train_X_)
                or not np.array_equal(y, self._clear_train_y_)
            ):
                raise ValueError(
                    "OOB CLEAR calibration must receive the same training pool, "
                    "in the same row order, that was supplied to train()."
                )
            components = self.oob_components_
            ep_med = components["center"]
            al_left = components["aleatoric_left"]
            al_right = components["aleatoric_right"]
            ep_left = components["epistemic_left"]
            ep_right = components["epistemic_right"]
            source = "fitted_oob"
        return self._calibrate_from_devs(
            y,
            ep_med,
            al_left,
            al_right,
            ep_left,
            ep_right,
            source=source,
        )

    def calibrate_from_components(self, y_calib, epistemic, aleatoric=None):
        """Calibrate PCS or CLEAR from official-style external components."""
        if self.method.startswith("pcs"):
            if aleatoric is not None:
                raise ValueError("PCS external calibration accepts epistemic components only.")
            ep_med, al_left, al_right, ep_left, ep_right, normalized = (
                self._pcs_devs_from_epistemic(epistemic)
            )
            self.external_components_calib_ = normalized
            return self._calibrate_pcs_from_devs(
                y_calib,
                (ep_med, al_left, al_right, ep_left, ep_right),
                source="external",
            )
        if not self.method.startswith("clear"):
            raise ValueError(
                "External components apply only to PCS or CLEAR methods."
            )
        ep_med, al_left, al_right, ep_left, ep_right, normalized = (
            self._component_devs_from_components(epistemic, aleatoric)
        )
        self.external_components_calib_ = normalized
        return self._calibrate_from_devs(
            y_calib,
            ep_med,
            al_left,
            al_right,
            ep_left,
            ep_right,
            source="external",
        )

    def _predict_from_devs(
        self,
        ep_med,
        al_left,
        al_right,
        ep_left,
        ep_right,
        return_mid=False,
        return_components=False,
    ):
        if self.gamma is None:
            raise RuntimeError("Call calibrate() before predict().")
        ep_med = np.asarray(ep_med, dtype=float).ravel()
        al_left = np.asarray(al_left, dtype=float).ravel()
        al_right = np.asarray(al_right, dtype=float).ravel()
        ep_left = np.asarray(ep_left, dtype=float).ravel()
        ep_right = np.asarray(ep_right, dtype=float).ravel()
        lower, upper, left_dev, right_dev = self._bounds(
            ep_med,
            al_left,
            al_right,
            ep_left,
            ep_right,
            self.optimal_lambda,
            self.beta,
            self.gamma,
        )
        intervals = np.column_stack([lower, upper])

        outputs = [intervals]
        if return_mid:
            outputs.append(ep_med)
        if return_components:
            outputs.append(
                {
                    "center": ep_med,
                    "aleatoric_left": al_left,
                    "aleatoric_right": al_right,
                    "epistemic_left": ep_left,
                    "epistemic_right": ep_right,
                    "combined_left": left_dev,
                    "combined_right": right_dev,
                    "lambda": self.optimal_lambda,
                    "beta": self.beta,
                    "gamma": self.gamma,
                }
            )
        if len(outputs) == 1:
            return intervals
        return tuple(outputs)

    def predict(
        self,
        X,
        alpha=None,
        quantile=None,
        center=None,
        return_mid=False,
        return_components=False,
    ):
        """Return calibrated intervals from the selected component builder."""
        if (
            self.method.startswith("clear")
            and isinstance(alpha, (bool, np.bool_))
            and quantile is None
            and center is None
            and not return_mid
        ):
            # Historical CLEAR accepted predict(X, return_mid) positionally.
            return_mid = bool(alpha)
            alpha = None
        if alpha is not None:
            raise ValueError(
                "predict(alpha=...) cannot change a calibrated interval. "
                "Recalibrate at the desired alpha before predicting."
            )
        if self.gamma is None:
            raise RuntimeError("Call calibrate() before predict().")
        if self.method in {"additive", "studentized"}:
            raw = self._compute_intervals(X, quantile=quantile, center=center)
            mid = raw[:, 1]
            scale_values = (
                None
                if self.method == "additive"
                else np.abs(np.asarray(self.sd_estimator.predict(X), dtype=float).ravel())
            )
            intervals = self.predict_from_center(mid, scale=scale_values)
            if return_components:
                components = {
                    "center": mid,
                    "scale": scale_values,
                    "gamma": self.gamma,
                }
                if return_mid:
                    return intervals, mid, components
                return intervals, components
            return (intervals, mid) if return_mid else intervals
        if self.method.startswith("pcs"):
            if self.calibration_method == "additive":
                raw = self._compute_intervals(X, quantile=quantile, center=center)
                mid = raw[:, 1]
                intervals = np.column_stack([mid - self.gamma, mid + self.gamma])
                return (intervals, mid) if return_mid else intervals
            if self.calibration_method == "legacy_additive_binary":
                raw = self._compute_intervals(X, quantile=quantile, center=center)
                lower = raw[:, 0] - self.gamma
                mid = raw[:, 1]
                upper = raw[:, 2] + self.gamma
                intervals = np.column_stack([lower, upper])
                return (intervals, mid) if return_mid else intervals
            components = self._pcs_component_devs(
                X, oob=False, quantile=quantile, center=center
            )
            return self._predict_from_devs(
                *components,
                return_mid=return_mid,
                return_components=return_components,
            )
        X = np.asarray(X, dtype=float)
        ep_med, al_left, al_right, ep_left, ep_right = self._component_devs(X)
        return self._predict_from_devs(
            ep_med,
            al_left,
            al_right,
            ep_left,
            ep_right,
            return_mid=return_mid,
            return_components=return_components,
        )

    def predict_from_components(
        self,
        epistemic,
        aleatoric=None,
        return_mid=False,
        return_components=False,
    ):
        """Return calibrated intervals from PCS or CLEAR external components."""
        if self.method.startswith("pcs"):
            if aleatoric is not None:
                raise ValueError("PCS external prediction accepts epistemic components only.")
            ep_med, al_left, al_right, ep_left, ep_right, normalized = (
                self._pcs_devs_from_epistemic(epistemic)
            )
            self.external_components_predict_ = normalized
            return self._predict_from_devs(
                ep_med,
                al_left,
                al_right,
                ep_left,
                ep_right,
                return_mid=return_mid,
                return_components=return_components,
            )
        if not self.method.startswith("clear"):
            raise ValueError(
                "External components apply only to PCS or CLEAR methods."
            )
        ep_med, al_left, al_right, ep_left, ep_right, normalized = (
            self._component_devs_from_components(epistemic, aleatoric)
        )
        self.external_components_predict_ = normalized
        return self._predict_from_devs(
            ep_med,
            al_left,
            al_right,
            ep_left,
            ep_right,
            return_mid=return_mid,
            return_components=return_components,
        )
