"""Backward-compatible PCS import surface for :mod:`unified_uq`.

The implementation lives in ``RegressionUQ``.  ``PCS_Regression`` remains a
factory function so existing constructor/train/calibrate/predict call patterns
continue to return the one public implementation class.
"""

from unified_uq import (
    RegressionUQ,
    _calibrate_multiplicative,
    _calibrate_multiplicative_plus,
    _coverage_width,
    _get_predictions_regression,
    _multiplicative_plus_bounds,
    _quantile_intervals,
    pinball_loss,
    two_sided_pinball_loss,
)


def PCS_Regression(
    base_models,
    n_boot=None,
    alpha=0.1,
    quantile=None,
    seed=None,
    calibration_method="multiplicative",
    center="median",
    density_estimator=None,
    sd_estimator=None,
    beta_grid=None,
    beta_grid_size=21,
    gamma_min=1.0,
    gamma_max=1000.0,
    calibration_tol=1e-6,
    gamma_policy="score_quantile",
):
    """Construct PCS with exact direct-rank gamma by default.

    ``calibration_method="additive"`` maps to the exact additive policy;
    ``legacy_additive_binary`` retains the former bounded search. Set
    ``gamma_policy="legacy_binary"`` only for original-paper PCS parity.
    Historical ``multiplicative`` calls with ``sd_estimator`` remain PCS
    compatibility mode and retain the PCS ``gamma_min`` floor; use
    ``RegressionUQ(method="studentized")`` for the explicit no-floor policy.
    """
    if calibration_method == "additive":
        method = "additive"
    else:
        method = "pcs-plus" if calibration_method == "multiplicative_plus" else "pcs"
    return RegressionUQ(
        method=method,
        base_models=base_models,
        n_boot=n_boot,
        alpha=alpha,
        quantile=quantile,
        seed=seed,
        calibration_method=calibration_method,
        center=center,
        density_estimator=density_estimator,
        sd_estimator=sd_estimator,
        beta_grid=beta_grid,
        beta_grid_size=beta_grid_size,
        gamma_min=gamma_min,
        gamma_max=gamma_max,
        calibration_tol=calibration_tol,
        gamma_policy=gamma_policy,
    )


__all__ = [
    "PCS_Regression",
    "RegressionUQ",
    "_calibrate_multiplicative",
    "_calibrate_multiplicative_plus",
    "_coverage_width",
    "_get_predictions_regression",
    "_multiplicative_plus_bounds",
    "_quantile_intervals",
    "pinball_loss",
    "two_sided_pinball_loss",
]
