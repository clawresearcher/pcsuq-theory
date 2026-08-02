"""Backward-compatible CLEAR import surface for :mod:`unified_uq`."""

import numpy as np

from unified_uq import (
    RegressionUQ,
    _as_vector,
    _conformal_quantile,
    _legacy_numpy_higher_quantile,
    _coverage_width,
    _ensemble_bounds,
    _pinball_loss,
    _two_sided_pinball_loss,
    components_from_arrays,
    default_lambda_grid,
    pinball_loss,
    two_sided_pinball_loss,
)


def CLEAR_Regression(
    alpha=0.1,
    n_bootstraps=30,
    n_estimators=100,
    model="qrf",
    epistemic_model=None,
    aleatoric_model=None,
    degree=1,
    random_state=None,
    n_jobs=1,
    lambda_grid=None,
    beta_grid=None,
    beta_grid_size=1,
    aleatoric_on_residuals=True,
    include_epistemic_pred_feature=True,
    min_samples_leaf=10,
    xgb_tree_method="hist",
    mlp_max_iter=200,
    calibration_mode="split",
    gamma_policy="score_quantile",
):
    """Construct a CLEAR-configured :class:`unified_uq.RegressionUQ`.

    The historical constructor represented CLEAR+ by supplying a nontrivial
    beta search.  That convention is translated into the explicit unified
    preset here.
    """
    explicit_nonzero_beta = beta_grid is not None and np.any(
        np.asarray(beta_grid, dtype=float) != 0
    )
    method = (
        "clear-plus"
        if explicit_nonzero_beta or (beta_grid is None and beta_grid_size > 1)
        else "clear"
    )
    return RegressionUQ(
        method=method,
        alpha=alpha,
        n_bootstraps=n_bootstraps,
        n_estimators=n_estimators,
        model=model,
        epistemic_model=epistemic_model,
        aleatoric_model=aleatoric_model,
        degree=degree,
        random_state=random_state,
        n_jobs=n_jobs,
        lambda_grid=lambda_grid,
        calibration_mode=calibration_mode,
        gamma_policy=gamma_policy,
        beta_grid=beta_grid,
        beta_grid_size=beta_grid_size,
        aleatoric_on_residuals=aleatoric_on_residuals,
        include_epistemic_pred_feature=include_epistemic_pred_feature,
        min_samples_leaf=min_samples_leaf,
        xgb_tree_method=xgb_tree_method,
        mlp_max_iter=mlp_max_iter,
    )


__all__ = [
    "CLEAR_Regression",
    "RegressionUQ",
    "_as_vector",
    "_conformal_quantile",
    "_legacy_numpy_higher_quantile",
    "_coverage_width",
    "_ensemble_bounds",
    "_pinball_loss",
    "_two_sided_pinball_loss",
    "components_from_arrays",
    "default_lambda_grid",
    "pinball_loss",
    "two_sided_pinball_loss",
]
