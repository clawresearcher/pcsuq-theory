import copy
import numpy as np
from sklearn.base import clone


def _get_predictions_regression(X, models, oob_indices=None):
    """
    Collect predictions from an ensemble of models.

    If oob_indices is provided, each element is an array of indices on which the
    corresponding model is allowed to predict (OOB setting). Predictions for
    other points are left as NaN so they are ignored by nan-aware quantiles.
    """
    n_samples = len(X)
    preds = np.full((n_samples, len(models)), np.nan)
    for i, model in enumerate(models):
        if oob_indices is None or oob_indices[i] is None:
            preds[:, i] = model.predict(X)
        else:
            idx = np.asarray(oob_indices[i], dtype=int)
            if idx.size == 0:
                continue
            preds[idx, i] = model.predict(X[idx])
    return preds


def _quantile_intervals(preds, quantile, center="median"):
    """Return lower / center / upper quantiles row-wise (nan-aware)."""
    assert center in ["median", "mean"]
    lower = np.nanquantile(preds, quantile / 2, axis=1)
    if center == "median":
        mid = np.nanquantile(preds, 0.5, axis=1)
    else:
        mid = np.nanmean(preds, axis=1)
    upper = np.nanquantile(preds, 1 - quantile / 2, axis=1)
    return np.stack([lower, mid, upper], axis=1)


def _calibrate_multiplicative(intervals, y_calib, alpha, tol=1e-6, gamma_min=1.0, gamma_max=1000.0):
    """
    Binary search for the smallest gamma that achieves target coverage.
    Multiplicative expands around the median.
    """
    lower, median, upper = intervals[:, 0], intervals[:, 1], intervals[:, 2]
    left, right = gamma_min, gamma_max
    best_gamma = gamma_max
    target = 1 - alpha

    while right - left > tol:
        gamma = (left + right) / 2
        lb = median - gamma * (median - lower)
        ub = median + gamma * (upper - median)
        mask = ~np.isnan(lb) & ~np.isnan(ub)
        if mask.sum() == 0:
            coverage = 0.0
        else:
            coverage = np.mean((y_calib[mask] >= lb[mask]) & (y_calib[mask] <= ub[mask]))

        if coverage >= target:
            best_gamma = gamma
            right = gamma
        else:
            left = gamma

    return best_gamma


def _calibrate_additive(intervals, y_calib, alpha, step_size=1e-6):
    """
    Binary search for the smallest additive gamma that achieves target coverage.
    """
    lower, upper = intervals[:, 0], intervals[:, 2]
    target = 1 - alpha

    mask = ~np.isnan(lower) & ~np.isnan(upper)
    if mask.sum() == 0:
        return 0.0

    coverage = np.mean((y_calib[mask] >= lower[mask]) & (y_calib[mask] <= upper[mask]))
    if coverage >= target:
        return 0.0

    left, right = 0.0, np.max(y_calib) - np.min(y_calib)
    best_gamma = right

    while right - left > step_size:
        gamma = (left + right) / 2
        lb = lower - gamma
        ub = upper + gamma
        mask = ~np.isnan(lb) & ~np.isnan(ub)
        if mask.sum() == 0:
            coverage = 0.0
        else:
            coverage = np.mean((y_calib[mask] >= lb[mask]) & (y_calib[mask] <= ub[mask]))

        if coverage >= target:
            best_gamma = gamma
            right = gamma
        else:
            left = gamma

    return best_gamma


class PCS_Regression:
    """
    Regression prediction intervals with bootstrap ensembles and optional OOB calibration.
    """

    def __init__(
        self,
        base_models,
        n_boot=None,
        alpha=0.1,
        quantile=None,
        seed=None,
        calibration_method="multiplicative",
        center="median",
        density_estimator=None,
        sd_estimator=None,
    ):
        """
        Args:
            base_models: dict of model_name -> estimator
            n_boot: number of bootstrap replicates; if None, use each base model once
            alpha: target error rate (two-sided)
            quantile: two-sided tail mass used for raw prediction quantiles.
                If None, defaults to alpha.
            seed: optional random seed
            calibration_method: 'multiplicative' or 'additive'
            center: 'median' (default) or 'mean' for interval center.
        """
        self.base_models = copy.deepcopy(base_models)
        self.n_boot = n_boot
        self.alpha = alpha
        self.quantile = quantile if quantile is not None else alpha
        self.seed = seed
        assert calibration_method in ["multiplicative", "additive"]
        self.calibration_method = calibration_method
        assert center in ["median", "mean"]
        self.center = center
        self.density_estimator = density_estimator # assumed to be fitted already
        self.models = []
        self.oob_indices = []
        self.gamma = 1.0
        self.sd_estimator = sd_estimator
        if self.sd_estimator is not None:
            assert n_boot is None
            assert len(base_models) == 1

    def train(self, X, y, seed=None, verbose=False, loo_idx=None):
        """
        Fit bootstrap clones of each base model.

        Stores per-model OOB indices when bootstrapping so calibrate(oob=True)
        can use only out-of-bag predictions.

        If loo_idx is provided, use it to leave out one point from the training data
        (for experiments pertaining to stability)
        """
        if seed is None:
            seed = self.seed
        if seed is not None:
            np.random.seed(seed)

        self.models = []
        self.oob_indices = []

        if self.n_boot is None:
            for _, model in self.base_models.items():
                if loo_idx is not None:
                    X = np.delete(X, loo_idx, axis=0)
                    y = np.delete(y, loo_idx)
                model_fitted = model.fit(X, y)
                self.models.append(model_fitted)
                self.oob_indices.append(None)
                if self.sd_estimator is not None:
                    preds = model_fitted.predict(X)
                    self.sd_estimator.fit(X, np.abs(y - preds))
        else:
            for b in range(self.n_boot):
                n = len(X)
                np.random.seed(seed+b)
                boot_idx = np.random.choice(np.arange(n), n, replace=True)
                oob_idx = np.setdiff1d(np.arange(n), boot_idx)
                if loo_idx is not None:
                    # boot_idx = np.setdiff1d(boot_idx, [loo_idx])
                    # boot_idx = np.delete(boot_idx, loo_idx)
                    # all elements of boot_idx that are not loo_idx
                    boot_idx = np.delete(boot_idx, np.where(boot_idx == loo_idx))
                    oob_idx = np.setdiff1d(oob_idx, [loo_idx])
                X_boot, y_boot = X[boot_idx], y[boot_idx]

                for _, model in self.base_models.items():

                    model_boot = clone(model)
                    self.models.append(model_boot.fit(X_boot, y_boot))
                    self.oob_indices.append(oob_idx)

        return self

    def _compute_intervals(self, X, oob=False, quantile=None, center=None):
        """Internal helper to build raw (lower, center, upper) intervals."""
        if quantile is None:
            quantile = self.quantile
        if center is None:
            center = self.center
        preds = _get_predictions_regression(
            X,
            self.models,
            self.oob_indices if oob else None,
        )
        intervals = _quantile_intervals(preds, quantile, center=center)
        if self.density_estimator is not None:
            densities = np.exp(self.density_estimator.score_samples(X))
            # print(densities)
            interval_lower = intervals[:, 1] - intervals[:, 0]
            interval_upper = intervals[:, 2] - intervals[:, 1]
            intervals[:, 0] = intervals[:, 1] - interval_lower * np.sqrt(densities)
            intervals[:, 2] = intervals[:, 1] + interval_upper * np.sqrt(densities)
        if self.sd_estimator is not None:
            sds = np.maximum(self.sd_estimator.predict(X), 0)
            intervals[:, 0] = intervals[:, 1] - sds
            intervals[:, 2] = intervals[:, 1] + sds
        return intervals

    def calibrate(self, X, y, oob=False, X_calib=None, y_calib=None, alpha=None, quantile=None, center=None):
        """
        Learn a calibration gamma using either OOB or standard predictions.

        If X_calib/y_calib are not provided, calibration uses X/y.
        """
        if not self.models:
            raise RuntimeError("Call train before calibrate.")
        if (X_calib is None) != (y_calib is None):
            raise ValueError("Provide both X_calib and y_calib or neither.")
        if alpha is None:
            alpha = self.alpha
        if quantile is None:
            quantile = self.quantile
        if center is None:
            center = self.center
        if X_calib is None:
            X_calib, y_calib = X, y

        intervals = self._compute_intervals(X_calib, oob=oob, quantile=quantile, center=center)

        if self.calibration_method == "multiplicative":
            self.gamma = _calibrate_multiplicative(intervals, y_calib, alpha)
        else:
            self.gamma = _calibrate_additive(intervals, y_calib, alpha)

        return self.gamma

    def predict(self, X, alpha=None, quantile=None, center=None, return_mid=False):
        """
        Produce calibrated prediction intervals on new data.
        Calibration always uses all models (no OOB restriction at prediction time).
        """
        if alpha is None:
            alpha = self.alpha
        if quantile is None:
            quantile = self.quantile
        if center is None:
            center = self.center
        intervals = self._compute_intervals(X, oob=False, quantile=quantile, center=center)
        lower, mid, upper = intervals[:, 0], intervals[:, 1], intervals[:, 2]

        if self.calibration_method == "multiplicative":
            lower = mid - self.gamma * (mid - lower)
            upper = mid + self.gamma * (upper - mid)
        else:
            lower = lower - self.gamma
            upper = upper + self.gamma

        if return_mid:
            return np.column_stack([lower, upper]), mid
        else:
            return np.column_stack([lower, upper])
