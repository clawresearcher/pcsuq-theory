"""Calibration and prediction policies for :class:`RegressionUQ`."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone

from . import components as _component_contract
from .components import _normalize_component, _split_component_inputs
from .regression import (
    _conformal_quantile,
    _coverage_width,
    _decimal_alpha,
    _default_beta_grid,
    _legacy_numpy_higher_quantile,
    _prepare_explicit_grid,
    _required_scale_scores,
    _two_sided_pinball_loss,
    exact_conformal_order,
    two_sided_pinball_loss,
)


class _IntervalMixin:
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
        ep_med, ep_lo, ep_hi, epistemic = _component_contract._ordered_component(
            epistemic
        )
        zeros = np.zeros_like(ep_med)
        normalized = {"epistemic": epistemic}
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

        ep_med, ep_lo, ep_hi, epistemic = _component_contract._ordered_component(
            epistemic
        )
        al_med, al_lo, al_hi, aleatoric = _component_contract._ordered_component(
            aleatoric
        )

        if len(al_med) != len(ep_med):
            raise ValueError("epistemic and aleatoric components must have the same length.")

        al_left = np.maximum(al_med - al_lo, 0.0)
        al_right = np.maximum(al_hi - al_med, 0.0)
        ep_left = np.maximum(ep_med - ep_lo, 0.0)
        ep_right = np.maximum(ep_hi - ep_med, 0.0)
        if self.method == "clear-aleatoric":
            ep_left = np.zeros_like(ep_med)
            ep_right = np.zeros_like(ep_med)
        normalized = {"epistemic": epistemic, "aleatoric": aleatoric}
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
