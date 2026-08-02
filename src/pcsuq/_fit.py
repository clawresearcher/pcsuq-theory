"""Estimator construction and component fitting for :class:`RegressionUQ`."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, QuantileRegressor, RidgeCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from .regression import (
    _as_vector,
    _decimal_alpha,
    _ensemble_bounds,
    _get_predictions_regression,
    _penalized_cv_classes,
    _quantile_intervals,
)


class _FitMixin:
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
