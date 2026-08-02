"""Acceptance tests for the in-memory shared center/epistemic layer."""

import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import BaseEstimator, RegressorMixin

from component_bundle import SharedEpistemicBundle, fit_shared_epistemic_bundle
from unified_uq import RegressionUQ


class CountingSeedRegressor(BaseEstimator, RegressorMixin):
    """Tiny cloneable center learner with process-wide fit accounting."""

    fit_calls = 0

    def __init__(self, random_state=None, nonfinite_split_size=None):
        self.random_state = random_state
        self.nonfinite_split_size = nonfinite_split_size

    def fit(self, X, y):
        type(self).fit_calls += 1
        self.X_fit_ = np.asarray(X, dtype=float).copy()
        self.y_fit_ = np.asarray(y, dtype=float).copy()
        self.offset_ = float(np.mean(self.y_fit_)) + 1e-6 * float(
            0 if self.random_state is None else self.random_state
        )
        return self

    def predict(self, X):
        values = self.offset_ + 0.05 * np.asarray(X, dtype=float)[:, 0]
        if self.nonfinite_split_size == len(X):
            values = values.copy()
            values[0] = np.nan
        return values


class RecordingAleatoricRegressor(BaseEstimator, RegressorMixin):
    fit_calls = 0
    fits = []

    def __init__(self, quantile=0.5, random_state=None):
        self.quantile = quantile
        self.random_state = random_state

    def fit(self, X, y):
        type(self).fit_calls += 1
        self.X_fit_ = np.asarray(X, dtype=float).copy()
        self.y_fit_ = np.asarray(y, dtype=float).copy()
        type(self).fits.append((self.X_fit_, self.y_fit_))
        self.value_ = float(np.mean(self.y_fit_) + (self.quantile - 0.5))
        return self

    def predict(self, X):
        return np.full(len(X), self.value_, dtype=float)


class RecordingScaleRegressor(BaseEstimator, RegressorMixin):
    fit_calls = 0

    def __init__(self, value=1.0):
        self.value = value

    def fit(self, X, y):
        type(self).fit_calls += 1
        self.X_fit_ = np.asarray(X, dtype=float).copy()
        self.y_fit_ = np.asarray(y, dtype=float).copy()
        return self

    def predict(self, X):
        return np.full(len(X), self.value, dtype=float)


def shared_fixture(*, estimator=None, indices=None, seeds=None):
    X_train = np.arange(16.0).reshape(8, 2) / 10
    y_train = 0.4 + 0.8 * X_train[:, 0] - 0.2 * X_train[:, 1]
    X_calib = np.arange(20.0, 40.0).reshape(10, 2) / 10
    X_test = np.arange(40.0, 52.0).reshape(6, 2) / 10
    if indices is None:
        indices = np.array(
            [
                [0, 0, 1, 1, 2, 2, 3, 3],
                [4, 4, 5, 5, 6, 6, 7, 7],
                [0, 0, 2, 2, 4, 4, 6, 6],
                [1, 1, 3, 3, 5, 5, 7, 7],
            ],
            dtype=np.int32,
        )
    if seeds is None:
        seeds = np.array([11, 23, 37, 41], dtype=np.int64)
    bundle = fit_shared_epistemic_bundle(
        X_train,
        y_train,
        X_calib,
        X_test,
        center_estimator=estimator or CountingSeedRegressor(),
        alpha="0.2",
        n_bootstraps=4,
        seed=1729,
        bootstrap_indices=indices,
        estimator_seeds=seeds,
    )
    return bundle, X_train, y_train, X_calib, X_test


class SharedEpistemicBundleTests(unittest.TestCase):
    def setUp(self):
        CountingSeedRegressor.fit_calls = 0
        RecordingAleatoricRegressor.fit_calls = 0
        RecordingAleatoricRegressor.fits = []
        RecordingScaleRegressor.fit_calls = 0

    def test_explicit_indices_seeds_are_literal_and_global_rng_is_unchanged(self):
        indices = np.array(
            [
                [0, 0, 1, 1, 2, 2, 3, 3],
                [4, 4, 5, 5, 6, 6, 7, 7],
                [0, 0, 2, 2, 4, 4, 6, 6],
                [1, 1, 3, 3, 5, 5, 7, 7],
            ],
            dtype=np.int32,
        )
        seeds = np.array([101, 202, 303, 404], dtype=np.uint32)
        np.random.seed(9381)
        before = np.random.get_state()
        bundle, *_ = shared_fixture(indices=indices, seeds=seeds)
        after = np.random.get_state()

        self.assertIsInstance(bundle, SharedEpistemicBundle)
        self.assertEqual(bundle.bootstrap_indices.dtype, indices.dtype)
        self.assertEqual(bundle.estimator_seeds.dtype, seeds.dtype)
        self.assertEqual(bundle.bootstrap_indices.tobytes(), indices.tobytes())
        self.assertEqual(bundle.estimator_seeds.tobytes(), seeds.tobytes())
        self.assertEqual(before[0], after[0])
        assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])
        self.assertEqual(
            [model.random_state for model in bundle.fitted_center_models],
            seeds.tolist(),
        )

    def test_raw_predictions_reconstruct_every_center_radius_and_residual(self):
        bundle, _, y_train, _, _ = shared_fixture()
        expected_mask = np.ones_like(bundle.oob_mask, dtype=bool)
        for b, idx in enumerate(bundle.bootstrap_indices):
            expected_mask[b, np.unique(idx)] = False
        assert_array_equal(bundle.oob_mask, expected_mask)
        assert_array_equal(bundle.oob_counts, expected_mask.sum(axis=0))
        assert_array_equal(
            bundle.raw_train_oob_masked,
            np.where(expected_mask, bundle.raw_train_all, np.nan),
        )

        train_center = np.nanmedian(bundle.raw_train_oob_masked, axis=0)
        train_lower = np.nanquantile(
            bundle.raw_train_oob_masked, 0.1, axis=0, method="higher"
        )
        train_upper = np.nanquantile(
            bundle.raw_train_oob_masked, 0.9, axis=0, method="higher"
        )
        train_lower = np.minimum(train_lower, train_center)
        train_upper = np.maximum(train_upper, train_center)
        assert_array_equal(bundle.center_train_oob, train_center)
        assert_array_equal(bundle.lower_train_oob, train_lower)
        assert_array_equal(bundle.upper_train_oob, train_upper)
        assert_array_equal(bundle.epistemic_left_train_oob, train_center - train_lower)
        assert_array_equal(bundle.epistemic_right_train_oob, train_upper - train_center)

        for raw, center, lower, upper, left, right in (
            (
                bundle.raw_calibration,
                bundle.center_calibration,
                bundle.lower_calibration,
                bundle.upper_calibration,
                bundle.epistemic_left_calibration,
                bundle.epistemic_right_calibration,
            ),
            (
                bundle.raw_test,
                bundle.center_test,
                bundle.lower_test,
                bundle.upper_test,
                bundle.epistemic_left_test,
                bundle.epistemic_right_test,
            ),
        ):
            expected_center = np.median(raw, axis=0)
            expected_lower = np.minimum(
                np.quantile(raw, 0.1, axis=0, method="higher"), expected_center
            )
            expected_upper = np.maximum(
                np.quantile(raw, 0.9, axis=0, method="higher"), expected_center
            )
            assert_array_equal(center, expected_center)
            assert_array_equal(lower, expected_lower)
            assert_array_equal(upper, expected_upper)
            assert_array_equal(left, expected_center - expected_lower)
            assert_array_equal(right, expected_upper - expected_center)

        self.assertGreater(bundle.oob_counts.min(), 0)
        assert_array_equal(
            bundle.shared_residual_train,
            y_train - bundle.center_train_oob,
        )
        self.assertIn("center", bundle.component_hashes)
        self.assertIn("epistemic", bundle.component_hashes)
        self.assertEqual(len(bundle.config_hash), 64)

    def test_zero_oob_count_fails_with_row_and_count_diagnostics(self):
        bad_indices = np.tile(np.arange(8, dtype=np.int64), (4, 1))
        with self.assertRaisesRegex(
            RuntimeError, r"zero.*OOB|OOB.*zero|indices.*0|counts"
        ):
            shared_fixture(indices=bad_indices)

    def test_input_row_and_nonfinite_prediction_failures_are_diagnostic(self):
        X = np.ones((8, 2))
        y = np.ones(8)
        kwargs = dict(
            center_estimator=CountingSeedRegressor(),
            alpha=0.2,
            n_bootstraps=4,
            seed=1,
        )
        with self.assertRaisesRegex(ValueError, "train.*rows|matching rows"):
            fit_shared_epistemic_bundle(X, y[:-1], X, X, **kwargs)
        with self.assertRaisesRegex(ValueError, "features|columns"):
            fit_shared_epistemic_bundle(X, y, np.ones((3, 3)), X, **kwargs)
        with self.assertRaisesRegex(ValueError, "finite|NaN"):
            bad = X.copy()
            bad[0, 0] = np.inf
            fit_shared_epistemic_bundle(bad, y, X, X, **kwargs)
        with self.assertRaisesRegex(ValueError, "prediction.*finite|nonfinite"):
            covered_indices = np.array(
                [
                    [0, 0, 1, 1, 2, 2, 3, 3],
                    [4, 4, 5, 5, 6, 6, 7, 7],
                    [0, 0, 2, 2, 4, 4, 6, 6],
                    [1, 1, 3, 3, 5, 5, 7, 7],
                ]
            )
            fit_shared_epistemic_bundle(
                X,
                y,
                np.ones((3, 2)),
                np.ones((2, 2)),
                center_estimator=CountingSeedRegressor(nonfinite_split_size=3),
                alpha=0.2,
                n_bootstraps=4,
                seed=1,
                bootstrap_indices=covered_indices,
            )


class SharedPolicyAdapterTests(unittest.TestCase):
    def setUp(self):
        CountingSeedRegressor.fit_calls = 0
        RecordingAleatoricRegressor.fit_calls = 0
        RecordingAleatoricRegressor.fits = []
        RecordingScaleRegressor.fit_calls = 0

    def _fit_shared_aleatoric(self, bundle, X_train, X_calib, X_test):
        producer = RegressionUQ(
            method="clear",
            alpha="0.2",
            n_bootstraps=3,
            model="linear",
            random_state=55,
            lambda_grid=[1.0],
            beta_grid=[0.0],
        )
        producer._make_al_model = (
            lambda q, seed: RecordingAleatoricRegressor(q, seed)
        )
        producer.train_aleatoric_from_bundle(X_train, bundle)
        al_calib = producer.aleatoric_components_from_bundle(
            X_calib, bundle, split="calibration"
        )
        al_test = producer.aleatoric_components_from_bundle(
            X_test, bundle, split="test"
        )
        return producer, al_calib, al_test

    def test_fit_once_evaluate_six_and_share_literal_epistemic_artifact(self):
        bundle, X_train, _, X_calib, X_test = shared_fixture()
        self.assertEqual(CountingSeedRegressor.fit_calls, 4)
        producer, al_calib, al_test = self._fit_shared_aleatoric(
            bundle, X_train, X_calib, X_test
        )
        y_calib = bundle.center_calibration + np.linspace(-0.8, 0.8, 10)

        pcs = RegressionUQ(method="pcs", alpha="0.2", gamma_min=0.0)
        pcs_plus = RegressionUQ(
            method="pcs-plus",
            alpha="0.2",
            gamma_min=0.0,
            beta_grid=[0.0],
        )
        clear = producer
        clear_plus = RegressionUQ(
            method="clear-plus",
            alpha="0.2",
            lambda_grid=[1.0],
            beta_grid=[0.0],
        )
        additive = RegressionUQ(method="additive", alpha="0.2")
        studentized = RegressionUQ(method="studentized", alpha="0.2")

        pcs.calibrate_from_bundle(y_calib, bundle)
        pcs_plus.calibrate_from_bundle(y_calib, bundle)
        clear.calibrate_from_bundle(y_calib, bundle, aleatoric=al_calib)
        clear_plus.calibrate_from_bundle(y_calib, bundle, aleatoric=al_calib)
        additive.calibrate_from_bundle(y_calib, bundle)
        studentized.fit_studentized_scale_from_bundle(
            X_train, bundle, RecordingScaleRegressor(1.0)
        )
        studentized.calibrate_from_bundle(y_calib, bundle, X=X_calib)

        outputs = (
            pcs.predict_from_bundle(bundle),
            pcs_plus.predict_from_bundle(bundle),
            clear.predict_from_bundle(bundle, aleatoric=al_test),
            clear_plus.predict_from_bundle(bundle, aleatoric=al_test),
            additive.predict_from_bundle(bundle),
            studentized.predict_from_bundle(bundle, X=X_test),
        )
        self.assertTrue(all(values.shape == (len(X_test), 2) for values in outputs))
        self.assertEqual(CountingSeedRegressor.fit_calls, 4)
        for policy in (pcs, pcs_plus, clear, clear_plus, additive, studentized):
            self.assertIs(policy.shared_component_bundle_, bundle)
            self.assertEqual(
                policy.shared_component_hashes_["center"],
                bundle.component_hashes["center"],
            )
        for policy in (pcs, pcs_plus, clear, clear_plus):
            self.assertEqual(
                policy.shared_component_hashes_["epistemic"],
                bundle.component_hashes["epistemic"],
            )
            self.assertIs(
                policy.external_components_calib_["epistemic"]["median"],
                bundle.center_calibration,
            )
        self.assertIs(
            clear.external_components_calib_["aleatoric"]["median"],
            al_calib["median"],
        )
        self.assertIs(
            clear_plus.external_components_calib_["aleatoric"]["median"],
            al_calib["median"],
        )

    def test_aleatoric_only_fits_expected_models_and_exact_shared_targets_features(self):
        bundle, X_train, _, X_calib, X_test = shared_fixture()
        producer, _, _ = self._fit_shared_aleatoric(
            bundle, X_train, X_calib, X_test
        )
        self.assertEqual(CountingSeedRegressor.fit_calls, 4)
        self.assertEqual(producer.epistemic_fit_count_, 0)
        self.assertEqual(getattr(producer, "ep_models_", []), [])
        self.assertEqual(RecordingAleatoricRegressor.fit_calls, 9)
        expected_features = np.column_stack([X_train, bundle.center_train_oob])
        for b, idx in enumerate(producer.aleatoric_bootstrap_indices_):
            for collection in (
                producer.al_lower_models_,
                producer.al_median_models_,
                producer.al_upper_models_,
            ):
                fitted = collection[b]
                assert_array_equal(fitted.X_fit_, expected_features[idx])
                assert_array_equal(
                    fitted.y_fit_, bundle.shared_residual_train[idx]
                )
        self.assertIs(producer.shared_residual_train_, bundle.shared_residual_train)
        self.assertIs(producer.shared_center_train_oob_, bundle.center_train_oob)

    def test_shared_component_policy_identities(self):
        bundle, X_train, _, X_calib, X_test = shared_fixture()
        producer, al_calib, al_test = self._fit_shared_aleatoric(
            bundle, X_train, X_calib, X_test
        )
        y_calib = bundle.center_calibration + np.linspace(-0.9, 0.9, 10)

        pcs = RegressionUQ(method="pcs", alpha="0.2", gamma_min=0.0)
        pcs_plus = RegressionUQ(
            method="pcs-plus", alpha="0.2", gamma_min=0.0,
            beta_grid=[0.0]
        )
        pcs.calibrate_from_bundle(y_calib, bundle)
        pcs_plus.calibrate_from_bundle(y_calib, bundle)
        assert_array_equal(
            pcs.predict_from_bundle(bundle), pcs_plus.predict_from_bundle(bundle)
        )

        producer.calibrate_from_bundle(y_calib, bundle, aleatoric=al_calib)
        clear_plus = RegressionUQ(
            method="clear-plus", alpha="0.2", lambda_grid=[1.0], beta_grid=[0.0]
        )
        clear_plus.calibrate_from_bundle(y_calib, bundle, aleatoric=al_calib)
        assert_array_equal(
            producer.predict_from_bundle(bundle, aleatoric=al_test),
            clear_plus.predict_from_bundle(bundle, aleatoric=al_test),
        )

        zero_calib = {
            "median": bundle.center_calibration,
            "lower": bundle.center_calibration,
            "upper": bundle.center_calibration,
        }
        zero_test = {
            "median": bundle.center_test,
            "lower": bundle.center_test,
            "upper": bundle.center_test,
        }
        clear_zero = RegressionUQ(
            method="clear", alpha="0.2", lambda_grid=[1.0], beta_grid=[0.0]
        )
        clear_zero.calibrate_from_bundle(y_calib, bundle, aleatoric=zero_calib)
        assert_array_equal(
            clear_zero.predict_from_bundle(bundle, aleatoric=zero_test),
            pcs.predict_from_bundle(bundle),
        )

    def test_additive_and_studentized_bundle_bounds_and_scale_targets(self):
        bundle, X_train, _, X_calib, X_test = shared_fixture()
        y_calib = bundle.center_calibration + np.linspace(-1.0, 1.0, 10)
        additive = RegressionUQ(method="additive", alpha="0.2")
        q = additive.calibrate_from_bundle(y_calib, bundle)
        expected = np.column_stack(
            [bundle.center_test - q, bundle.center_test + q]
        )
        assert_array_equal(additive.predict_from_bundle(bundle), expected)

        for constant in (1.0, 3.5):
            with self.subTest(constant=constant):
                scale = RecordingScaleRegressor(constant)
                studentized = RegressionUQ(method="studentized", alpha="0.2")
                studentized.fit_studentized_scale_from_bundle(
                    X_train, bundle, scale
                )
                self.assertEqual(CountingSeedRegressor.fit_calls, 4)
                self.assertEqual(RecordingScaleRegressor.fit_calls, 1)
                assert_array_equal(
                    studentized.scale_fit_targets_,
                    np.abs(bundle.shared_residual_train),
                )
                studentized.calibrate_from_bundle(y_calib, bundle, X=X_calib)
                actual = studentized.predict_from_bundle(bundle, X=X_test)
                assert_allclose(actual, expected, atol=2e-15, rtol=0)
                RecordingScaleRegressor.fit_calls = 0

    def test_bundle_adapters_reject_wrong_rows_lengths_alpha_and_nonfinite_scales(self):
        bundle, X_train, _, X_calib, X_test = shared_fixture()
        y_calib = np.zeros(len(X_calib))
        with self.assertRaisesRegex(ValueError, "alpha|bundle"):
            RegressionUQ(method="pcs", alpha="0.1").calibrate_from_bundle(
                y_calib, bundle
            )
        with self.assertRaisesRegex(ValueError, "length|rows"):
            RegressionUQ(
                method="additive", alpha="0.2"
            ).calibrate_from_bundle(y_calib[:-1], bundle)

        studentized = RegressionUQ(method="studentized", alpha="0.2")
        with self.assertRaisesRegex(ValueError, "train.*rows|row.*match"):
            studentized.fit_studentized_scale_from_bundle(
                X_train[::-1], bundle, RecordingScaleRegressor()
            )
        studentized.fit_studentized_scale_from_bundle(
            X_train, bundle, RecordingScaleRegressor(np.nan)
        )
        with self.assertRaisesRegex(ValueError, "finite|scale"):
            studentized.calibrate_from_bundle(y_calib, bundle, X=X_calib)
        with self.assertRaisesRegex(ValueError, "test.*rows|row.*match"):
            studentized.predict_from_bundle(bundle, X=X_test[::-1])


if __name__ == "__main__":
    unittest.main()
