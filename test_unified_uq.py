"""Focused regression tests for the compositional PCS/CLEAR implementation."""

import unittest
from decimal import Decimal, ROUND_CEILING
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression

import unified_uq
from unified_uq import RegressionUQ


class RecordingQuantileLinear:
    """Tiny deterministic quantile-like estimator exposing its fitted rows."""

    def __init__(self, quantile):
        self.quantile = quantile

    def fit(self, X, y):
        self.X_fit_ = np.asarray(X, dtype=float).copy()
        self.y_fit_ = np.asarray(y, dtype=float).copy()
        design = np.column_stack([np.ones(len(X)), self.X_fit_])
        self.coef_ = np.linalg.lstsq(design, self.y_fit_, rcond=None)[0]
        residual = self.y_fit_ - design @ self.coef_
        self.offset_ = float(np.quantile(residual, self.quantile))
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        design = np.column_stack([np.ones(len(X)), X])
        return design @ self.coef_ + self.offset_


class NegativeConstantRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, value=-2.0):
        self.value = value

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.full(len(X), self.value, dtype=float)


THREAD_SAFE_PCS_GOLDEN = np.array(
    [
        [0.1733815772670898, 1.055159809514599],
        [-1.028582607094039, 0.015187356457214918],
        [-0.9516303306930619, 0.0798922693855193],
        [-0.8317983923862768, 0.1806523182990593],
        [0.800641667208086, 1.7725994216736978],
        [-0.1409429507126727, 0.7765507853147466],
        [1.3071862247584591, 2.4651668684089207],
        [-0.10689904660464705, 0.8041067406736301],
    ]
)

CLEAR_LINEAR_GOLDEN = np.array(
    [
        [-1.928665286862699, -0.849914428930364],
        [-2.3273728891800514, -1.9652681343537952],
        [-0.17472803708706441, 1.147573307636907],
        [-1.6131956602263353, -0.43761458527500596],
        [-0.2889046396220476, 1.0247612639403123],
        [-0.43966713857296574, 0.6231219191486186],
        [0.2849794862386574, 1.5359965561058448],
        [0.7132079632913984, 2.460066870201778],
        [0.8294920330865586, 2.4334486944350164],
        [1.9870355234507773, 3.993496859886122],
    ]
)

EXACT_CLEAR_LINEAR_GOLDEN = np.array(
    [
        [-1.8951227027726358, -0.8755735318227066],
        [-2.3075006339763298, -1.9652681343537952],
        [-0.11985512706068246, 1.1298785161118774],
        [-1.5712736586772615, -0.4602082986474533],
        [-0.25145947758678977, 0.9901126361534939],
        [-0.4181023868627477, 0.5863609651030541],
        [0.30593108078566833, 1.4882925195260535],
        [0.7869612450509389, 2.4379527944070842],
        [0.8779969688203041, 2.3939287266423794],
        [2.044335368569813, 3.9406824046470335],
    ]
)


def pcs_fixture():
    rng = np.random.default_rng(20260711)
    X = np.column_stack([np.ones(48), rng.normal(size=48)])
    y = 0.7 + 1.4 * X[:, 1] + rng.normal(
        scale=0.35 + 0.1 * (X[:, 1] > 0), size=48
    )
    return X, y


def fitted_pcs(method="pcs", beta_grid=None, gamma_policy="score_quantile", gamma_min=1.0):
    X, y = pcs_fixture()
    model = RegressionUQ(
        method=method,
        base_models={"lr": LinearRegression(fit_intercept=False)},
        n_boot=7,
        alpha=0.2,
        seed=17,
        beta_grid=beta_grid,
        gamma_policy=gamma_policy,
        gamma_min=gamma_min,
        gamma_max=25.0,
        calibration_tol=1e-8,
    )
    model.train(X[:24], y[:24])
    model.calibrate(X[24:40], y[24:40])
    return model, X[40:]


def required_scale_scores(y, center, left_radius, right_radius):
    """Independent reference for the smallest covering multiplier."""
    y = np.asarray(y, dtype=float)
    center = np.asarray(center, dtype=float)
    left_radius = np.asarray(left_radius, dtype=float)
    right_radius = np.asarray(right_radius, dtype=float)
    scores = np.zeros_like(y)
    left_required = y < center
    right_required = y > center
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
    return scores


def legacy_numpy_higher_score_quantile(scores, alpha):
    scores = np.asarray(scores, dtype=float)
    level = min((1 - alpha) * (1 + 1 / len(scores)), 1.0)
    return float(np.quantile(scores, level, method="higher"))


def exact_decimal_score_quantile(scores, alpha):
    """Independent exact-rank reference, deliberately not using production code."""
    scores = np.asarray(scores, dtype=float)
    if np.any(np.isnan(scores)):
        raise ValueError("NaN score")
    alpha_decimal = alpha if isinstance(alpha, Decimal) else Decimal(str(alpha))
    if not Decimal(0) < alpha_decimal < Decimal(1):
        raise ValueError("alpha")
    rank = int(
        (Decimal(len(scores) + 1) * (Decimal(1) - alpha_decimal)).to_integral_value(
            rounding=ROUND_CEILING
        )
    )
    if rank == len(scores) + 1:
        return np.inf
    return float(np.sort(scores)[rank - 1])


def zero_radius_pcs(method="pcs", beta_grid=None):
    X_train = np.array([[1.0], [2.0], [3.0]])
    y_train = np.zeros(3)
    model = RegressionUQ(
        method=method,
        base_models={
            "lr1": LinearRegression(fit_intercept=False),
            "lr2": LinearRegression(fit_intercept=False),
        },
        n_boot=None,
        alpha=0.2,
        beta_grid=beta_grid,
    ).train(X_train, y_train)
    return (
        model,
        np.array([[4.0], [5.0], [6.0], [7.0]]),
        np.array([-0.5, 0.5, -0.25, 0.25]),
    )


def zero_radius_components():
    center = np.zeros(4)
    components = {
        "median": center,
        "lower": center,
        "upper": center,
    }
    return components, components.copy(), np.array([-0.5, 0.5, -0.25, 0.25])


def clear_fixture():
    rng = np.random.default_rng(421)
    X = rng.normal(size=(54, 2))
    y = 0.4 + X @ np.array([1.1, -0.6]) + rng.normal(
        scale=0.25 + 0.15 * (X[:, 0] > 0), size=54
    )
    return X, y


def fitted_clear(method="clear", beta_grid=None, gamma_policy="score_quantile"):
    X, y = clear_fixture()
    model = RegressionUQ(
        method=method,
        alpha=0.2,
        n_bootstraps=3,
        model="linear",
        random_state=31,
        n_jobs=1,
        lambda_grid=[0.0, 0.2, 1.0],
        beta_grid=beta_grid,
        beta_grid_size=1,
        gamma_policy=gamma_policy,
    )
    model.train(X[:30], y[:30])
    model.calibrate(X[30:44], y[30:44])
    return model, X[44:]


def fitted_oob_clear(method="clear"):
    X, y = clear_fixture()
    model = RegressionUQ(
        method=method,
        alpha=0.2,
        n_bootstraps=12,
        model="linear",
        random_state=73,
        n_jobs=1,
        lambda_grid=[0.0, 0.2, 1.0],
        beta_grid=[0.0],
        beta_grid_size=1,
        calibration_mode="oob",
    )
    model._make_al_model = lambda q, seed: RecordingQuantileLinear(q)
    model.train(X[:24], y[:24])
    model.calibrate(X[:24], y[:24])
    return model, X[:24], y[:24], X[44:]


class ExactScoreRankTests(unittest.TestCase):
    def test_exact_rank_boundary_matrix_through_500(self):
        sample_sizes = (
            1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 19, 20,
            48, 49, 50, 51, 98, 99, 100, 101,
            125, 199, 200, 249, 250, 399, 400, 499, 500,
        )
        alphas = (
            "0.01",
            0.05,
            "0.1",
            Decimal("0.2"),
            0.25,
            "0.5",
            0.9,
            Decimal("0.125"),
        )
        for n in sample_sizes:
            scores = np.arange(1, n + 1, dtype=float)
            for alpha in alphas:
                with self.subTest(n=n, alpha=alpha):
                    expected = exact_decimal_score_quantile(scores, alpha)
                    actual = unified_uq._conformal_quantile(scores, alpha)
                    if np.isinf(expected):
                        self.assertTrue(np.isposinf(actual))
                    else:
                        self.assertEqual(actual, expected)

    def test_known_exact_ranks_and_n_plus_one_boundary(self):
        for n, alpha, expected in (
            (3, "0.5", 2.0),
            (9, "0.2", 8.0),
            (99, "0.1", 90.0),
            (9, "0.05", np.inf),
            (3, "0.2", np.inf),
        ):
            with self.subTest(n=n, alpha=alpha):
                actual = unified_uq._conformal_quantile(
                    np.arange(1, n + 1, dtype=float), alpha
                )
                if np.isinf(expected):
                    self.assertTrue(np.isposinf(actual))
                else:
                    self.assertEqual(actual, expected)

    def test_decimal_alpha_is_preserved_and_boundary_products_are_exact(self):
        cases = (
            (9, Decimal("0.1"), 9.0),
            (19, "0.05", 19.0),
            (99, Decimal("0.1"), 90.0),
            (9, "0.1000000000000000000000000001", 9.0),
        )
        for n, alpha, expected in cases:
            with self.subTest(n=n, alpha=alpha):
                self.assertEqual(
                    unified_uq._conformal_quantile(
                        np.arange(1, n + 1, dtype=float), alpha
                    ),
                    expected,
                )

        model = RegressionUQ(method="additive", alpha=Decimal("0.10"))
        self.assertEqual(model.alpha_decimal, Decimal("0.10"))

    def test_exact_rank_rejects_bad_alpha_empty_and_nan_but_retains_infinity(self):
        for alpha in (0, 1, -0.1, 1.1, "NaN", Decimal("Infinity")):
            with self.subTest(alpha=alpha):
                with self.assertRaisesRegex(ValueError, "alpha"):
                    unified_uq._conformal_quantile([1.0], alpha)
        with self.assertRaisesRegex(ValueError, "score|empty|at least"):
            unified_uq._conformal_quantile([], "0.2")
        with self.assertRaisesRegex(ValueError, "NaN"):
            unified_uq._conformal_quantile([1.0, np.nan, 3.0], "0.2")
        self.assertTrue(
            np.isposinf(unified_uq._conformal_quantile([1.0, np.inf], "0.5"))
        )

    def test_explicit_legacy_numpy_higher_policy_retains_old_behavior(self):
        legacy = unified_uq._legacy_numpy_higher_quantile
        for n, alpha, expected in (
            (3, 0.5, 3.0),
            (9, 0.2, 9.0),
            (99, 0.1, 91.0),
            (9, 0.05, 9.0),
        ):
            with self.subTest(n=n, alpha=alpha):
                self.assertEqual(legacy(np.arange(1, n + 1), alpha), expected)
        self.assertEqual(legacy([1.0, np.nan, 3.0], 0.5), 3.0)

    def test_exact_clear_rejects_nan_required_component_score(self):
        center = np.zeros(4)
        epistemic = {
            "median": center,
            "lower": np.array([np.nan, -1.0, -1.0, -1.0]),
            "upper": np.ones(4),
        }
        aleatoric = {"median": center, "lower": center, "upper": center}
        model = RegressionUQ(
            method="clear", alpha="0.2", lambda_grid=[1.0], beta_grid=[0.0]
        )
        with self.assertRaisesRegex(ValueError, "NaN"):
            model.calibrate_from_components(
                np.array([-1.0, -0.5, 0.5, 1.0]), epistemic, aleatoric
            )


class ExplicitCenterPolicyTests(unittest.TestCase):
    def test_additive_exact_rank_is_ninth_while_legacy_binary_is_eighth(self):
        X_train = np.ones((3, 1))
        y_train = np.zeros(3)
        X_calib = np.ones((10, 1))
        y_calib = np.arange(1.0, 11.0)
        base_models = {"lr": LinearRegression(fit_intercept=False)}

        exact = RegressionUQ(
            method="additive", base_models=base_models, alpha="0.2"
        ).train(X_train, y_train)
        self.assertEqual(exact.calibrate(X_calib, y_calib), 9.0)

        from regression import PCS_Regression

        compatibility = PCS_Regression(
            base_models=base_models,
            n_boot=None,
            alpha="0.2",
            calibration_method="additive",
        ).train(X_train, y_train)
        self.assertEqual(compatibility.calibrate(X_calib, y_calib), 9.0)

        legacy = PCS_Regression(
            base_models=base_models,
            n_boot=None,
            alpha="0.2",
            calibration_method="legacy_additive_binary",
        ).train(X_train, y_train)
        self.assertAlmostEqual(legacy.calibrate(X_calib, y_calib), 8.0, places=5)

    def test_additive_external_policy_ignores_nonzero_raw_interval_width(self):
        model = RegressionUQ(method="additive", alpha="0.2")
        center_calib = np.zeros(10)
        q = model.calibrate_from_center(np.arange(1.0, 11.0), center_calib)
        self.assertEqual(q, 9.0)

        center_test = np.array([-2.0, 4.0])
        deliberately_nonzero_raw = np.array([[-100.0, -2.0, 50.0], [0.0, 4.0, 99.0]])
        intervals = model.predict_from_center(center_test)
        assert_array_equal(intervals, np.array([[-11.0, 7.0], [-5.0, 13.0]]))
        self.assertFalse(np.array_equal(intervals[:, 0], deliberately_nonzero_raw[:, 0] - q))
        self.assertFalse(np.array_equal(intervals[:, 1], deliberately_nonzero_raw[:, 2] + q))

    def test_fitted_additive_uses_center_not_nonzero_ensemble_envelope(self):
        X = np.arange(1.0, 19.0).reshape(-1, 1)
        y = 0.3 + 0.7 * X[:, 0] + 0.04 * X[:, 0] ** 2
        model = RegressionUQ(
            method="additive",
            base_models={
                "with_intercept": LinearRegression(fit_intercept=True),
                "without_intercept": LinearRegression(fit_intercept=False),
            },
            n_boot=None,
            alpha="0.2",
        ).train(X[:6], y[:6])
        raw_calib = model._compute_intervals(X[6:16])
        self.assertTrue(np.all(raw_calib[:, 2] > raw_calib[:, 0]))
        expected_q = exact_decimal_score_quantile(
            np.abs(y[6:16] - raw_calib[:, 1]), Decimal("0.2")
        )
        self.assertEqual(model.calibrate(X[6:16], y[6:16]), expected_q)
        raw_test = model._compute_intervals(X[16:])
        actual = model.predict(X[16:])
        assert_array_equal(
            actual,
            np.column_stack(
                [raw_test[:, 1] - expected_q, raw_test[:, 1] + expected_q]
            ),
        )
        self.assertFalse(np.array_equal(actual[:, 0], raw_test[:, 0] - expected_q))
        self.assertFalse(np.array_equal(actual[:, 1], raw_test[:, 2] + expected_q))

    def test_additive_low_alpha_returns_unambiguous_infinite_interval(self):
        model = RegressionUQ(method="additive", alpha="0.05")
        q = model.calibrate_from_center(np.arange(1.0, 10.0), np.zeros(9))
        self.assertTrue(np.isposinf(q))
        intervals = model.predict_from_center(np.array([-2.0, 4.0]))
        self.assertTrue(np.all(np.isneginf(intervals[:, 0])))
        self.assertTrue(np.all(np.isposinf(intervals[:, 1])))

    def test_additive_matches_source_style_direct_sorted_fixture(self):
        y = np.array([0.2, -1.5, 2.0, 0.7, -0.1, 1.2])
        center = np.array([0.0, -0.5, 1.0, 0.5, 0.4, 0.0])
        residuals = np.abs(y - center)
        expected = exact_decimal_score_quantile(residuals, Decimal("0.25"))
        model = RegressionUQ(method="additive", alpha=Decimal("0.25"))
        self.assertEqual(model.calibrate_from_center(y, center), expected)
        assert_array_equal(
            model.predict_from_center(center),
            np.column_stack([center - expected, center + expected]),
        )

    def test_studentized_external_reconstructs_exact_bounds_without_floor(self):
        center = np.zeros(10)
        scale = np.ones(10)
        residuals = np.arange(0.1, 1.1, 0.1)
        model = RegressionUQ(method="studentized", alpha="0.2")
        q = model.calibrate_from_center(residuals, center, scale=scale)
        self.assertAlmostEqual(q, 0.9, places=14)
        self.assertLess(q, 1.0)
        test_center = np.array([-1.0, 2.0])
        test_scale = np.array([0.5, 3.0])
        assert_allclose(
            model.predict_from_center(test_center, scale=test_scale),
            np.column_stack(
                [test_center - q * test_scale, test_center + q * test_scale]
            ),
            atol=1e-15,
            rtol=0,
        )

    def test_studentized_zero_scale_has_infinite_score_and_fails_loudly(self):
        scores = unified_uq._required_scale_scores(
            [1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
        )
        self.assertTrue(np.isposinf(scores[0]))
        self.assertEqual(scores[1], 0.0)
        model = RegressionUQ(method="studentized", alpha="0.2")
        with self.assertRaisesRegex(RuntimeError, "unattainable|infinite|zero scale"):
            model.calibrate_from_center(
                np.arange(1.0, 11.0), np.zeros(10), scale=np.zeros(10)
            )
        self.assertTrue(np.all(np.isposinf(model.calibration_scores_)))

    def test_unit_and_constant_scale_studentized_equal_additive(self):
        y = np.array([-2.0, -1.0, -0.5, 0.2, 0.7, 1.1, 1.6, 2.0, 2.5, 3.0])
        center = np.linspace(-0.5, 0.5, len(y))
        test_center = np.array([-1.0, 0.0, 2.0])
        additive = RegressionUQ(method="additive", alpha="0.2")
        additive.calibrate_from_center(y, center)
        expected = additive.predict_from_center(test_center)

        for constant in (1.0, 2.5, 17.0):
            with self.subTest(constant=constant):
                studentized = RegressionUQ(method="studentized", alpha="0.2")
                studentized.calibrate_from_center(
                    y, center, scale=np.full(len(y), constant)
                )
                actual = studentized.predict_from_center(
                    test_center, scale=np.full(len(test_center), constant)
                )
                assert_allclose(actual, expected, atol=2e-15, rtol=0)

    def test_fitted_studentized_uses_absolute_raw_scale_prediction(self):
        X_train = np.arange(1.0, 7.0).reshape(-1, 1)
        y_train = 2.0 * X_train[:, 0]
        X_calib = np.arange(7.0, 17.0).reshape(-1, 1)
        y_calib = 2.0 * X_calib[:, 0] + np.arange(0.1, 1.1, 0.1)
        model = RegressionUQ(
            method="studentized",
            base_models={"lr": LinearRegression(fit_intercept=False)},
            n_boot=None,
            alpha="0.2",
            sd_estimator=NegativeConstantRegressor(-2.0),
        ).train(X_train, y_train)
        q = model.calibrate(X_calib, y_calib)
        self.assertAlmostEqual(q, 0.45, places=14)
        center = 2.0 * X_calib[:, 0]
        assert_allclose(
            model.predict(X_calib),
            np.column_stack([center - 0.9, center + 0.9]),
            atol=1e-13,
            rtol=0,
        )

    def test_fitted_studentized_requires_scale_estimator(self):
        with self.assertRaisesRegex(ValueError, "sd_estimator|scale estimator"):
            RegressionUQ(
                method="studentized",
                base_models={"lr": LinearRegression()},
                n_boot=None,
            )

    def test_external_center_policy_validates_method_lengths_scales_nan_and_lifecycle(self):
        additive = RegressionUQ(method="additive", alpha="0.2")
        with self.assertRaisesRegex(RuntimeError, "calibrate"):
            additive.predict_from_center([0.0])
        with self.assertRaisesRegex(ValueError, "same length"):
            additive.calibrate_from_center([1.0, 2.0], [0.0])
        with self.assertRaisesRegex(ValueError, "NaN|finite"):
            additive.calibrate_from_center([1.0, np.nan], [0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "scale|studentized"):
            additive.calibrate_from_center([1.0], [0.0], scale=[1.0])

        studentized = RegressionUQ(method="studentized", alpha="0.2")
        with self.assertRaisesRegex(ValueError, "scale"):
            studentized.calibrate_from_center([1.0], [0.0])
        with self.assertRaisesRegex(ValueError, "same length"):
            studentized.calibrate_from_center([1.0, 2.0], [0.0, 0.0], scale=[1.0])
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            studentized.calibrate_from_center([1.0], [0.0], scale=[-1.0])
        with self.assertRaisesRegex(ValueError, "NaN|finite"):
            studentized.calibrate_from_center([1.0], [0.0], scale=[np.nan])


class UnifiedPresetTests(unittest.TestCase):
    def test_pcs_predict_before_calibrate_raises_for_multiplicative_and_additive(self):
        X, y = pcs_fixture()
        for calibration_method, n_boot in (("multiplicative", 3), ("additive", None)):
            with self.subTest(calibration_method=calibration_method):
                model = RegressionUQ(
                    method="pcs",
                    base_models={"lr": LinearRegression(fit_intercept=False)},
                    n_boot=n_boot,
                    alpha=0.2,
                    calibration_method=calibration_method,
                    seed=17,
                ).train(X[:24], y[:24])
                with self.assertRaisesRegex(
                    RuntimeError, r"Call calibrate\(\) before predict\(\)\."
                ):
                    model.predict(X[40:])

    def test_predict_rejects_alpha_but_preserves_clear_positional_return_mid(self):
        pcs, X_pcs = fitted_pcs()
        clear, X_clear = fitted_clear()
        for model, X in ((pcs, X_pcs), (clear, X_clear)):
            with self.subTest(method=model.method):
                with self.assertRaisesRegex(ValueError, "recalibrat|alpha"):
                    model.predict(X, alpha=0.15)

        positional_intervals, positional_mid = clear.predict(X_clear, True)
        keyword_intervals, keyword_mid = clear.predict(X_clear, return_mid=True)
        assert_array_equal(positional_intervals, keyword_intervals)
        assert_array_equal(positional_mid, keyword_mid)

    def test_single_model_nonbootstrap_multiplicative_pcs_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "bootstraps|multiple base models|sd_estimator|additive calibration",
        ):
            RegressionUQ(
                method="pcs",
                base_models={"lr": LinearRegression()},
                n_boot=None,
                calibration_method="multiplicative",
            )

    def test_default_pcs_uses_independent_finite_sample_score_quantile(self):
        model, X_test = fitted_pcs()
        X, y = pcs_fixture()
        center, al_left, al_right, ep_left, ep_right = model._pcs_component_devs(
            X[24:40]
        )
        scores = required_scale_scores(
            y[24:40], center, al_left + ep_left, al_right + ep_right
        )
        expected_gamma = max(1.0, exact_decimal_score_quantile(scores, alpha=0.2))
        self.assertEqual(model.gamma_policy, "score_quantile")
        self.assertAlmostEqual(model.gamma, expected_gamma, places=14)
        self.assertEqual(model.beta, 0.0)
        test_center, _, _, test_left, test_right = model._pcs_component_devs(X_test)
        expected = np.column_stack(
            [
                test_center - expected_gamma * test_left,
                test_center + expected_gamma * test_right,
            ]
        )
        assert_allclose(model.predict(X_test), expected, atol=1e-14, rtol=0)

    def test_pcs_rank_override_keeps_decimal_until_direct_selection(self):
        model = RegressionUQ(
            method="pcs",
            base_models={"lr": LinearRegression()},
            n_boot=2,
            alpha="0.5",
            gamma_min=0.0,
        )
        model.models = [object()]
        center = np.zeros(9)
        ones = np.ones(9)
        zeros = np.zeros(9)
        model._pcs_component_devs = lambda *args, **kwargs: (
            center,
            zeros,
            zeros,
            ones,
            ones,
        )
        gamma = model.calibrate(
            np.zeros((9, 1)), np.arange(1.0, 10.0), alpha=Decimal("0.2")
        )
        self.assertEqual(model._calibration_alpha_decimal, Decimal("0.2"))
        self.assertEqual(gamma, 8.0)

    def test_default_pcs_differs_from_legacy_golden_when_rank_differs(self):
        model, X_test = fitted_pcs()
        self.assertAlmostEqual(model.gamma, 5.071563745757503, places=14)
        self.assertNotEqual(model.gamma, 5.0092396307736635)
        self.assertGreater(
            np.max(np.abs(model.predict(X_test) - THREAD_SAFE_PCS_GOLDEN)), 1e-4
        )

    def test_legacy_binary_pcs_exactly_matches_pre_change_golden(self):
        model, X_test = fitted_pcs(gamma_policy="legacy_binary")
        self.assertAlmostEqual(model.gamma, 5.0092396307736635, places=12)
        assert_allclose(model.predict(X_test), THREAD_SAFE_PCS_GOLDEN, atol=1e-12, rtol=0)

    def test_pcs_plus_beta_zero_is_exact_pcs(self):
        pcs, X_test = fitted_pcs("pcs")
        plus, _ = fitted_pcs("pcs-plus", beta_grid=[0.0])
        self.assertEqual(plus.beta, 0.0)
        self.assertEqual(plus.gamma, pcs.gamma)
        assert_array_equal(plus.predict(X_test), pcs.predict(X_test))

    def test_pcs_plus_legacy_beta_zero_is_exact_legacy_pcs(self):
        pcs, X_test = fitted_pcs("pcs", gamma_policy="legacy_binary")
        plus, _ = fitted_pcs(
            "pcs-plus", beta_grid=[0.0], gamma_policy="legacy_binary"
        )
        self.assertEqual(plus.beta, 0.0)
        self.assertEqual(plus.gamma, pcs.gamma)
        assert_array_equal(plus.predict(X_test), pcs.predict(X_test))

    def test_score_quantile_honors_gamma_min(self):
        model, _ = fitted_pcs(gamma_min=20.0)
        self.assertEqual(model.gamma, 20.0)

    def test_unattainable_plain_pcs_fails_loudly_and_keeps_diagnostics(self):
        model, X_calib, y_calib = zero_radius_pcs()
        with self.assertRaisesRegex(RuntimeError, "unattainable|finite"):
            model.calibrate(X_calib, y_calib)
        self.assertEqual(len(model.calibration_results_), 1)
        self.assertTrue(np.isinf(model.calibration_results_[0]["gamma"]))
        self.assertTrue(np.isinf(model.calibration_results_[0]["pinball_loss"]))

    def test_positive_beta_resolves_zero_radius_pcs_plus_geometry(self):
        model, X_calib, y_calib = zero_radius_pcs(
            method="pcs-plus", beta_grid=[0.0, 1.0]
        )
        model.calibrate(X_calib, y_calib)
        self.assertEqual(model.beta, 1.0)
        self.assertEqual(model.gamma, 1.0)
        self.assertTrue(np.isinf(model.calibration_results_[0]["gamma"]))
        assert_array_equal(
            model.predict(X_calib),
            np.array([[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]]),
        )

    def test_clear_and_pcs_share_strict_zero_radius_score_semantics(self):
        pcs, X_calib, y_calib = zero_radius_pcs()
        with self.assertRaises(RuntimeError):
            pcs.calibrate(X_calib, y_calib)

        epistemic, aleatoric, y = zero_radius_components()
        clear = RegressionUQ(
            method="clear", alpha=0.2, lambda_grid=[1.0], beta_grid=[0.0]
        )
        with self.assertRaisesRegex(RuntimeError, "unattainable|finite"):
            clear.calibrate_from_components(y, epistemic, aleatoric)

        pcs_row = pcs.calibration_results_[0]
        clear_row = clear.calibration_results_[0]
        for key in ("gamma", "pinball_loss"):
            self.assertTrue(np.isinf(pcs_row[key]))
            self.assertTrue(np.isinf(clear_row[key]))
        self.assertEqual(clear_row["status"], pcs_row["status"])
        self.assertEqual(clear_row["n_valid"], pcs_row["n_valid"])
        self.assertEqual(clear.gamma, None)

    def test_clear_plus_skips_unattainable_candidate_and_components_reconstruct_bounds(self):
        epistemic, aleatoric, y = zero_radius_components()
        model = RegressionUQ(
            method="clear-plus",
            alpha=0.2,
            lambda_grid=[1.0],
            beta_grid=[0.0, 1.0],
        )
        model.calibrate_from_components(y, epistemic, aleatoric)
        intervals, components = model.predict_from_components(
            epistemic, aleatoric, return_components=True
        )

        self.assertEqual(model.beta, 1.0)
        self.assertEqual(model.calibration_results_[0]["status"], "unattainable")
        self.assertTrue(np.isinf(model.calibration_results_[0]["pinball_loss"]))
        self.assertEqual(model.calibration_results_[-1]["status"], "ok")
        self.assertTrue(np.all(components["combined_left"] > 0))
        self.assertTrue(np.all(components["combined_right"] > 0))
        assert_array_equal(
            intervals[:, 0],
            components["center"] - components["gamma"] * components["combined_left"],
        )
        assert_array_equal(
            intervals[:, 1],
            components["center"] + components["gamma"] * components["combined_right"],
        )

    def test_direct_clear_uses_independently_derived_exact_rank(self):
        model, X_test = fitted_clear("clear")
        X, y = clear_fixture()
        center, al_left, al_right, ep_left, ep_right = model._component_devs(X[30:44])
        candidates = []
        for lam in (0.0, 0.2, 1.0):
            left = al_left + lam * ep_left
            right = al_right + lam * ep_right
            scores = required_scale_scores(y[30:44], center, left, right)
            gamma = exact_decimal_score_quantile(scores, Decimal("0.2"))
            lower = center - gamma * left
            upper = center + gamma * right
            residual_lo = y[30:44] - lower
            residual_hi = y[30:44] - upper
            loss_lo = np.where(
                residual_lo >= 0, 0.1 * residual_lo, -0.9 * residual_lo
            ).mean()
            loss_hi = np.where(
                residual_hi >= 0, 0.9 * residual_hi, -0.1 * residual_hi
            ).mean()
            candidates.append(((loss_lo + loss_hi) / 2, lam, gamma))
        _, expected_lambda, expected_gamma = min(candidates, key=lambda row: row[0])
        self.assertEqual(model.optimal_lambda, expected_lambda)
        self.assertEqual(model.gamma, expected_gamma)
        self.assertEqual(expected_gamma, 1.4421101645346945)

        center_t, al_left_t, al_right_t, ep_left_t, ep_right_t = model._component_devs(
            X_test
        )
        expected = np.column_stack(
            [
                center_t - expected_gamma * (al_left_t + expected_lambda * ep_left_t),
                center_t + expected_gamma * (al_right_t + expected_lambda * ep_right_t),
            ]
        )
        assert_allclose(model.predict(X_test), expected, atol=1e-14, rtol=0)
        assert_allclose(model.predict(X_test), EXACT_CLEAR_LINEAR_GOLDEN, atol=1e-14, rtol=0)

    def test_explicit_legacy_numpy_clear_matches_pre_refactor_fitted_golden(self):
        model, X_test = fitted_clear("clear", gamma_policy="legacy_numpy_higher")
        self.assertEqual(model.optimal_lambda, 0.0)
        self.assertAlmostEqual(model.gamma, 1.5258485039768064, places=12)
        assert_allclose(model.predict(X_test), CLEAR_LINEAR_GOLDEN, atol=1e-11, rtol=0)

    def test_clear_plus_beta_zero_is_exact_clear(self):
        clear, X_test = fitted_clear("clear")
        plus, _ = fitted_clear("clear-plus", beta_grid=[0.0])
        self.assertEqual(plus.beta, 0.0)
        self.assertEqual(plus.optimal_lambda, clear.optimal_lambda)
        self.assertEqual(plus.gamma, clear.gamma)
        assert_array_equal(plus.predict(X_test), clear.predict(X_test))

    def test_invalid_method_and_qrf_pcs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "method"):
            RegressionUQ(method="not-a-method")
        with self.assertRaisesRegex(ValueError, "QRF|qrf"):
            RegressionUQ(method="pcs", model="qrf")
        with self.assertRaisesRegex(ValueError, "QRF|qrf"):
            RegressionUQ(method="pcs-plus", epistemic_model="qrf")
        with self.assertRaisesRegex(ValueError, "gamma_policy"):
            RegressionUQ(
                method="pcs",
                base_models={"lr": LinearRegression()},
                gamma_policy="not-a-policy",
            )

    def test_oob_pcs_path_returns_finite_intervals(self):
        X, y = pcs_fixture()
        model = RegressionUQ(
            method="pcs",
            base_models={"lr": LinearRegression(fit_intercept=False)},
            n_boot=9,
            alpha=0.2,
            seed=17,
        ).train(X[:40], y[:40])
        gamma = model.calibrate(X[:40], y[:40], oob=True)
        intervals = model.predict(X[40:])
        self.assertTrue(np.isfinite(gamma))
        self.assertEqual(intervals.shape, (8, 2))
        self.assertTrue(np.all(np.isfinite(intervals)))

    def test_legacy_additive_and_return_mid_still_work(self):
        from regression import PCS_Regression

        X, y = pcs_fixture()
        model = PCS_Regression(
            base_models={"lr": LinearRegression(fit_intercept=False)},
            n_boot=None,
            alpha=0.2,
            calibration_method="additive",
        ).train(X[:24], y[:24])
        gamma = model.calibrate(X[24:40], y[24:40])
        intervals, mid = model.predict(X[40:], return_mid=True)
        self.assertGreaterEqual(gamma, 0.0)
        self.assertEqual(intervals.shape, (8, 2))
        assert_allclose(intervals[:, 0], mid - gamma, atol=1e-14)
        assert_allclose(intervals[:, 1], mid + gamma, atol=1e-14)


class ExternalComponentTests(unittest.TestCase):
    def setUp(self):
        self.center = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
        self.ep_left = np.array([0.2, 0.4, 0.3, 0.5, 0.25, 0.35])
        self.ep_right = np.array([0.3, 0.2, 0.5, 0.25, 0.4, 0.3])
        self.al_med = self.center + np.array([0.1, -0.1, 0.05, 0.0, -0.05, 0.1])
        self.al_left = np.array([0.5, 0.6, 0.4, 0.7, 0.55, 0.45])
        self.al_right = np.array([0.4, 0.5, 0.65, 0.45, 0.6, 0.55])
        self.y = np.array([-0.7, 1.35, 1.45, 3.9, 3.25, 5.6])
        self.epistemic = {
            "median": self.center,
            "lower": self.center - self.ep_left,
            "upper": self.center + self.ep_right,
        }
        self.aleatoric = {
            "median": self.al_med,
            "lower": self.al_med - self.al_left,
            "upper": self.al_med + self.al_right,
        }

    def test_component_normalization_compatibility_boundary(self):
        self.assertEqual(unified_uq.components_from_arrays.__module__, "unified_uq")
        aliased = {
            "Prediction Quant 0.5": self.center[:, None],
            "Prediction Quant 0.05": (self.center - self.ep_left)[:, None],
            "Prediction Quant 0.95": (self.center + self.ep_right)[:, None],
        }
        normalized = unified_uq._normalize_component(aliased, "epistemic")
        assert_array_equal(normalized["median"], self.center)
        assert_array_equal(normalized["lower"], self.center - self.ep_left)
        assert_array_equal(normalized["upper"], self.center + self.ep_right)

        rows = np.column_stack(
            [
                self.al_med - self.al_left,
                self.al_med,
                self.al_med + self.al_right,
            ]
        )
        for values in (rows, rows.T):
            actual = unified_uq._normalize_component(values, "aleatoric")
            assert_array_equal(actual["median"], self.al_med)
            assert_array_equal(actual["lower"], self.al_med - self.al_left)
            assert_array_equal(actual["upper"], self.al_med + self.al_right)

        paired = {"EPI-STEMIC": aliased, "alea_toric": rows}
        epistemic, aleatoric = unified_uq._split_component_inputs(paired, None)
        self.assertIs(epistemic, aliased)
        self.assertIs(aleatoric, rows)
        self.assertIs(
            unified_uq._minimum_preserve(normalized["lower"], normalized["median"]),
            normalized["lower"],
        )
        self.assertIs(
            unified_uq._maximum_preserve(normalized["upper"], normalized["median"]),
            normalized["upper"],
        )

        with self.assertRaisesRegex(ValueError, "missing a 'upper' array"):
            unified_uq._normalize_component(
                {"median": self.center, "lower": self.center}, "epistemic"
            )
        with self.assertRaisesRegex(ValueError, "three component columns"):
            unified_uq._normalize_component(np.zeros((4, 4)), "epistemic")

    def _reference(self, lambdas, alpha):
        rows = []
        for lam in lambdas:
            left = self.al_left + lam * self.ep_left
            right = self.al_right + lam * self.ep_right
            scores = np.maximum(
                (self.center - self.y) / np.maximum(left, 1e-8),
                (self.y - self.center) / np.maximum(right, 1e-8),
            )
            gamma = exact_decimal_score_quantile(scores, alpha)
            lower = self.center - gamma * left
            upper = self.center + gamma * right
            residual_lo = self.y - lower
            residual_hi = self.y - upper
            loss_lo = np.where(
                residual_lo >= 0, alpha / 2 * residual_lo, (alpha / 2 - 1) * residual_lo
            ).mean()
            loss_hi = np.where(
                residual_hi >= 0,
                (1 - alpha / 2) * residual_hi,
                -alpha / 2 * residual_hi,
            ).mean()
            rows.append(((loss_lo + loss_hi) / 2, lam, gamma))
        _, lam, gamma = min(rows, key=lambda row: row[0])
        left = self.al_left + lam * self.ep_left
        right = self.al_right + lam * self.ep_right
        return lam, gamma, np.column_stack(
            [self.center - gamma * left, self.center + gamma * right]
        )

    def test_external_clear_formula_is_exact(self):
        lambdas = np.array([0.0, 0.25, 1.0])
        expected_lambda, expected_gamma, expected = self._reference(lambdas, alpha=0.2)
        model = RegressionUQ(
            method="clear", alpha=0.2, lambda_grid=lambdas, beta_grid=[0.0]
        )
        model.calibrate_from_components(self.y, self.epistemic, self.aleatoric)
        actual = model.predict_from_components(self.epistemic, self.aleatoric)
        self.assertEqual(model.optimal_lambda, expected_lambda)
        self.assertAlmostEqual(model.gamma, expected_gamma, places=14)
        assert_allclose(actual, expected, atol=1e-14, rtol=0)


class OobClearTests(unittest.TestCase):
    def test_fully_oob_components_residuals_features_and_counts_are_auditable(self):
        model, X_pool, y_pool, X_test = fitted_oob_clear()

        ep_predictions = np.full((model.n_bootstraps, len(X_pool)), np.nan)
        for b, (ep_model, oob_idx) in enumerate(
            zip(model.ep_models_, model.epistemic_oob_indices_)
        ):
            ep_predictions[b, oob_idx] = ep_model.predict(X_pool[oob_idx])
        expected_ep_center = np.nanmedian(ep_predictions, axis=0)
        expected_ep_lower = np.nanquantile(
            ep_predictions, model.lower_q, axis=0, method="higher"
        )
        expected_ep_upper = np.nanquantile(
            ep_predictions, model.upper_q, axis=0, method="higher"
        )
        expected_ep_lower = np.minimum(expected_ep_lower, expected_ep_center)
        expected_ep_upper = np.maximum(expected_ep_upper, expected_ep_center)
        assert_array_equal(model.oob_epistemic_center_, expected_ep_center)
        assert_array_equal(model.oob_epistemic_lower_, expected_ep_lower)
        assert_array_equal(model.oob_epistemic_upper_, expected_ep_upper)
        assert_array_equal(model.oob_residual_targets_, y_pool - expected_ep_center)

        full_center, _, _ = model._predict_epistemic(X_pool)
        self.assertGreater(np.max(np.abs(expected_ep_center - full_center)), 1e-10)
        self.assertGreaterEqual(model.epistemic_oob_counts_.min(), 1)
        self.assertGreaterEqual(model.aleatoric_oob_counts_.min(), 1)
        self.assertEqual(model.training_summary_["calibration_mode"], "oob")
        self.assertEqual(model.calibration_summary_["calibration_mode"], "oob")
        self.assertEqual(model.calibration_summary_["n_missing_component_rows"], 0)
        self.assertEqual(model.training_summary_["epistemic_oob_missing"], 0)
        self.assertEqual(model.training_summary_["aleatoric_oob_missing"], 0)

        expected_al_features = np.column_stack([X_pool, expected_ep_center])
        for b, boot_idx in enumerate(model.aleatoric_bootstrap_indices_):
            for fitted in (
                model.al_lower_models_[b],
                model.al_median_models_[b],
                model.al_upper_models_[b],
            ):
                assert_array_equal(fitted.X_fit_, expected_al_features[boot_idx])
                assert_array_equal(fitted.y_fit_, model.oob_residual_targets_[boot_idx])

        lower_predictions = np.full((model.n_bootstraps, len(X_pool)), np.nan)
        median_predictions = np.full_like(lower_predictions, np.nan)
        upper_predictions = np.full_like(lower_predictions, np.nan)
        for b, oob_idx in enumerate(model.aleatoric_oob_indices_):
            X_oob = expected_al_features[oob_idx]
            lower = model.al_lower_models_[b].predict(X_oob) + expected_ep_center[oob_idx]
            median = model.al_median_models_[b].predict(X_oob) + expected_ep_center[oob_idx]
            upper = model.al_upper_models_[b].predict(X_oob) + expected_ep_center[oob_idx]
            lower_predictions[b, oob_idx] = np.minimum(lower, median)
            median_predictions[b, oob_idx] = median
            upper_predictions[b, oob_idx] = np.maximum(upper, median)

        assert_array_equal(
            model.oob_aleatoric_lower_, np.nanmedian(lower_predictions, axis=0)
        )
        assert_array_equal(
            model.oob_aleatoric_median_, np.nanmedian(median_predictions, axis=0)
        )
        assert_array_equal(
            model.oob_aleatoric_upper_, np.nanmedian(upper_predictions, axis=0)
        )
        assert_array_equal(
            model.oob_components_["aleatoric_left"],
            np.maximum(
                model.oob_aleatoric_median_ - model.oob_aleatoric_lower_, 0.0
            ),
        )

        intervals = model.predict(X_test)
        self.assertEqual(intervals.shape, (len(X_test), 2))
        self.assertTrue(np.all(np.isfinite(intervals)))

        ep_test_predictions = np.stack(
            [ep_model.predict(X_test) for ep_model in model.ep_models_]
        )
        ep_test_center = np.median(ep_test_predictions, axis=0)
        ep_test_lower = np.minimum(
            np.quantile(
                ep_test_predictions, model.lower_q, axis=0, method="higher"
            ),
            ep_test_center,
        )
        ep_test_upper = np.maximum(
            np.quantile(
                ep_test_predictions, model.upper_q, axis=0, method="higher"
            ),
            ep_test_center,
        )
        X_al_test = np.column_stack([X_test, ep_test_center])
        al_test_lower = np.stack(
            [
                fitted.predict(X_al_test) + ep_test_center
                for fitted in model.al_lower_models_
            ]
        )
        al_test_median = np.stack(
            [
                fitted.predict(X_al_test) + ep_test_center
                for fitted in model.al_median_models_
            ]
        )
        al_test_upper = np.stack(
            [
                fitted.predict(X_al_test) + ep_test_center
                for fitted in model.al_upper_models_
            ]
        )
        al_test_lower = np.minimum(al_test_lower, al_test_median)
        al_test_upper = np.maximum(al_test_upper, al_test_median)
        al_test_lower = np.median(al_test_lower, axis=0)
        al_test_upper = np.median(al_test_upper, axis=0)
        al_test_median = np.median(al_test_median, axis=0)
        al_test_lower = np.minimum(al_test_lower, al_test_median)
        al_test_upper = np.maximum(al_test_upper, al_test_median)
        expected_left = (
            al_test_median
            - al_test_lower
            + model.optimal_lambda * (ep_test_center - ep_test_lower)
            + model.beta
        )
        expected_right = (
            al_test_upper
            - al_test_median
            + model.optimal_lambda * (ep_test_upper - ep_test_center)
            + model.beta
        )
        assert_array_equal(
            intervals,
            np.column_stack(
                [
                    ep_test_center - model.gamma * expected_left,
                    ep_test_center + model.gamma * expected_right,
                ]
            ),
        )

    def test_too_few_bootstraps_with_zero_oob_count_fails_loudly(self):
        X, y = clear_fixture()
        model = RegressionUQ(
            method="clear",
            alpha=0.2,
            n_bootstraps=1,
            model="linear",
            random_state=73,
            lambda_grid=[1.0],
            calibration_mode="oob",
        )
        with self.assertRaisesRegex(
            RuntimeError, "epistemic.*OOB|zero.*OOB|n_bootstraps"
        ):
            model.train(X[:18], y[:18])
        self.assertTrue(np.any(model.epistemic_oob_counts_ == 0))

    def test_oob_clear_plus_beta_zero_is_bitwise_oob_clear(self):
        clear, _, _, X_test = fitted_oob_clear("clear")
        plus, _, _, _ = fitted_oob_clear("clear-plus")
        self.assertEqual(plus.beta, 0.0)
        self.assertEqual(plus.optimal_lambda, clear.optimal_lambda)
        self.assertEqual(plus.gamma, clear.gamma)
        for name in (
            "oob_epistemic_center_",
            "oob_epistemic_lower_",
            "oob_epistemic_upper_",
            "oob_aleatoric_median_",
            "oob_aleatoric_lower_",
            "oob_aleatoric_upper_",
        ):
            assert_array_equal(getattr(plus, name), getattr(clear, name))
        for name in clear.oob_components_:
            assert_array_equal(
                plus.oob_components_[name], clear.oob_components_[name]
            )
        assert_array_equal(plus.predict(X_test), clear.predict(X_test))

    def test_oob_and_split_fit_the_same_number_of_model_collections(self):
        X, y = clear_fixture()
        split = RegressionUQ(
            method="clear",
            alpha=0.2,
            n_bootstraps=12,
            model="linear",
            random_state=73,
            lambda_grid=[0.0, 1.0],
        )
        split._make_al_model = lambda q, seed: RecordingQuantileLinear(q)
        split.train(X[:24], y[:24])
        oob, _, _, _ = fitted_oob_clear()
        split_counts = tuple(
            len(collection)
            for collection in (
                split.ep_models_,
                split.al_lower_models_,
                split.al_median_models_,
                split.al_upper_models_,
            )
        )
        oob_counts = tuple(
            len(collection)
            for collection in (
                oob.ep_models_,
                oob.al_lower_models_,
                oob.al_median_models_,
                oob.al_upper_models_,
            )
        )
        self.assertEqual(split_counts, (12, 12, 12, 12))
        self.assertEqual(oob_counts, split_counts)

    def test_modes_must_be_valid_and_training_calibration_modes_must_match(self):
        X, y = clear_fixture()
        with self.assertRaisesRegex(
            ValueError, "calibration_mode.*(split.*oob|oob.*split)"
        ):
            RegressionUQ(method="clear", model="linear", calibration_mode="bad")

        split = RegressionUQ(
            method="clear", n_bootstraps=3, model="linear", calibration_mode="split"
        ).train(X[:18], y[:18])
        with self.assertRaisesRegex(ValueError, "split.*oob|mode"):
            split.calibrate(X[:18], y[:18], oob=True)

        oob = RegressionUQ(
            method="clear",
            n_bootstraps=12,
            model="linear",
            random_state=73,
            lambda_grid=[0.0, 1.0],
            calibration_mode="oob",
        )
        oob._make_al_model = lambda q, seed: RecordingQuantileLinear(q)
        oob.train(X[:24], y[:24])
        with self.assertRaisesRegex(ValueError, "same.*pool|training pool"):
            oob.calibrate(X[:24][::-1], y[:24][::-1])
        with self.assertRaisesRegex(ValueError, "oob.*split|mode"):
            oob.calibrate(X[:24], y[:24], oob=False)

        oob.calibrate(X[:24], y[:24])
        self.assertIsNotNone(oob.gamma)
        oob.train(X[:24], y[:24])
        self.assertIsNone(oob.gamma)
        with self.assertRaisesRegex(RuntimeError, r"Call calibrate\(\) before predict"):
            oob.predict(X[44:])

    def test_oob_method_wrappers_combine_train_and_calibration_pools(self):
        import methods

        X, y = clear_fixture()
        seen = []

        class SpyClear:
            def __init__(self, **kwargs):
                seen.append(("init", kwargs))

            def train(self, X_pool, y_pool):
                seen.append(("train", X_pool.copy(), y_pool.copy()))
                return self

            def calibrate(self, X_pool, y_pool):
                seen.append(("calibrate", X_pool.copy(), y_pool.copy()))
                return self

            def predict(self, X_test):
                return np.zeros((len(X_test), 2))

        expected_X = np.concatenate([X[:12], X[12:20]], axis=0)
        expected_y = np.concatenate([y[:12], y[12:20]], axis=0)
        with patch("clear.CLEAR_Regression", SpyClear):
            for runner in (methods.run_clear_oob, methods.run_clear_plus_oob):
                intervals = runner(X[:12], y[:12], X[12:20], y[12:20], X[20:23], 0.2)
                self.assertEqual(intervals.shape, (3, 2))
        self.assertIn("clear-oob", methods.METHOD_REGISTRY)
        self.assertIn("clear-plus-oob", methods.METHOD_REGISTRY)
        for offset in (0, 3):
            self.assertEqual(seen[offset][1]["calibration_mode"], "oob")
            assert_array_equal(seen[offset + 1][1], expected_X)
            assert_array_equal(seen[offset + 1][2], expected_y)
            assert_array_equal(seen[offset + 2][1], expected_X)
            assert_array_equal(seen[offset + 2][2], expected_y)

    def test_zero_aleatoric_fixed_components_match_pcs_required_score_formula(self):
        center = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
        ep_left = np.array([0.2, 0.4, 0.3, 0.5, 0.25, 0.35])
        ep_right = np.array([0.3, 0.2, 0.5, 0.25, 0.4, 0.3])
        y = np.array([-0.3, 0.7, 0.4, 2.1, 1.8, 2.9])
        epistemic = {
            "median": center,
            "lower": center - ep_left,
            "upper": center + ep_right,
        }
        aleatoric = {"median": center, "lower": center, "upper": center}
        model = RegressionUQ(
            method="clear",
            alpha=0.2,
            lambda_grid=[1.0],
            beta_grid=[0.0],
        )
        model.calibrate_from_components(y, epistemic, aleatoric)
        expected_scores = required_scale_scores(y, center, ep_left, ep_right)
        expected_gamma = exact_decimal_score_quantile(expected_scores, alpha=0.2)
        self.assertEqual(model.optimal_lambda, 1.0)
        self.assertEqual(model.beta, 0.0)
        self.assertEqual(model.gamma, expected_gamma)


class LegacyCompatibilityTests(unittest.TestCase):
    def test_pcs_factory_accepts_and_forwards_gamma_policy(self):
        from regression import PCS_Regression

        model = PCS_Regression(
            base_models={"lr": LinearRegression()},
            n_boot=2,
            gamma_policy="legacy_binary",
        )
        self.assertEqual(model.gamma_policy, "legacy_binary")

    def test_old_imports_factories_helpers_and_call_patterns(self):
        from clear import CLEAR_Regression, _coverage_width, components_from_arrays
        from regression import PCS_Regression, two_sided_pinball_loss

        X, y = pcs_fixture()
        legacy_pcs = PCS_Regression(
            base_models={"lr": LinearRegression(fit_intercept=False)},
            n_boot=7,
            alpha=0.2,
            seed=17,
            gamma_policy="legacy_binary",
            gamma_min=1.0,
            gamma_max=25.0,
            calibration_tol=1e-8,
        ).train(X[:24], y[:24])
        legacy_pcs.calibrate(X[24:40], y[24:40])
        self.assertIsInstance(legacy_pcs, RegressionUQ)
        assert_allclose(legacy_pcs.predict(X[40:]), THREAD_SAFE_PCS_GOLDEN, atol=1e-12)

        clear, X_test = fitted_clear("clear")
        Xc, yc = clear_fixture()
        legacy_clear = CLEAR_Regression(
            alpha=0.2,
            n_bootstraps=3,
            model="linear",
            random_state=31,
            n_jobs=1,
            lambda_grid=[0.0, 0.2, 1.0],
            beta_grid=[0.0],
            beta_grid_size=1,
        ).train(Xc[:30], yc[:30])
        legacy_clear.calibrate(Xc[30:44], yc[30:44])
        self.assertIsInstance(legacy_clear, RegressionUQ)
        assert_array_equal(legacy_clear.predict(X_test), clear.predict(X_test))

        built = components_from_arrays(
            [0.0], [-1.0], [1.0], [0.0], [-0.5], [0.5]
        )
        self.assertEqual(set(built), {"epistemic", "aleatoric"})
        self.assertEqual(_coverage_width([0.0], [-1.0], [1.0]), (1.0, 2.0, 1))
        self.assertTrue(np.isfinite(two_sided_pinball_loss([0.0], [-1.0], [1.0], 0.2)))


if __name__ == "__main__":
    unittest.main()
