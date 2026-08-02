from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("studentized17_run", HERE / "run.py")
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


class RecordingMemorizer(BaseEstimator, RegressorMixin):
    fit_row_ids: list[np.ndarray] = []
    predict_row_ids: list[np.ndarray] = []

    def fit(self, X, y):
        rows = np.asarray(X)[:, 0].astype(int)
        type(self).fit_row_ids.append(rows.copy())
        self.lookup_ = dict(zip(rows, np.asarray(y, dtype=float)))
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        rows = np.asarray(X)[:, 0].astype(int)
        type(self).predict_row_ids.append(rows.copy())
        return np.asarray([self.lookup_.get(row, self.mean_) for row in rows])


def test_manual_score_rank_and_intervals_match_regression_uq():
    y_score = np.array([0.0, 2.0, 5.0, 9.0, 3.0, 8.0, 1.0, 7.0, 4.0, 6.0])
    center_score = np.array([0.0, 1.0, 2.0, 5.0, 2.0, 5.0, 0.0, 3.0, 2.0, 2.0])
    scale_score = np.array([1.0, 2.0, 1.5, 4.0, 0.5, 3.0, 2.0, 2.0, 1.0, 8.0])
    center_test = np.array([-2.0, 3.0, 11.0])
    scale_test = np.array([0.25, 2.0, 5.0])

    scores = np.abs(y_score - center_score) / scale_score
    rank = math.ceil((len(scores) + 1) * (1 - runner.ALPHA))
    q = np.sort(scores)[rank - 1]
    expected = np.column_stack(
        [center_test - q * scale_test, center_test + q * scale_test]
    )

    policy, intervals, manual = runner.calibrate_and_predict(
        "studentized",
        y_score,
        center_score,
        center_test,
        scale_score=scale_score,
        scale_test=scale_test,
    )

    assert manual.rank == rank
    assert manual.q == q == policy.gamma
    np.testing.assert_array_equal(policy.calibration_scores_, scores)
    np.testing.assert_array_equal(intervals, expected)


def test_jsonable_distinguishes_nan_and_signed_infinity():
    assert runner._jsonable(float("nan")) == "NaN"
    assert runner._jsonable(float("inf")) == "Infinity"
    assert runner._jsonable(float("-inf")) == "-Infinity"


def test_interval_score_matches_halved_pinball_identity():
    y = np.array([-2.0, 0.5, 4.0, 10.0])
    intervals = np.array([[-1.0, 2.0], [-1.0, 1.0], [1.0, 3.0], [8.0, 9.0]])
    metrics = runner.regression_metrics(y, intervals, alpha=0.1)
    lower, upper = intervals[:, 0], intervals[:, 1]
    direct = np.mean(
        upper
        - lower
        + 20.0 * (lower - y) * (y < lower)
        + 20.0 * (y - upper) * (y > upper)
    )
    assert metrics["interval_score"] == pytest.approx(direct)
    assert metrics["interval_score"] == 40.0 * metrics["halved_two_sided_pinball"]


def test_positive_global_scale_multiplication_leaves_intervals_invariant():
    y_score = np.arange(10.0)
    center_score = y_score + np.linspace(-2.0, 2.0, 10)
    center_test = np.array([0.5, 3.5, 7.5])
    scale_score = np.linspace(0.2, 2.0, 10)
    scale_test = np.array([0.1, 1.0, 4.0])

    _, base, _ = runner.calibrate_and_predict(
        "studentized",
        y_score,
        center_score,
        center_test,
        scale_score=scale_score,
        scale_test=scale_test,
    )
    _, multiplied, _ = runner.calibrate_and_predict(
        "studentized",
        y_score,
        center_score,
        center_test,
        scale_score=37.0 * scale_score,
        scale_test=37.0 * scale_test,
    )
    np.testing.assert_allclose(multiplied, base, rtol=2e-15, atol=2e-15)


def test_zero_scale_rules_and_typed_unattainable():
    scores = runner.studentized_scores(
        np.array([1.0, 2.0, 4.0]),
        np.array([1.0, 0.0, 4.0]),
        np.zeros(3),
    )
    np.testing.assert_array_equal(scores[[0, 2]], np.zeros(2))
    assert math.isinf(scores[1]) and scores[1] > 0
    selected_infinity = runner.exact_rank(scores, alpha=0.25)
    assert not selected_infinity.attainable
    assert selected_infinity.reason == "selected_score_infinite"

    with pytest.raises(runner.UnattainableCalibrationError) as caught:
        runner.calibrate_and_predict(
            "studentized",
            np.array([1.0, 2.0, 4.0]),
            np.array([1.0, 0.0, 4.0]),
            np.array([3.0]),
            scale_score=np.zeros(3),
            scale_test=np.ones(1),
            alpha=0.25,
        )
    assert caught.value.result.reason == "selected_score_infinite"

    rank_n_plus_one = runner.exact_rank(np.array([0.0]), alpha=0.1)
    assert not rank_n_plus_one.attainable
    assert rank_n_plus_one.rank == 2
    assert rank_n_plus_one.reason == "rank_n_plus_one"


@pytest.mark.parametrize("target", ["abs", "squared", "logabs"])
def test_target_transform_inverse_and_declared_floor(target):
    residual = np.array([0.0, 1.0, 4.0, 9.0])
    response = np.array([0.0, 3.0, 8.0, 10.0])
    transformed, transform = runner.prepare_scale_target(residual, target, response)
    recovered = runner.inverse_scale_prediction(transformed, transform)
    np.testing.assert_allclose(recovered, residual, rtol=2e-15, atol=2e-15)

    processed, floor = runner.apply_scale_floor(
        np.array([0.0, 0.01, 2.0]),
        residual,
        response,
        "median_fraction_0.05",
    )
    assert floor == pytest.approx(0.2)
    np.testing.assert_allclose(processed, [0.2, 0.2, 2.0])

    source, source_floor = runner.apply_scale_floor(
        np.array([0.0, 0.01, 2.0]),
        residual,
        response,
        "source_no_relative_floor",
    )
    assert source_floor == 0.0
    np.testing.assert_array_equal(source, [0.0, 0.01, 2.0])

    negative_prediction = np.array([-4.0])
    inverted = runner.inverse_scale_prediction(negative_prediction, transform)
    if target == "logabs":
        assert inverted[0] == pytest.approx(math.exp(-4.0) - transform.delta)
    else:
        assert inverted[0] == 0.0


def test_fixed_split_is_uncapped_and_preserves_exact_outer_partition():
    n_rows = 7001
    pool_ids, test_ids, train_ids, calibration_ids = runner.fixed_split_rows(
        n_rows, 777, 0.5
    )
    expected_pool, expected_test = train_test_split(
        np.arange(n_rows, dtype=np.int64),
        train_size=0.8,
        random_state=777,
        shuffle=True,
    )
    expected_train, expected_calibration = train_test_split(
        expected_pool,
        train_size=0.5,
        random_state=777,
        shuffle=True,
    )

    assert len(pool_ids) > 5000
    np.testing.assert_array_equal(pool_ids, expected_pool)
    np.testing.assert_array_equal(test_ids, expected_test)
    np.testing.assert_array_equal(train_ids, expected_train)
    np.testing.assert_array_equal(calibration_ids, expected_calibration)
    assert set(pool_ids).isdisjoint(test_ids)
    assert set(train_ids).isdisjoint(calibration_ids)
    assert set(train_ids) | set(calibration_ids) == set(pool_ids)


def test_source_rf_rf_matches_direct_source_style_fixture():
    rng = np.random.default_rng(123)
    X = rng.normal(size=(100, 4))
    y = 2 * X[:, 0] - X[:, 1] + 0.5 * rng.normal(size=len(X))
    candidate = runner.FIXED_CANDIDATES["source_rf_rf_abs_50"]
    rows, arrays, _ = runner.run_fixed_candidates(
        X, y, dataset="data_energy_efficiency", seed=777, candidates=[candidate]
    )

    _, test_ids, train_ids, calibration_ids = runner.fixed_split_rows(len(y), 777, 0.5)
    config = dict(
        n_estimators=100,
        min_samples_leaf=5,
        max_features=0.33,
        random_state=42,
        n_jobs=1,
    )
    mean_model = RandomForestRegressor(**config).fit(X[train_ids], y[train_ids])
    train_residual = np.abs(y[train_ids] - mean_model.predict(X[train_ids]))
    scale_model = RandomForestRegressor(**config).fit(X[train_ids], train_residual)
    center_calib = mean_model.predict(X[calibration_ids])
    scale_calib = np.abs(scale_model.predict(X[calibration_ids]))
    scores = np.abs(y[calibration_ids] - center_calib) / scale_calib
    rank = math.ceil((len(scores) + 1) * 0.9)
    q = np.sort(scores)[rank - 1]
    center_test = mean_model.predict(X[test_ids])
    scale_test = np.abs(scale_model.predict(X[test_ids]))
    expected = np.column_stack(
        [center_test - q * scale_test, center_test + q * scale_test]
    )

    actual = arrays["source_rf_rf_abs_50__interval_studentized"]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
    assert rows.loc[rows.method == "studentized", "q"].item() == q
    additive = rows.loc[rows.method == "additive"].iloc[0]
    studentized = rows.loc[rows.method == "studentized"].iloc[0]
    assert additive.fit_seconds == additive.center_fit_seconds
    assert additive.scale_fit_seconds == 0
    assert studentized.fit_seconds == pytest.approx(
        studentized.center_fit_seconds + studentized.scale_fit_seconds
    )


def test_oof5_is_one_prediction_per_inner_train_row_and_excludes_other_rows(
    monkeypatch,
):
    X = np.column_stack([np.arange(80), np.sin(np.arange(80))])
    y = np.arange(80, dtype=float) ** 2
    _, test_ids, train_ids, calibration_ids = runner.fixed_split_rows(
        len(y), 777, 0.75
    )
    RecordingMemorizer.fit_row_ids = []
    RecordingMemorizer.predict_row_ids = []
    target = runner.fit_oof5_residual_target(
        X[train_ids], y[train_ids], RecordingMemorizer(), 777
    )

    predicted_ids = np.concatenate(RecordingMemorizer.predict_row_ids)
    unique, counts = np.unique(predicted_ids, return_counts=True)
    np.testing.assert_array_equal(np.sort(unique), np.sort(train_ids))
    np.testing.assert_array_equal(counts, np.ones(len(train_ids), dtype=int))
    forbidden = set(calibration_ids) | set(test_ids)
    assert all(set(fit_ids) <= set(train_ids) for fit_ids in RecordingMemorizer.fit_row_ids)
    assert all(not (set(fit_ids) & forbidden) for fit_ids in RecordingMemorizer.fit_row_ids)
    assert np.isfinite(target.center_predictions).all()
    assert set(target.fold_assignment) == set(range(5))

    full_center = RecordingMemorizer().fit(X[train_ids], y[train_ids])
    in_sample = np.abs(y[train_ids] - full_center.predict(X[train_ids]))
    assert np.all(in_sample == 0)
    assert np.any(target.residuals != in_sample)

    monkeypatch.setattr(runner, "build_model", lambda name: LinearRegression())
    candidate = runner.Candidate(
        "oof_fixture",
        "fixed",
        "center",
        "scale",
        "abs",
        "median_fraction_0.05",
        0.75,
        residual_source="oof5",
    )
    _, arrays, audits = runner.run_fixed_candidates(
        X, y, dataset="data_energy_efficiency", seed=777, candidates=[candidate]
    )
    prefix = "oof_fixture__"
    np.testing.assert_array_equal(arrays[prefix + "train_row_ids"], train_ids)
    np.testing.assert_allclose(
        arrays[prefix + "oof_residual_target"],
        np.abs(y[train_ids] - arrays[prefix + "oof_center_predictions"]),
    )
    assert str(arrays[prefix + "residual_source"].item()) == "oof5"
    assert audits[0]["oof5"]["fold_assignment_hash"] == str(
        arrays[prefix + "oof_fold_assignment_hash"].item()
    )


def test_q90_scale_constructors_and_nonnegative_predictions():
    qrf = runner.build_model("qrf_q90")
    qrf_params = qrf.get_params()
    assert {
        key: qrf_params[key]
        for key in (
            "n_estimators",
            "default_quantiles",
            "min_samples_leaf",
            "max_features",
            "random_state",
            "n_jobs",
        )
    } == {
        "n_estimators": 100,
        "default_quantiles": 0.9,
        "min_samples_leaf": 5,
        "max_features": 0.33,
        "random_state": 42,
        "n_jobs": 1,
    }
    qxgb = runner.build_model("qxgb_q90")
    qxgb_params = qxgb.get_params()
    assert qxgb_params["objective"] == "reg:quantileerror"
    assert qxgb_params["quantile_alpha"] == 0.9
    assert qxgb_params["random_state"] == 42
    assert qxgb_params["n_jobs"] == 1

    rng = np.random.default_rng(4)
    X = rng.normal(size=(30, 3))
    target = np.abs(X[:, 0]) + 0.2
    transform = runner.TargetTransform("abs", 0.0, 0.0)
    for model in (qrf, qxgb):
        model.fit(X, target)
        scale = runner.inverse_scale_prediction(model.predict(X[:7]), transform)
        assert np.isfinite(scale).all()
        assert np.all(scale >= 0)

    with pytest.raises(ValueError, match="untransformed abs"):
        runner.Candidate(
            "invalid_q90",
            "fixed",
            "source_xgb",
            "qrf_q90",
            "squared",
            "median_fraction_0.05",
        )


def test_candidate_label_and_residual_source_change_resume_identity():
    base = runner.FIXED_CANDIDATES["xgb_rf_abs_75"]
    assert base.residual_source == "in_sample"
    identities = []
    for candidate in (
        base,
        replace(base, label="renamed_candidate"),
        replace(base, residual_source="oof5"),
    ):
        identity = runner.job_identity(
            track="fixed",
            dataset="data_energy_efficiency",
            seed=777,
            candidates=[candidate],
            b_ep=100,
            b_scale=100,
            dataset_hash="sha256:fixture",
        )
        identities.append(runner.canonical_hash(identity))
    assert len(set(identities)) == 3


def test_oob_scale_predictions_use_only_excluding_fits_and_survive_inbag_perturbation():
    X_pool = np.arange(24.0).reshape(12, 2)
    target = 1.0 + 0.1 * X_pool[:, 0]
    X_test = np.array([[1.5, 2.5], [8.5, 9.5]])
    transform = runner.TargetTransform("abs", 0.0, 0.0)
    plan = runner.coverage_completed_bootstrap_plan(12, 3, 20260714)
    bundle = runner.fit_bagged_scale_bundle(
        X_pool, target, X_test, LinearRegression(), transform, plan
    )

    expected_counts = plan.oob_mask.sum(axis=0)
    np.testing.assert_array_equal(plan.oob_counts, expected_counts)
    assert np.all(expected_counts >= 1)
    for row in range(len(X_pool)):
        eligible = bundle.original_scale_pool_predictions[plan.oob_mask[:, row], row]
        assert bundle.raw_scale_pool[row] == np.median(eligible)
        for fit_index, draw in enumerate(plan.indices):
            assert plan.oob_mask[fit_index, row] == (row not in draw)

    perturbed = bundle.original_scale_pool_predictions.copy()
    perturbed[~plan.oob_mask] += 1e12
    reconstructed = runner.aggregate_oob_median(perturbed, plan.oob_mask)
    np.testing.assert_array_equal(reconstructed, bundle.raw_scale_pool)


def test_oob_label_claims_and_paired_center_test_hashes(monkeypatch):
    monkeypatch.setattr(
        runner,
        "build_center_screening_candidates",
        lambda: {"OLS": LinearRegression()},
    )
    monkeypatch.setattr(
        runner,
        "build_scale_screening_candidates",
        lambda selected: {"selected_center_clone": LinearRegression()},
    )
    rng = np.random.default_rng(88)
    X = rng.normal(size=(70, 3))
    y = X[:, 0] - X[:, 1] + rng.normal(scale=0.5, size=len(X))
    candidate = runner.OOB_CANDIDATES["oob_selected_center_clone_abs"]
    rows, arrays, audit = runner.run_oob_candidates(
        X,
        y,
        dataset="data_energy_efficiency",
        seed=777,
        candidates=[candidate],
        b_ep=3,
        b_scale=3,
    )

    assert set(rows["protocol"]) == {"two_stage_approximately_oob"}
    assert set(rows["strict_response_exclusion"]) == {False}
    assert audit["claims"]["two_stage_oob"] is True
    assert audit["claims"]["strict_response_exclusion"] is False
    assert audit["claims"]["strict_leave_one_response_out_claim"] is False
    assert rows["center_component_hash"].nunique() == 1
    assert rows["test_row_hash"].nunique() == 1
    additive = rows.loc[rows.method == "additive"].iloc[0]
    studentized = rows.loc[rows.method == "studentized"].iloc[0]
    assert additive.scale_fit_seconds == 0
    assert additive.fit_seconds == additive.center_fit_seconds
    assert studentized.fit_seconds == pytest.approx(
        studentized.center_fit_seconds + studentized.scale_fit_seconds
    )
    np.testing.assert_allclose(
        arrays["oob_selected_center_clone_abs__interval_additive"].mean(axis=1),
        arrays["center_test"],
        rtol=1e-15,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        arrays["oob_selected_center_clone_abs__interval_studentized"].mean(axis=1),
        arrays["center_test"],
        rtol=1e-15,
        atol=1e-15,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"B_ep": 6},
        {"candidate_registry": [{"label": "different"}]},
        {"config_version": "different_config"},
    ],
)
def test_resume_rejects_changed_b_candidate_or_config(tmp_path, change):
    identity = {
        "B_ep": 5,
        "candidate_registry": [{"label": "oob_screened_abs"}],
        "config_version": runner.CONFIG_VERSION,
    }
    original_hash = runner.canonical_hash(identity)
    changed = {**identity, **change}
    changed_hash = runner.canonical_hash(changed)
    assert changed_hash != original_hash

    paths = runner.job_paths(tmp_path, "oob", "data_energy_efficiency", 777)
    paths["root"].mkdir(parents=True)
    pd.DataFrame(
        [
            {"job_identity_hash": original_hash},
            {"job_identity_hash": original_hash},
        ]
    ).to_csv(paths["rows"], index=False)
    np.savez_compressed(paths["arrays"], job_identity_hash=np.asarray(original_hash))
    paths["audit"].write_text(
        json.dumps({"status": "ok", "job_identity_hash": original_hash})
    )

    assert runner.validate_complete_job(paths, original_hash, 2)
    with pytest.raises(runner.ResumeIdentityError):
        runner.validate_complete_job(paths, changed_hash, 2)
