from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_protocol import (  # noqa: E402
    TALENT_METHODS,
    MethodId,
    canonical_config_hash,
    hash_row_ids,
    talent_rng_substreams,
)
from talent_dataset_adapter import load_talent_regression_dataset  # noqa: E402
from unified_uq import RegressionUQ, exact_conformal_order  # noqa: E402


RUNNER_PATH = ROOT / "notes/unified-uq/talent100/talent_oob_benchmark_runner.py"
CPU_ACT = Path("/root/repos/TALENT/example_datasets/cpu_act")


def _load_runner():
    name = "talent_oob_benchmark_runner_protocol_tests"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_main_outer_rows_equal_direct_sklearn_and_test_hashes_change():
    runner = _load_runner()
    data = load_talent_regression_dataset(CPU_ACT, materialize_encoded=False)
    rows_777 = runner.make_talent_rows(data, 777)
    rows_778 = runner.make_talent_rows(data, 778)
    rows_777_again = runner.make_talent_rows(data, 777)

    all_ids = np.asarray(data.train.row_ids + data.val.row_ids + data.test.row_ids)
    expected_fit, expected_test = train_test_split(
        np.arange(len(all_ids)), test_size=0.2, random_state=777, shuffle=True
    )
    assert rows_777.fit_pool_row_ids == tuple(all_ids[expected_fit])
    assert rows_777.test_row_ids == tuple(all_ids[expected_test])
    assert hash_row_ids(rows_777.test_row_ids) != hash_row_ids(rows_778.test_row_ids)
    assert rows_777.screen_train_row_ids != rows_778.screen_train_row_ids
    assert rows_777.screen_train_row_ids == rows_777_again.screen_train_row_ids
    assert rows_777.screen_validation_row_ids == rows_777_again.screen_validation_row_ids
    assert set(rows_777.screen_train_row_ids).isdisjoint(rows_777.screen_validation_row_ids)
    assert set(rows_777.screen_train_row_ids) | set(rows_777.screen_validation_row_ids) == set(rows_777.fit_pool_row_ids)
    assert talent_rng_substreams(777) == talent_rng_substreams(777)
    assert talent_rng_substreams(777) != talent_rng_substreams(778)


def test_official_sensitivity_preserves_official_test_and_train_mean_scope():
    runner = _load_runner()
    data = load_talent_regression_dataset(CPU_ACT, materialize_encoded=False)
    rows = runner.make_talent_rows(
        data, 777, protocol_family=runner.SENSITIVITY_PROTOCOL_FAMILY
    )
    assert rows.fit_pool_row_ids == data.train.row_ids + data.val.row_ids
    assert rows.test_row_ids == data.test.row_ids
    assert rows.numeric_imputation_fit_row_ids == data.train.row_ids
    assert set(rows.fit_pool_row_ids).isdisjoint(rows.test_row_ids)
    assert set(rows.screen_train_row_ids).isdisjoint(rows.screen_validation_row_ids)
    assert set(rows.screen_train_row_ids) | set(rows.screen_validation_row_ids) == set(rows.fit_pool_row_ids)


def test_talent_manifest_explicit_additive_roles_and_empirical_claim():
    runner = _load_runner()
    raw = load_talent_regression_dataset(CPU_ACT, materialize_encoded=False)
    rows = runner.make_talent_rows(raw, 777)
    from talent_dataset_adapter import transform_talent_regression_dataset
    data = transform_talent_regression_dataset(
        raw,
        numeric_imputation_fit_row_ids=rows.numeric_imputation_fit_row_ids,
        imputation_scope="main_outer_80_percent",
    )
    screen = SimpleNamespace(
        selected_name="OLS",
        selected_template=LinearRegression(n_jobs=1),
    )
    source_hashes = {"info.json": "sha256:" + "1" * 64}
    manifest = runner.make_manifest(
        data,
        rows,
        screen,
        seed=777,
        b_ep=20,
        b_al=10,
        n_jobs=1,
        max_encoded_bytes=2**30,
        source_hashes=source_hashes,
    )
    assert manifest.methods == TALENT_METHODS
    assert manifest.fit_pool_row_ids == rows.fit_pool_row_ids
    assert manifest.score_row_ids == manifest.fit_pool_row_ids
    assert manifest.additive_fit_row_ids == manifest.screen_train_row_ids
    assert manifest.additive_calibration_row_ids == manifest.screen_validation_row_ids
    assert manifest.test_row_ids == rows.test_row_ids
    assert manifest.preprocessing_discovery_row_ids == data.non_test.row_ids + data.test.row_ids
    assert manifest.additive_screening_reuses_calibration_labels is True
    assert manifest.additive_strict_conformal_theorem_claim is False
    assert manifest.row_cap is None
    assert manifest.source_file_hashes_hash == canonical_config_hash(source_hashes)


class CountingMeanRegressor(BaseEstimator, RegressorMixin):
    fit_calls = 0

    def __init__(self, offset=0.0):
        self.offset = offset

    def fit(self, X, y):
        type(self).fit_calls += 1
        self.mean_ = float(np.mean(y)) + self.offset
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def test_empirical_additive_one_clone_exact_rows_config_q_and_intervals():
    runner = _load_runner()
    CountingMeanRegressor.fit_calls = 0
    X_pool = np.arange(24.0).reshape(12, 2)
    y_pool = np.arange(1.0, 13.0)
    X_test = np.array([[100.0, 101.0], [102.0, 103.0]])
    train_pos = np.arange(9, dtype=np.int64)
    cal_pos = np.arange(9, 12, dtype=np.int64)
    pool_ids = tuple(f"pool:{index}" for index in range(12))
    rows = runner.TalentRows(
        official_train_row_ids=pool_ids[:8],
        official_validation_row_ids=pool_ids[8:],
        fit_pool_row_ids=pool_ids,
        screen_train_row_ids=tuple(pool_ids[index] for index in train_pos),
        screen_validation_row_ids=tuple(pool_ids[index] for index in cal_pos),
        test_row_ids=("test:0", "test:1"),
        preprocessing_discovery_row_ids=pool_ids + ("test:0", "test:1"),
        numeric_imputation_fit_row_ids=pool_ids,
        fit_pool_positions=np.arange(12, dtype=np.int64),
        test_positions=np.arange(2, dtype=np.int64),
        screen_train_positions=train_pos,
        screen_validation_positions=cal_pos,
    )
    template = CountingMeanRegressor(offset=0.25)
    result = runner.fit_empirical_additive(
        template, X_pool, y_pool, X_test, rows, alpha="0.25"
    )
    expected_center = np.mean(y_pool[train_pos]) + 0.25
    expected_scores = np.sort(np.abs(y_pool[cal_pos] - expected_center))
    rank = math.ceil((len(cal_pos) + 1) * 0.75)
    expected_q = expected_scores[rank - 1]
    assert CountingMeanRegressor.fit_calls == result.fit_count == 1
    assert result.fitted_model is not template
    assert runner._model_config(result.fitted_model) == runner._model_config(template)
    assert result.calibration_rank == rank
    assert result.q == expected_q
    np.testing.assert_array_equal(result.center_test, np.full(2, expected_center))
    np.testing.assert_array_equal(
        result.intervals,
        np.column_stack([result.center_test - expected_q, result.center_test + expected_q]),
    )
    assert hash_row_ids(rows.screen_train_row_ids) != hash_row_ids(rows.screen_validation_row_ids)


def test_talent_exact_rank_api_and_unattainable_metadata_contract():
    unattainable = RegressionUQ(method="additive", alpha="0.1")
    assert math.isinf(unattainable.calibrate_from_center([1.0], [0.0]))
    assert unattainable.calibration_count_ == 1
    assert unattainable.calibration_rank_ == 2
    assert unattainable.calibration_attainable_ is False

    # Binary float arithmetic produces 3.0000000000000004 here and wrongly
    # rounds to four. TALENT imports the public Decimal-backed order helper.
    assert exact_conformal_order(9, "0.7").rank == 3
    assert math.ceil((9 + 1) * (1.0 - 0.7)) == 4
    assert exact_conformal_order(8, "0.1").attainable is False
    attainable = exact_conformal_order(9, "0.1")
    assert attainable.rank == 9 and attainable.attainable is True


def test_canonical_seven_method_labels_include_empirical_not_theorem_label():
    assert len(TALENT_METHODS) == 7
    assert TALENT_METHODS[-1] is MethodId.ADDITIVE_SPLIT_EMPIRICAL_SHARED_SCREEN
    assert "conformal" not in TALENT_METHODS[-1].value
