from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "studentized17_screened_native_oob", HERE / "run_screened_native_oob.py"
)
assert SPEC is not None and SPEC.loader is not None
screened = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = screened
SPEC.loader.exec_module(screened)

ANALYSIS_SPEC = importlib.util.spec_from_file_location(
    "studentized17_screened_native_analysis_test",
    HERE / "analyze_screened_native_oob.py",
)
assert ANALYSIS_SPEC is not None and ANALYSIS_SPEC.loader is not None
screened_analysis = importlib.util.module_from_spec(ANALYSIS_SPEC)
sys.modules[ANALYSIS_SPEC.name] = screened_analysis
ANALYSIS_SPEC.loader.exec_module(screened_analysis)


class ConstantScale(BaseEstimator, RegressorMixin):
    def __init__(self, value: float = 1.0):
        self.value = value

    def fit(self, X, y):
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):
        return np.full(len(X), self.value, dtype=float)


def test_screened_candidate_registry_is_frozen_native_oob_family():
    candidates = screened.build_scale_candidates(100)
    assert tuple(candidates) == (
        "rf_leaf5_mf033",
        "rf_leaf5_mf100",
        "rf_leaf10_mf033",
        "rf_leaf10_mf100",
        "et_leaf5_mf033",
        "et_leaf5_mf100",
        "et_leaf10_mf033",
        "et_leaf10_mf100",
    )
    for name, model in candidates.items():
        params = model.get_params(deep=False)
        assert params["n_estimators"] == 100
        assert params["min_samples_leaf"] in {5, 10}
        assert params["max_features"] in {0.33, 1.0}
        assert params["random_state"] == 42
        assert params["n_jobs"] == 1
        assert params["bootstrap"] is True
        assert params["oob_score"] is True
        assert type(model).__name__ == (
            "RandomForestRegressor" if name.startswith("rf_") else "ExtraTreesRegressor"
        )
    assert screened.SCREEN_METRIC == "absolute_oob_residual_rmse"
    assert screened.FLOOR_POLICY == "source_no_relative_floor"


def test_screen_selects_minimum_validation_rmse_and_ties_by_order():
    X = np.arange(30, dtype=float).reshape(10, 3)
    residual = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2], dtype=float)
    train = np.arange(5, dtype=np.int64)
    validation = np.arange(5, 10, dtype=np.int64)
    candidates = {
        "bad": ConstantScale(1.0),
        "best_first": ConstantScale(2.0),
        "best_tied": ConstantScale(2.0),
    }
    selected, records, predictions, scores, seconds = screened.screen_scale_candidates(
        candidates, X, residual, train, validation
    )
    assert selected == "best_first"
    np.testing.assert_allclose(scores, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(predictions[1], residual[validation])
    assert [record["status"] for record in records] == ["ok", "ok", "ok"]
    assert seconds >= 0


def test_rf_and_extra_trees_native_oob_predictions_exclude_focal_target():
    rng = np.random.default_rng(123)
    X = rng.normal(size=(260, 5))
    residual = np.abs(X[:, 0] - X[:, 1]) + rng.uniform(0.1, 0.3, len(X))
    changed = residual.copy()
    changed[0] += 1000
    candidates = screened.build_scale_candidates(80)
    for name in ("rf_leaf5_mf033", "et_leaf5_mf033"):
        original = candidates[name].fit(X, residual)
        perturbed = screened.build_scale_candidates(80)[name].fit(X, changed)
        original_scale, original_counts = screened.native.explicit_native_oob_prediction(
            original, X
        )
        changed_scale, changed_counts = screened.native.explicit_native_oob_prediction(
            perturbed, X
        )
        assert original_counts[0] == changed_counts[0]
        assert original_scale[0] == changed_scale[0]
        assert np.any(original_scale[1:] != changed_scale[1:])


def test_identity_binds_screen_rows_and_candidate_registry():
    source = {
        "screen_train_ids": np.array([0, 1, 2]),
        "screen_validation_ids": np.array([3]),
        "manifest_hash": "manifest",
        "center_component_hash": "center",
        "pool_ids": np.array([0, 1, 2, 3]),
        "test_row_hash": "test",
        "dataset_content_hash": "dataset",
    }
    identity = screened._identity("fixture", 777, source, 100)
    changed = dict(source)
    changed["screen_train_ids"] = np.array([0, 1])
    changed["screen_validation_ids"] = np.array([2, 3])
    changed_identity = screened._identity("fixture", 777, changed, 100)
    assert screened.runner.canonical_hash(identity) != screened.runner.canonical_hash(
        changed_identity
    )
    assert len(identity["candidate_registry"]) == 8
    assert identity["screen_metric"] == "absolute_oob_residual_rmse"


def test_fixed_native_loader_accepts_canonical_superset(tmp_path):
    path = tmp_path / "fixed.csv"
    pd.DataFrame(
        [
            {"dataset": "wanted", "seed": 777, "interval_score": 1.0},
            {"dataset": "extra", "seed": 778, "interval_score": 2.0},
        ]
    ).to_csv(path, index=False)
    loaded = screened_analysis.load_fixed_native(path, {("wanted", 777)})
    assert set(loaded) == {("wanted", 777)}
    assert loaded[("wanted", 777)]["interval_score"] == 1.0


def test_dataset_bootstrap_provenance_is_deterministic():
    frame = pd.DataFrame(
        {
            "dataset": ["c", "a", "b"],
            "score_ratio_to_fixed_native": [1.2, 0.8, 1.0],
            "coverage_delta_to_fixed_native": [0.03, -0.01, 0.01],
            "width_ratio_to_fixed_native": [0.9, 1.1, 1.0],
        }
    )
    first = screened_analysis.fixed_native_dataset_bootstrap(frame)
    second = screened_analysis.fixed_native_dataset_bootstrap(frame)
    assert first == second
    assert first["schema"] == "screened_native_fixed_dataset_bootstrap_v1"
    assert first["seed"] == 20260715
    assert first["resamples"] == 100_000
    assert first["dataset_order"] == ["a", "b", "c"]
    assert first["resample_index_sha256"] == (
        "9a3397d706ea42bc3463a465ceacf5af36db56d007315d597d4f4491e942bd9b"
    )
    assert first["metrics"]["score_ratio_to_fixed_native"]["quantiles"] == {
        "0.025": 0.8000000000000002,
        "0.5": 1.0,
        "0.975": 1.2,
    }