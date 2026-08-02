from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "studentized17_native_rf_oob", HERE / "run_native_rf_oob.py"
)
assert SPEC is not None and SPEC.loader is not None
native = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = native
SPEC.loader.exec_module(native)


def test_explicit_oob_prediction_matches_sklearn_and_has_coverage():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(180, 5))
    residual = np.abs(X[:, 0] - 0.5 * X[:, 1]) + rng.uniform(0.1, 0.4, len(X))
    model = native.scale_model(60).fit(X, residual)

    prediction, counts = native.explicit_native_oob_prediction(model, X)

    np.testing.assert_allclose(prediction, model.oob_prediction_, rtol=0, atol=1e-12)
    assert counts.min() > 0
    assert np.isfinite(prediction).all()
    assert (prediction >= 0).all()


def test_focal_residual_target_cannot_change_its_native_oob_scale_prediction():
    rng = np.random.default_rng(15)
    X = rng.normal(size=(220, 4))
    residual = np.abs(X[:, 0]) + rng.uniform(0.05, 0.3, len(X))
    changed = residual.copy()
    changed[0] += 1000.0

    original_model = native.scale_model(80).fit(X, residual)
    changed_model = native.scale_model(80).fit(X, changed)
    original_prediction, original_counts = native.explicit_native_oob_prediction(
        original_model, X
    )
    changed_prediction, changed_counts = native.explicit_native_oob_prediction(
        changed_model, X
    )

    assert original_counts[0] == changed_counts[0]
    assert original_prediction[0] == changed_prediction[0]
    assert np.any(original_prediction[1:] != changed_prediction[1:])


def test_native_scale_model_is_fixed_rf_absolute_residual_regressor():
    model = native.scale_model(100)
    params = model.get_params(deep=False)
    assert params["n_estimators"] == 100
    assert params["min_samples_leaf"] == 5
    assert params["max_features"] == 0.33
    assert params["random_state"] == 42
    assert params["n_jobs"] == 1
    assert params["bootstrap"] is True
    assert params["oob_score"] is True
    assert native.PROTOCOL == "native_rf_oob_absolute_residual_v2"
    assert native.FLOOR_POLICY == "source_no_relative_floor"
    assert str(native.DEFAULT_ARTIFACT_ROOT).endswith(
        "/aligned-oob-17/full-feature-merged-v2/jobs"
    )
    assert str(native.DEFAULT_REFERENCE_ROWS).endswith(
        "/aligned-oob-17/full-feature-merged-v2/aggregate/combined_rows.csv"
    )


def test_dataset_content_hash_binds_feature_space_and_mismatch_fails_closed():
    X = np.arange(24, dtype=float).reshape(6, 4)
    y = np.linspace(0.0, 1.0, 6)
    full_features = ("a", "b", "c", "d")
    renamed_features = ("a", "b", "c", "other")

    full_hash = native.dataset_content_hash(X, y, full_features)
    assert full_hash != native.dataset_content_hash(X, y, renamed_features)
    assert full_hash != native.dataset_content_hash(X[:, :3], y, full_features[:3])
    native.require_matching_dataset_content(
        full_hash, full_hash, dataset="fixture", seed=777
    )
    with pytest.raises(AssertionError, match="dataset content/feature mismatch"):
        native.require_matching_dataset_content(
            full_hash,
            native.dataset_content_hash(X[:, :3], y, full_features[:3]),
            dataset="fixture",
            seed=777,
        )
