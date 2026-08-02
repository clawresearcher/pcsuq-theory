from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "studentized17_artifact_analysis", HERE / "analyze_existing_oob_artifacts.py"
)
assert SPEC is not None and SPEC.loader is not None
analysis = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = analysis
SPEC.loader.exec_module(analysis)


def test_artifact_scale_geometry_uses_interval_bounds_relative_to_center():
    arrays = {
        "center_pool_oob": np.array([10.0, 20.0]),
        "center_test": np.array([30.0]),
        "epistemic_lower_pool_oob": np.array([8.0, 19.0]),
        "epistemic_upper_pool_oob": np.array([13.0, 24.0]),
        "epistemic_lower_test": np.array([25.0]),
        "epistemic_upper_test": np.array([32.0]),
        "aleatoric_pool_lower": np.array([-4.0, -2.0]),
        "aleatoric_pool_median": np.array([1.0, 0.0]),
        "aleatoric_pool_upper": np.array([2.0, 6.0]),
        "aleatoric_test_lower": np.array([-3.0]),
        "aleatoric_test_median": np.array([1.0]),
        "aleatoric_test_upper": np.array([5.0]),
    }
    half_pool, half_test = analysis.candidate_scale("aleatoric_half_span", arrays)
    np.testing.assert_array_equal(half_pool, [3.0, 4.0])
    np.testing.assert_array_equal(half_test, [4.0])

    l2_pool, l2_test = analysis.candidate_scale(
        "aleatoric_half_span_plus_epistemic_l2", arrays
    )
    np.testing.assert_allclose(l2_pool, [np.hypot(3.0, 3.0), np.hypot(4.0, 4.0)])
    np.testing.assert_allclose(l2_test, [np.hypot(4.0, 5.0)])


def test_artifact_root_discovery_is_fail_closed(tmp_path):
    jobs = tmp_path / "extracted-deadbeef" / "jobs"
    (jobs / analysis.DATASETS[0] / f"seed_{analysis.SEEDS[0]}").mkdir(parents=True)
    assert analysis.resolve_artifact_jobs(tmp_path) == jobs

    second = tmp_path / "extracted-cafebabe" / "jobs"
    second.mkdir(parents=True)
    try:
        analysis.resolve_artifact_jobs(tmp_path)
    except ValueError as exc:
        assert "exactly one" in str(exc)
    else:
        raise AssertionError("multiple externalized jobs trees must fail")
