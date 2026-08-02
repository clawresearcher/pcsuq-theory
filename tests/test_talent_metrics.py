from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_protocol import (  # noqa: E402
    TALENT_METHODS,
    MethodId,
    ProtocolId,
    canonical_config_hash,
    hash_row_ids,
    strict_pointwise_width_ratios,
    strict_talent_regression_metrics,
)


RUNNER_PATH = ROOT / "notes/unified-uq/talent100/talent_oob_benchmark_runner.py"


def _load_runner():
    name = "talent_oob_benchmark_runner_metric_tests"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _sha(character):
    return "sha256:" + character * 64


def _parameters(method):
    if method in {MethodId.ADDITIVE_OOB, MethodId.ADDITIVE_SPLIT_EMPIRICAL_SHARED_SCREEN}:
        return {"q": 1.0, "gamma": None, "lambda": None, "beta": None}
    if method is MethodId.PCS_UQ_OOB:
        return {"q": None, "gamma": 1.0, "lambda": None, "beta": None}
    if method is MethodId.PCS_UQ_PLUS_OOB:
        return {"q": None, "gamma": 1.0, "lambda": None, "beta": 0.1}
    if method is MethodId.CLEAR_PLUS_OOB:
        return {"q": None, "gamma": 1.0, "lambda": 1.0, "beta": 0.1}
    return {"q": None, "gamma": 1.0, "lambda": 1.0, "beta": None}


def _write_valid_artifact(tmp_path):
    runner = _load_runner()
    dataset = "fixture"
    seed = 777
    prefix = "fixture"
    paths = runner.job_paths(tmp_path, prefix, dataset, seed)
    paths["job_dir"].mkdir(parents=True, exist_ok=True)
    row_ids = ("fixture:test:0", "fixture:test:1", "fixture:test:2")
    test_hash = hash_row_ids(row_ids)
    y = np.array([0.0, 1.0, -1.0])
    shared_center = np.zeros(3)
    single_center = np.array([0.1, 0.9, -0.8])
    pcs_width = np.array([1.0, 9.0, 2.0])
    method_widths = {}
    for index, method in enumerate(TALENT_METHODS):
        method_widths[method] = pcs_width * (1.0 + 0.1 * index)
    method_widths[MethodId.ADDITIVE_OOB] = np.array([1.0, 18.0, 8.0])
    method_widths[MethodId.PCS_UQ_OOB] = pcs_width
    intervals = {
        method: np.column_stack([-width / 2.0, width / 2.0])
        for method, width in method_widths.items()
    }
    ratios = strict_pointwise_width_ratios(
        intervals,
        test_row_ids=row_ids,
        expected_test_row_hash=test_hash,
        expected_methods=TALENT_METHODS,
    )
    manifest = {"schema_version": "fixture_manifest_v1", "dataset": dataset, "seed": seed}
    manifest_hash = canonical_config_hash(manifest)
    parameters = {method.value: _parameters(method) for method in TALENT_METHODS}
    identities = {
        "dataset_content_hash": _sha("1"),
        "source_file_hashes_hash": _sha("2"),
        "center_config_hash": _sha("3"),
        "preprocessor_config_hash": _sha("4"),
    }
    components = {
        "center": _sha("5"),
        "epistemic": _sha("6"),
        "aleatoric": _sha("7"),
        "empirical_additive": _sha("8"),
    }
    rows = []
    for method in TALENT_METHODS:
        center = single_center if method is MethodId.ADDITIVE_SPLIT_EMPIRICAL_SHARED_SCREEN else shared_center
        metric, extra = strict_talent_regression_metrics(
            y,
            intervals[method],
            center,
            test_row_ids=row_ids,
            alpha="0.1",
            expected_test_row_hash=test_hash,
            protocol=ProtocolId.ALIGNED_TALENT_OFFICIAL_TEST_TWO_STAGE_OOB_V1,
            method=method,
            dataset=dataset,
            seed=seed,
            manifest_hash=manifest_hash,
        )
        ratio = ratios[method]
        rows.append(
            {
                "protocol": metric.protocol.value,
                "dataset": dataset,
                "seed": seed,
                "method": method.value,
                "manifest_hash": manifest_hash,
                "dataset_content_hash": identities["dataset_content_hash"],
                "source_file_hashes_hash": identities["source_file_hashes_hash"],
                "test_row_hash": test_hash,
                "center_component_hash": components["center"],
                "epistemic_component_hash": components["epistemic"],
                "aleatoric_component_hash": components["aleatoric"],
                "coverage": metric.marginal_coverage,
                "mean_width": metric.mean_width,
                "median_width": metric.median_width,
                "std_width": extra["std_width"],
                "mean_width_scaled": metric.mean_width_scaled,
                "median_width_scaled": metric.median_width_scaled,
                "two_sided_pinball_loss": metric.two_sided_pinball_loss,
                "interval_score": metric.interval_score,
                "rmse": extra["rmse"],
                "width_ratio_to_pcs_status": ratio.status.value,
                "width_ratio_to_pcs_mean": ratio.mean,
                "width_ratio_to_pcs_median": ratio.median,
                "width_ratio_to_pcs_std": ratio.std,
                "width_ratio_to_pcs_min": ratio.minimum,
                "width_ratio_to_pcs_max": ratio.maximum,
                "zero_pcs_width_count": ratio.zero_baseline_width_count,
                **parameters[method.value],
                "B_ep": 20,
                "B_al": 10,
            }
        )
    pd.DataFrame(rows).to_csv(paths["rows"], index=False)
    arrays = {
        "test_row_ids": np.asarray(row_ids, dtype="U"),
        "y_test": y,
        "center_test": shared_center,
        "single_center_test": single_center,
        "manifest_hash": np.asarray(manifest_hash),
        "test_row_hash": np.asarray(test_hash),
        **{name: np.asarray(value) for name, value in identities.items()},
        "epistemic_component_hash": np.asarray(components["epistemic"]),
        "aleatoric_component_hash": np.asarray(components["aleatoric"]),
        "empirical_additive_component_hash": np.asarray(components["empirical_additive"]),
    }
    for method in TALENT_METHODS:
        name = method.value
        arrays[f"lower_{name}"] = intervals[method][:, 0]
        arrays[f"upper_{name}"] = intervals[method][:, 1]
        arrays[f"width_ratio_to_pcs_{name}"] = ratios[method].pointwise
        for parameter, value in parameters[name].items():
            arrays[f"param_{name}_{parameter}"] = np.asarray(np.nan if value is None else value)
            arrays[f"param_{name}_{parameter}_active"] = np.asarray(value is not None)
    np.savez_compressed(paths["arrays"], **arrays)
    audit = {
        "status": "ok",
        "protocol": runner.LEGACY_OFFICIAL_TEST_PROTOCOL.value,
        "dataset": dataset,
        "seed": seed,
        "B_ep": 20,
        "B_al": 10,
        "max_encoded_bytes": 1000000,
        "manifest": manifest,
        "manifest_hash": manifest_hash,
        "test_row_hash": test_hash,
        **identities,
        "component_hashes": components,
        "policy_parameters": parameters,
        "claims": {
            "two_stage_oob": True,
            "strict_response_exclusion": False,
            "additive_screening_reuses_calibration_labels": True,
            "additive_strict_conformal_theorem_claim": False,
        },
    }
    paths["audit"].write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    return runner, paths, intervals, ratios


def _rewrite_npz(path, mutation):
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {name: loaded[name] for name in loaded.files}
    mutation(arrays)
    np.savez_compressed(path, **arrays)


def test_ratio_is_pointwise_first_not_ratio_of_means():
    row_ids = ("a", "b")
    test_hash = hash_row_ids(row_ids)
    pcs = np.array([[0.0, 1.0], [0.0, 9.0]])
    method = np.array([[0.0, 1.0], [0.0, 18.0]])
    result = strict_pointwise_width_ratios(
        {MethodId.PCS_UQ_OOB: pcs, MethodId.ADDITIVE_OOB: method},
        test_row_ids=row_ids,
        expected_test_row_hash=test_hash,
    )[MethodId.ADDITIVE_OOB]
    assert result.mean == pytest.approx(1.5)
    assert result.mean != pytest.approx(np.mean(method[:, 1]) / np.mean(pcs[:, 1]))
    np.testing.assert_array_equal(result.pointwise, [1.0, 2.0])


def test_zero_pcs_width_is_explicitly_undefined_without_filtering():
    row_ids = ("a", "b", "c")
    pcs = np.array([[0.0, 1.0], [2.0, 2.0], [0.0, 3.0]])
    method = np.array([[0.0, 2.0], [0.0, 4.0], [0.0, 6.0]])
    results = strict_pointwise_width_ratios(
        {MethodId.PCS_UQ_OOB: pcs, MethodId.ADDITIVE_OOB: method},
        test_row_ids=row_ids,
        expected_test_row_hash=hash_row_ids(row_ids),
    )
    for result in results.values():
        assert result.status.value == "undefined_zero_pcs_width"
        assert result.zero_baseline_width_count == 1
        assert result.mean is result.median is result.std is None
        assert len(result.pointwise) == 3
        assert np.isnan(result.pointwise).all()


def test_talent_metrics_reject_finite_input_derived_overflow():
    rows = ("a", "b")
    with pytest.raises(ValueError, match="Nonfinite derived TALENT metrics|Nonfinite derived metrics"):
        strict_talent_regression_metrics(
            np.array([1e200, 1e200]),
            np.array([[-1.0, 1.0], [-1.0, 1.0]]),
            np.array([-1e200, -1e200]),
            test_row_ids=rows,
            alpha="0.1",
            expected_test_row_hash=hash_row_ids(rows),
            protocol=ProtocolId.ALIGNED_TALENT_OFFICIAL_TEST_TWO_STAGE_OOB_V1,
            method=MethodId.PCS_UQ_OOB,
            dataset="overflow",
            seed=777,
            manifest_hash=_sha("a"),
        )


def test_compact_npz_reconstructs_all_csv_metrics_ratios_and_active_parameters(tmp_path):
    runner, paths, intervals, ratios = _write_valid_artifact(tmp_path)
    valid, reason = runner.validate_job_artifacts(
        paths,
        dataset="fixture",
        seed=777,
        b_ep=20,
        b_al=10,
        max_encoded_bytes=1000000,
    )
    assert valid, reason
    assert len(intervals) == len(ratios) == 7
    frame = pd.read_csv(paths["rows"])
    assert tuple(frame["method"]) == tuple(method.value for method in TALENT_METHODS)
    additive = frame.loc[frame["method"] == MethodId.ADDITIVE_OOB.value].iloc[0]
    assert pd.notna(additive["q"])
    assert pd.isna(additive["gamma"]) and pd.isna(additive["lambda"]) and pd.isna(additive["beta"])
    pcs_plus = frame.loc[frame["method"] == MethodId.PCS_UQ_PLUS_OOB.value].iloc[0]
    assert pd.notna(pcs_plus["gamma"]) and pd.notna(pcs_plus["beta"])
    assert pd.isna(pcs_plus["q"]) and pd.isna(pcs_plus["lambda"])


@pytest.mark.parametrize(
    ("mutation", "reason_fragment"),
    [
        (lambda arrays: arrays.__setitem__("test_row_hash", np.asarray(_sha("9"))), "wrong test hash"),
        (lambda arrays: arrays.pop("single_center_test"), "missing keys"),
        (
            lambda arrays: arrays.__setitem__(
                f"upper_{MethodId.CLEAR_OOB.value}",
                arrays[f"lower_{MethodId.CLEAR_OOB.value}"] - 1.0,
            ),
            "crossed intervals",
        ),
        (lambda arrays: arrays.__setitem__("center_config_hash", np.asarray(_sha("0"))), "center_config_hash mismatch"),
    ],
)
def test_artifact_validation_catches_corrupt_npz(tmp_path, mutation, reason_fragment):
    runner, paths, _, _ = _write_valid_artifact(tmp_path)
    _rewrite_npz(paths["arrays"], mutation)
    valid, reason = runner.validate_job_artifacts(
        paths, dataset="fixture", seed=777, b_ep=20, b_al=10, max_encoded_bytes=1000000
    )
    assert not valid
    assert reason_fragment.lower() in reason.lower()


def test_artifact_validation_catches_method_count_and_b_mismatch(tmp_path):
    runner, paths, _, _ = _write_valid_artifact(tmp_path)
    frame = pd.read_csv(paths["rows"])
    frame.iloc[:-1].to_csv(paths["rows"], index=False)
    valid, reason = runner.validate_job_artifacts(
        paths, dataset="fixture", seed=777, b_ep=20, b_al=10, max_encoded_bytes=1000000
    )
    assert not valid and "seven methods" in reason

    _write_valid_artifact(tmp_path)
    valid, reason = runner.validate_job_artifacts(
        paths, dataset="fixture", seed=777, b_ep=21, b_al=10, max_encoded_bytes=1000000
    )
    assert not valid and "B_ep mismatch" in reason
