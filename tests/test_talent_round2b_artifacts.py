from __future__ import annotations

from functools import lru_cache
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
import pytest


ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "notes/unified-uq/talent100/talent_oob_benchmark_runner.py"
INVENTORY = ROOT / "notes/unified-uq/talent100/talent_dataset_latest_production_inventory.json"
SMOKE_ROOT = ROOT / "notes/unified-uq/talent100/round3_scientific_low_b_smokes"
PREFIX = "talent_round3_low_b"


def _runner():
    name = "talent_round2b_real_artifact_runner"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _copy_job(tmp_path):
    runner = _runner()
    source = runner.job_paths(
        SMOKE_ROOT, PREFIX, "cpu_act", 777,
        protocol_family=runner.MAIN_PROTOCOL_FAMILY,
    )["job_dir"]
    paths = runner.job_paths(
        tmp_path, PREFIX, "cpu_act", 777,
        protocol_family=runner.MAIN_PROTOCOL_FAMILY,
    )
    paths["job_dir"].parent.mkdir(parents=True)
    shutil.copytree(source, paths["job_dir"])
    return runner, paths


@lru_cache(maxsize=1)
def _inventory():
    # Immutable frozen fixture; loading it rehashes all 100 datasets.
    return _runner().load_inventory(INVENTORY)


def _validate(runner, paths):
    report, records = _inventory()
    recorded_versions = json.loads(paths["audit"].read_text())["dependency_versions"]
    recorded_code = json.loads(paths["audit"].read_text())["code_bundle"]
    original = runner.dependency_versions
    original_code = runner.code_bundle_identity
    runner.dependency_versions = lambda: recorded_versions
    runner.code_bundle_identity = lambda: recorded_code
    try:
        return runner.validate_job_artifacts(
            paths, dataset="cpu_act", seed=777, b_ep=20, b_al=5,
            max_encoded_bytes=17179869184, inventory_report=report,
            inventory_record=records["cpu_act"], n_jobs=1, smoke=True,
            allow_candidate_failures_smoke=False,
        )
    finally:
        runner.dependency_versions = original
        runner.code_bundle_identity = original_code


def _rewrite_npz(path, mutation):
    with np.load(path, allow_pickle=False) as loaded:
        arrays = {name: loaded[name] for name in loaded.files}
    mutation(arrays)
    np.savez_compressed(path, **arrays)


def test_real_round2b_compact_artifact_reconstructs_independently(tmp_path):
    runner, paths = _copy_job(tmp_path)
    assert _validate(runner, paths) == (True, "ok")


@pytest.mark.parametrize(
    "mutation",
    [
        lambda audit: audit["manifest"]["row_counts"].__setitem__("fit_pool", 1),
        lambda audit: audit["manifest"].__setitem__("split_seed", 778),
        lambda audit: audit["manifest"].__setitem__("config_version", "corrupted"),
        lambda audit: audit["manifest"]["row_hashes"].__setitem__("fit_pool", "sha256:" + "0" * 64),
    ],
)
def test_compact_manifest_count_rng_config_and_row_hash_corruption_fails(tmp_path, mutation):
    runner, paths = _copy_job(tmp_path)
    audit = json.loads(paths["audit"].read_text())
    mutation(audit)
    paths["audit"].write_text(json.dumps(audit))
    assert _validate(runner, paths)[0] is False


@pytest.mark.parametrize(
    "column",
    [
        "result_family", "protocol", "dataset", "seed", "alpha", "manifest_hash",
        "dataset_content_hash", "source_file_hashes_hash", "test_row_hash",
        "inventory_hash", "dataset_inventory_record_hash",
        "inventory_preprocessing_identity_hash", "scientific_protocol_config_hash",
        "execution_config_hash", "artifact_schema_id", "artifact_generation_id",
        "code_bundle_hash", "selected_center_config_hash", "selected_aleatoric_config_hash",
        "center_component_hash", "epistemic_component_hash",
        "aleatoric_component_hash", "empirical_additive_component_hash",
        "n_test_expected", "n_test_evaluated", "response_range",
        "normalized_metric_status", "selected_center", "selected_aleatoric",
        "B_ep", "B_al", "calibration_count", "calibration_status",
        "component_consumption_mask", "smoke_enabled",
        "forced_aleatoric_oob_coverage", "width_ratio_to_pcs_status",
        "zero_pcs_width_count",
    ],
)
def test_every_csv_identity_status_and_count_field_is_validated(tmp_path, column):
    runner, paths = _copy_job(tmp_path)
    frame = pd.read_csv(paths["rows"])
    assert column in frame
    value = frame.at[0, column]
    if isinstance(value, (bool, np.bool_)):
        frame.at[0, column] = not bool(value)
    elif isinstance(value, (int, float, np.integer, np.floating)) and not pd.isna(value):
        frame.at[0, column] = float(value) + 1.0
    else:
        frame.at[0, column] = "corrupted"
    frame.to_csv(paths["rows"], index=False)
    assert _validate(runner, paths)[0] is False


@pytest.mark.parametrize("parameter", ["q", "gamma", "lambda", "beta"])
def test_every_active_csv_parameter_is_validated(tmp_path, parameter):
    runner, paths = _copy_job(tmp_path)
    frame = pd.read_csv(paths["rows"])
    active = frame[parameter].notna()
    assert active.any()
    index = frame.index[active][0]
    frame.at[index, parameter] = float(frame.at[index, parameter]) + 0.125
    frame.to_csv(paths["rows"], index=False)
    assert _validate(runner, paths)[0] is False


@pytest.mark.parametrize(
    "mutation",
    [
        lambda arrays: arrays.__setitem__("empirical_calibration_rank", arrays["empirical_calibration_rank"] + 1),
        lambda arrays: arrays.__setitem__("empirical_calibration_scores", arrays["empirical_calibration_scores"] + 1),
        lambda arrays: arrays.__setitem__("empirical_calibration_row_ids", arrays["empirical_calibration_row_ids"][::-1]),
        lambda arrays: arrays.__setitem__("single_center_test", arrays["single_center_test"] + 1),
        lambda arrays: arrays.__setitem__("component_consumption_mask_additive_split_empirical_shared_screen", np.asarray("{}")),
        lambda arrays: arrays.__setitem__("calibration_covered_additive_split_empirical_shared_screen", ~arrays["calibration_covered_additive_split_empirical_shared_screen"]),
    ],
)
def test_empirical_rank_scores_rows_center_masks_and_coverage_corruption_fails(tmp_path, mutation):
    runner, paths = _copy_job(tmp_path)
    _rewrite_npz(paths["arrays"], mutation)
    assert _validate(runner, paths)[0] is False


def test_empirical_q_bounds_clone_config_candidate_failure_and_failure_marker_fail(tmp_path):
    runner, paths = _copy_job(tmp_path)
    audit = json.loads(paths["audit"].read_text())
    audit["empirical_additive"]["q"] += 1
    paths["audit"].write_text(json.dumps(audit))
    assert _validate(runner, paths)[0] is False

    runner, paths = _copy_job(tmp_path / "bounds")
    _rewrite_npz(
        paths["arrays"],
        lambda arrays: arrays.__setitem__(
            "lower_additive_split_empirical_shared_screen",
            arrays["lower_additive_split_empirical_shared_screen"] - 1,
        ),
    )
    assert _validate(runner, paths)[0] is False

    runner, paths = _copy_job(tmp_path / "config")
    audit = json.loads(paths["audit"].read_text())
    audit["empirical_additive"]["fitted_clone_config"]["params"]["n_jobs"] = 999
    paths["audit"].write_text(json.dumps(audit))
    assert _validate(runner, paths)[0] is False

    runner, paths = _copy_job(tmp_path / "candidate")
    audit = json.loads(paths["audit"].read_text())
    audit["center_screening"][0]["status"] = "error"
    paths["audit"].write_text(json.dumps(audit))
    assert _validate(runner, paths)[0] is False

    runner, paths = _copy_job(tmp_path / "failure")
    paths["failure"].write_text("{}")
    assert _validate(runner, paths)[0] is False
