from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "notes/unified-uq/talent100/validate_overlap.py"
TALENT_EXAMPLES = Path("/root/repos/TALENT/example_datasets")
PCS_ROOT = Path("/root/repos/PCS_UQ/experiments/data/regression")


def _load_module():
    name = "talent_overlap_contract_tests"
    spec = importlib.util.spec_from_file_location(name, SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_cpu_act_exact_target_and_row_set_correspondence():
    overlap = _load_module()
    report = overlap.build_report(TALENT_EXAMPLES, PCS_ROOT)
    cpu = next(result for result in report["results"] if result["talent_name"] == "cpu_act")
    assert cpu["status"] == "exact_row_multiset_match"
    assert cpu["fatal"] is False
    assert cpu["talent_raw_feature_count"] == cpu["pcs_raw_feature_count"] == 21
    assert cpu["talent_partition_rows"] == {
        "train": 5242,
        "val": 1311,
        "test": 1639,
        "concatenated": 8192,
        "non_test_train_plus_val": 6553,
    }
    assert cpu["target_multiset_equal"] is True
    assert cpu["feature_row_multiset_equal"] is True
    assert cpu["feature_target_row_multiset_equal"] is True
    assert report["summary"] == {
        "mapped": 11,
        "available": 1,
        "unavailable": 10,
        "exact_matches": 1,
        "source_version_differences": 0,
        "fatal_failures": 0,
    }


def _write_numeric_talent(directory: Path):
    directory.mkdir(parents=True)
    info = {
        "name": directory.name,
        "task_type": "regression",
        "n_num_features": 2,
        "n_cat_features": 0,
        "train_size": 2,
        "val_size": 1,
        "test_size": 1,
        "num_feature_intro": {"a": "", "b": ""},
        "cat_feature_intro": {},
    }
    (directory / "info.json").write_text(json.dumps(info))
    arrays = {
        "train": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "val": np.array([[5.0, 6.0]]),
        "test": np.array([[7.0, 8.0]]),
    }
    targets = {
        "train": np.array([10.0, 20.0]),
        "val": np.array([30.0]),
        "test": np.array([40.0]),
    }
    for part in arrays:
        np.save(directory / f"N_{part}.npy", arrays[part])
        np.save(directory / f"y_{part}.npy", targets[part])
    return np.concatenate(list(arrays.values())), np.concatenate(list(targets.values()))


def test_equal_feature_rows_with_different_targets_is_wrong_target_failure(tmp_path):
    overlap = _load_module()
    talent_root = tmp_path / "talent"
    pcs_root = tmp_path / "pcs"
    X, y = _write_numeric_talent(talent_root / "fixture")
    pcs = pcs_root / "data_fixture"
    pcs.mkdir(parents=True)
    pd.DataFrame(X, columns=["a", "b"]).to_csv(pcs / "X.csv", index=False)
    pd.DataFrame(y + 1.0).to_csv(pcs / "y.csv", index=False, header=False)
    result = overlap.validate_overlap(
        overlap.OverlapSpec("fixture", "data_fixture"), talent_root, pcs_root
    )
    assert result["status"] == "wrong_target_failure"
    assert result["fatal"] is True


def test_multicolumn_pcs_target_is_fatal_not_source_version_difference(tmp_path):
    overlap = _load_module()
    talent_root = tmp_path / "talent"
    pcs_root = tmp_path / "pcs"
    X, y = _write_numeric_talent(talent_root / "fixture")
    pcs = pcs_root / "data_fixture"
    pcs.mkdir(parents=True)
    pd.DataFrame(X, columns=["a", "b"]).to_csv(pcs / "X.csv", index=False)
    pd.DataFrame({"y1": y, "y2": y}).to_csv(pcs / "y.csv", index=False, header=False)
    result = overlap.validate_overlap(
        overlap.OverlapSpec("fixture", "data_fixture"), talent_root, pcs_root
    )
    assert result["status"] == "validation_failure"
    assert result["fatal"] is True
    assert "one target column" in result["error"]


def test_row_multiset_hash_is_order_invariant_and_duplicate_sensitive():
    overlap = _load_module()
    rows = np.array([[1.0, 2.0], [3.0, 4.0], [1.0, 2.0]])
    assert overlap.row_multiset_hash(rows) == overlap.row_multiset_hash(rows[[2, 0, 1]])
    different = np.array([[1.0, 2.0], [3.0, 4.0], [3.0, 4.0]])
    assert overlap.row_multiset_hash(rows) != overlap.row_multiset_hash(different)
