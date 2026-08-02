from __future__ import annotations

import gc
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from talent_dataset_adapter import (  # noqa: E402
    TalentDatasetError,
    load_talent_regression_dataset,
    transform_talent_regression_dataset,
)
from talent_inventory_contract import bind_dataset_to_inventory, load_inventory  # noqa: E402


TALENT_EXAMPLES = Path("/root/repos/TALENT/example_datasets")
PCS_ROOT = Path("/root/repos/PCS_UQ/experiments/data/regression")
HISTORICAL_AUDITS = Path(
    "/root/pcsuq-artifacts/aligned-oob-17/extracted-e23e007a/jobs"
)
OOB_RUNNER = ROOT / "experiments/aligned-oob-17/oob_pilot_runner.py"
INVENTORY = ROOT / "notes/unified-uq/talent100/inventory_talent.py"


def _write_dataset(
    directory: Path,
    *,
    numerical: dict[str, np.ndarray] | None,
    categorical: dict[str, np.ndarray] | None,
    targets: dict[str, np.ndarray],
    info_updates: dict | None = None,
):
    directory.mkdir(parents=True)
    sample_n = 0 if numerical is None else np.asarray(numerical["train"])
    sample_c = 0 if categorical is None else np.asarray(categorical["train"])
    n_num = 0 if numerical is None else (1 if sample_n.ndim == 1 else sample_n.shape[1])
    n_cat = 0 if categorical is None else (1 if sample_c.ndim == 1 else sample_c.shape[1])
    info = {
        "name": directory.name,
        "task_type": "regression",
        "n_num_features": n_num,
        "n_cat_features": n_cat,
        "train_size": len(targets["train"]),
        "val_size": len(targets["val"]),
        "test_size": len(targets["test"]),
        "num_feature_intro": {f"n{index}": "" for index in range(n_num)},
        "cat_feature_intro": {f"c{index}": "" for index in range(n_cat)},
    }
    info.update(info_updates or {})
    (directory / "info.json").write_text(json.dumps(info))
    for part in ("train", "val", "test"):
        if numerical is not None:
            np.save(directory / f"N_{part}.npy", numerical[part])
        if categorical is not None:
            np.save(directory / f"C_{part}.npy", categorical[part])
        np.save(directory / f"y_{part}.npy", targets[part])
    return directory


def _mixed_fixture(tmp_path: Path):
    numerical = {
        "train": np.array([[1.0], [2.0], [3.0]]),
        "val": np.array([[4.0]]),
        "test": np.array([[5.0], [6.0]]),
    }
    categorical = {
        "train": np.array([["a"], ["b"], ["a"]], dtype=object),
        "val": np.array([["b"]], dtype=object),
        "test": np.array([["c"], ["a"]], dtype=object),
    }
    targets = {
        "train": np.array([1.0, 2.0, 3.0]),
        "val": np.array([4.0]),
        "test": np.array([5.0, 6.0]),
    }
    return _write_dataset(
        tmp_path / "mixed",
        numerical=numerical,
        categorical=categorical,
        targets=targets,
    )


def _load_oob_runner():
    if str(OOB_RUNNER.parent) not in sys.path:
        sys.path.insert(0, str(OOB_RUNNER.parent))
    name = "oob_pilot_runner_talent_feature_tests"
    spec = importlib.util.spec_from_file_location(name, OOB_RUNNER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_real_cpu_act_numeric_only_full_feature_scope_and_official_counts():
    data = load_talent_regression_dataset(TALENT_EXAMPLES / "cpu_act")
    assert (data.train.n_rows, data.val.n_rows, data.test.n_rows) == (5242, 1311, 1639)
    assert data.non_test.n_rows == 6553
    assert data.n_raw_numeric_features == data.n_encoded_features == 21
    assert data.n_raw_categorical_features == 0
    assert data.train.X.shape == (5242, 21)
    assert data.test.X.shape == (1639, 21)
    assert data.train.y.dtype == np.float64
    assert data.preprocessing_provenance["transductive_category_level_discovery"] is True
    assert data.preprocessing_provenance["uses_test_labels"] is False
    assert data.raw_numeric_feature_names == tuple(
        pd.read_csv(PCS_ROOT / "data_computer/X.csv", nrows=0).columns
    )


def test_mixed_global_drop_first_includes_test_only_category_and_restores_splits(tmp_path):
    directory = _mixed_fixture(tmp_path)
    data = load_talent_regression_dataset(directory)
    assert data.encoded_feature_names == ("n0", "c0_b", "c0_c")
    expected = np.array(
        [
            [1.0, 0.0, 0.0],
            [2.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
            [4.0, 1.0, 0.0],
            [5.0, 0.0, 1.0],
            [6.0, 0.0, 0.0],
        ]
    )
    np.testing.assert_array_equal(data.train.X, expected[:3])
    np.testing.assert_array_equal(data.val.X, expected[3:4])
    np.testing.assert_array_equal(data.test.X, expected[4:])
    np.testing.assert_array_equal(data.non_test.X, expected[:4])
    assert data.partition_slices == {"train": (0, 3), "val": (3, 4), "test": (4, 6)}
    assert data.category_cardinalities == {"c0": 3}
    assert data.encoded_float64_dense_bytes_estimate == expected.nbytes


def test_categorical_only_and_one_column_arrays_are_supported(tmp_path):
    directory = _write_dataset(
        tmp_path / "categorical_only",
        numerical=None,
        categorical={
            "train": np.array(["a", "b"]),
            "val": np.array(["a"]),
            "test": np.array(["c"]),
        },
        targets={
            "train": np.array([1.0, 2.0]),
            "val": np.array([3.0]),
            "test": np.array([4.0]),
        },
    )
    data = load_talent_regression_dataset(directory)
    assert data.train.categorical.shape == (2, 1)
    assert data.train.X.shape == (2, 2)
    assert data.encoded_feature_names == ("c0_b", "c0_c")

    numeric_directory = _write_dataset(
        tmp_path / "numeric_one_column",
        numerical={
            "train": np.array([1.0, 2.0]),
            "val": np.array([3.0]),
            "test": np.array([4.0]),
        },
        categorical=None,
        targets={
            "train": np.array([1.0, 2.0]),
            "val": np.array([3.0]),
            "test": np.array([4.0]),
        },
    )
    numeric = load_talent_regression_dataset(numeric_directory)
    assert numeric.train.numeric.shape == (2, 1)
    assert numeric.train.X.shape == (2, 1)


def test_constant_categorical_only_dataset_rejects_zero_encoded_features(tmp_path):
    directory = _write_dataset(
        tmp_path / "constant_categorical",
        numerical=None,
        categorical={
            "train": np.array(["same", "same"]),
            "val": np.array(["same"]),
            "test": np.array(["same"]),
        },
        targets={
            "train": np.array([1.0, 2.0]),
            "val": np.array([3.0]),
            "test": np.array([4.0]),
        },
    )
    with pytest.raises(TalentDatasetError, match="zero encoded features|constant"):
        load_talent_regression_dataset(directory, materialize_encoded=False)


def test_metadata_feature_count_disagreement_fails(tmp_path):
    directory = _mixed_fixture(tmp_path)
    info = json.loads((directory / "info.json").read_text())
    info["n_num_features"] = 2
    (directory / "info.json").write_text(json.dumps(info))
    with pytest.raises(TalentDatasetError, match="columns|declares 2"):
        load_talent_regression_dataset(directory)


def test_partition_row_mismatch_fails(tmp_path):
    directory = _mixed_fixture(tmp_path)
    np.save(directory / "N_val.npy", np.array([[4.0], [5.0]]))
    with pytest.raises(TalentDatasetError, match="val row mismatch"):
        load_talent_regression_dataset(directory)


def test_column_target_is_canonicalized_and_multitarget_is_rejected(tmp_path):
    directory = _mixed_fixture(tmp_path)
    for part in ("train", "val", "test"):
        target = np.load(directory / f"y_{part}.npy")
        np.save(directory / f"y_{part}.npy", target[:, None])
    data = load_talent_regression_dataset(directory)
    assert data.train.y.shape == (3,)
    assert data.train.y.dtype == np.float64

    np.save(directory / "y_test.npy", np.ones((2, 2)))
    with pytest.raises(TalentDatasetError, match="multi-target|shape"):
        load_talent_regression_dataset(directory)


def test_numeric_object_target_is_coerced_and_recorded(tmp_path):
    directory = _mixed_fixture(tmp_path)
    np.save(directory / "y_val.npy", np.array(["4.0"], dtype=object))
    data = load_talent_regression_dataset(directory)
    np.testing.assert_array_equal(data.val.y, np.array([4.0]))
    evidence = data.preprocessing_provenance["target_object_coercion"]["val"]
    assert evidence == {"source_dtype": "object", "coerced_value_count": 1}


@pytest.mark.parametrize(
    ("file_name", "replacement", "message"),
    [
        ("N_train.npy", np.array([[1.0], [np.inf], [3.0]]), "infinite"),
        ("y_train.npy", np.array([1.0, np.nan, 3.0]), "nonfinite"),
    ],
)
def test_infinite_features_and_missing_targets_remain_fatal(
    tmp_path, file_name, replacement, message
):
    directory = _mixed_fixture(tmp_path)
    np.save(directory / file_name, replacement)
    with pytest.raises(TalentDatasetError, match=message):
        load_talent_regression_dataset(directory)


def test_object_numeric_train_mean_all_nan_fallback_sentinel_and_global_ohe(tmp_path):
    directory = _write_dataset(
        tmp_path / "frozen_nan_policy",
        numerical={
            "train": np.array([["1", np.nan], ["3", np.nan]], dtype=object),
            "val": np.array([["100", "5"]], dtype=object),
            "test": np.array([[np.nan, "7"]], dtype=object),
        },
        categorical={
            "train": np.array([["a"], [None]], dtype=object),
            "val": np.array([["NaN"]], dtype=object),
            "test": np.array([["z"]], dtype=object),
        },
        targets={
            "train": np.array(["1", "2"], dtype=object),
            "val": np.array(["3"], dtype=object),
            "test": np.array(["4"], dtype=object),
        },
    )
    data = load_talent_regression_dataset(directory)
    np.testing.assert_array_equal(data.train.numeric, [[1.0, 0.0], [3.0, 0.0]])
    np.testing.assert_array_equal(data.val.numeric, [[100.0, 5.0]])
    np.testing.assert_array_equal(data.test.numeric, [[2.0, 7.0]])
    assert data.preprocessing_provenance["policy_id"] == "pcs_global_ohe_plus_talent_nan_v1"
    numeric = data.preprocessing_provenance["numeric_imputation"]
    assert numeric["fit_scope"] == "official_train_sensitivity"
    assert numeric["fit_means"] == {"n0": 2.0, "n1": 0.0}
    assert numeric["all_nan_fit_columns"] == ["n1"]
    assert numeric["raw_counts"]["train"]["per_column"] == {"n0": 0, "n1": 2}
    assert numeric["raw_counts"]["test"]["per_column"] == {"n0": 1, "n1": 0}
    categorical = data.preprocessing_provenance["categorical_imputation"]
    assert categorical["replaced_counts"]["train"]["total"] == 1
    assert categorical["replaced_counts"]["val"]["total"] == 1
    assert data.train.categorical[1, 0] == "___null___"
    assert data.val.categorical[0, 0] == "___null___"
    assert "c0_z" in data.encoded_feature_names
    expected = pd.get_dummies(
        pd.DataFrame(
            {
                "n0": [1.0, 3.0, 100.0, 2.0],
                "n1": [0.0, 0.0, 5.0, 7.0],
                "c0": ["a", "___null___", "___null___", "z"],
            }
        ),
        columns=["c0"],
        drop_first=True,
        dtype=int,
    ).to_numpy(dtype=float)
    actual = np.vstack([data.train.X, data.val.X, data.test.X])
    np.testing.assert_array_equal(actual, expected)
    assert np.isfinite(actual).all()
    assert sum(
        part["coerced_value_count"]
        for part in data.preprocessing_provenance["numeric_object_coercion"].values()
    ) == 8
    assert sum(
        part["coerced_value_count"]
        for part in data.preprocessing_provenance["target_object_coercion"].values()
    ) == 4


def test_main_numeric_means_use_outer_80_not_official_train_or_outer_test(tmp_path):
    values = np.arange(1.0, 11.0)
    directory = _write_dataset(
        tmp_path / "role_means",
        numerical={
            "train": values[:5, None],
            "val": values[5:7, None],
            "test": np.array([[8.0], [9.0], [np.nan]]),
        },
        categorical=None,
        targets={
            "train": values[:5], "val": values[5:7], "test": values[7:],
        },
    )
    raw = load_talent_regression_dataset(directory, materialize_encoded=False)
    all_ids = raw.train.row_ids + raw.val.row_ids + raw.test.row_ids
    from benchmark_protocol import talent_main_outer_split_positions
    fit_pos, test_pos = talent_main_outer_split_positions(len(all_ids), 777)
    fit_ids = tuple(all_ids[index] for index in fit_pos)
    transformed = transform_talent_regression_dataset(
        raw,
        numeric_imputation_fit_row_ids=fit_ids,
        imputation_scope="main_outer_80_percent",
    )
    raw_all = np.concatenate([raw.train.numeric, raw.val.numeric, raw.test.numeric])[:, 0]
    expected = float(np.nanmean(raw_all[fit_pos]))
    official_train_mean = float(np.nanmean(raw.train.numeric[:, 0]))
    assert expected != official_train_mean
    evidence = transformed.preprocessing_provenance["numeric_imputation"]
    assert evidence["fit_means"]["n0"] == expected
    assert evidence["fit_row_hash"] == runner_hash(fit_ids)
    missing_position = len(raw_all) - 1
    transformed_all = np.concatenate([
        transformed.train.numeric, transformed.val.numeric, transformed.test.numeric
    ])[:, 0]
    assert transformed_all[missing_position] == expected
    assert missing_position in test_pos or missing_position in fit_pos


def runner_hash(row_ids):
    from benchmark_protocol import hash_row_ids
    return hash_row_ids(row_ids)


@pytest.mark.parametrize(
    ("file_name", "replacement", "message"),
    [
        ("N_train.npy", np.array([["1"], ["bad"], ["3"]], dtype=object), "nonnumeric"),
        ("y_val.npy", np.array(["bad"], dtype=object), "nonnumeric"),
        ("y_val.npy", np.array([None], dtype=object), "nonnumeric|nonfinite"),
    ],
)
def test_genuinely_nonnumeric_numeric_or_target_values_fail(
    tmp_path, file_name, replacement, message
):
    directory = _mixed_fixture(tmp_path)
    np.save(directory / file_name, replacement)
    with pytest.raises(TalentDatasetError, match=message):
        load_talent_regression_dataset(directory)


def test_inventory_expected_count_failure_and_explicit_local_success(tmp_path):
    data_root = tmp_path / "datasets"
    _write_dataset(
        data_root / "mixed",
        numerical={
            "train": np.arange(30.0)[:, None],
            "val": np.arange(30.0, 40.0)[:, None],
            "test": np.arange(40.0, 50.0)[:, None],
        },
        categorical=None,
        targets={
            "train": np.arange(30.0),
            "val": np.arange(30.0, 40.0),
            "test": np.arange(40.0, 50.0),
        },
    )
    failed_csv = tmp_path / "failed.csv"
    failed_json = tmp_path / "failed.json"
    failed = subprocess.run(
        [
            sys.executable,
            str(INVENTORY),
            "--data-root",
            str(data_root),
            "--output-csv",
            str(failed_csv),
            "--output-json",
            str(failed_json),
        ],
        text=True,
        capture_output=True,
    )
    assert failed.returncode == 1
    failed_report = json.loads(failed_json.read_text())
    assert failed_report["expected_regression_count"] == 100
    assert failed_report["discovered_regression_count"] == 1
    assert failed_report["production_claim"] is False

    local_csv = tmp_path / "local.csv"
    local_json = tmp_path / "local.json"
    local = subprocess.run(
        [
            sys.executable,
            str(INVENTORY),
            "--data-root",
            str(data_root),
            "--output-csv",
            str(local_csv),
            "--output-json",
            str(local_json),
            "--local-development",
            "--expected-regression-count",
            "1",
        ],
        text=True,
        capture_output=True,
    )
    assert local.returncode == 0, local.stderr
    report = json.loads(local_json.read_text())
    assert report["mode"] == "local-development"
    assert report["success"] is True
    assert report["production_claim"] is False
    assert report["datasets"][0]["encoded_features"] == 1
    assert report["inventory_hash"].startswith("sha256:")
    assert report["datasets"][0]["dataset_inventory_record_hash"].startswith("sha256:")
    data = load_talent_regression_dataset(data_root / "mixed", materialize_encoded=False)
    assert report["datasets"][0]["projected_compact_output_bytes"] > data.test.n_rows * 8
    assert "2 centers" in report["compact_output_projection_formula"]
    assert "pointwise width-ratio" in report["compact_output_projection_formula"]


@pytest.mark.parametrize("bad_name", [["unhashable"], {"bad": "mapping"}, 7, ""])
def test_inventory_rejects_non_scalar_or_empty_metadata_name_without_typeerror(
    tmp_path, bad_name
):
    data_root = tmp_path / "datasets"
    directory = _mixed_fixture(data_root)
    info = json.loads((directory / "info.json").read_text())
    info["name"] = bad_name
    (directory / "info.json").write_text(json.dumps(info))
    output_csv = tmp_path / "inventory.csv"
    output_json = tmp_path / "inventory.json"
    result = subprocess.run(
        [
            sys.executable,
            str(INVENTORY),
            "--data-root",
            str(data_root),
            "--output-csv",
            str(output_csv),
            "--output-json",
            str(output_json),
            "--local-development",
            "--expected-regression-count",
            "1",
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 1
    assert "TypeError" not in result.stderr
    report = json.loads(output_json.read_text())
    assert report["metadata_errors"] == ["mixed"]
    assert report["datasets"][0]["status"] == "invalid_metadata"


def test_inventory_hash_is_recomputed_and_source_change_blocks_binding(tmp_path):
    root = tmp_path / "datasets"
    directory = _write_dataset(
        root / "stable",
        numerical={
            "train": np.arange(30.0)[:, None],
            "val": np.arange(30.0, 40.0)[:, None],
            "test": np.arange(40.0, 50.0)[:, None],
        },
        categorical=None,
        targets={
            "train": np.arange(30.0), "val": np.arange(30.0, 40.0),
            "test": np.arange(40.0, 50.0),
        },
    )
    csv_path, json_path = tmp_path / "inventory.csv", tmp_path / "inventory.json"
    result = subprocess.run(
        [sys.executable, str(INVENTORY), "--data-root", str(root),
         "--output-csv", str(csv_path), "--output-json", str(json_path),
         "--local-development", "--expected-regression-count", "1"],
        text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    report, records = load_inventory(json_path)
    bind_dataset_to_inventory(directory, report, records)

    tampered = json.loads(json_path.read_text())
    tampered["inventory_hash"] = "sha256:" + "0" * 64
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="inventory hash mismatch"):
        load_inventory(tampered_path)

    values = np.load(directory / "N_train.npy")
    values[0, 0] += 1
    np.save(directory / "N_train.npy", values)
    with pytest.raises(ValueError, match="source hashes differ"):
        bind_dataset_to_inventory(directory, report, records)


def test_inventory_binding_allows_explicit_hash_identical_root_relocation(tmp_path):
    original_root = tmp_path / "original"
    directory = _write_dataset(
        original_root / "relocatable",
        numerical={
            "train": np.arange(30.0)[:, None],
            "val": np.arange(30.0, 40.0)[:, None],
            "test": np.arange(40.0, 50.0)[:, None],
        },
        categorical=None,
        targets={
            "train": np.arange(30.0),
            "val": np.arange(30.0, 40.0),
            "test": np.arange(40.0, 50.0),
        },
    )
    csv_path, json_path = tmp_path / "inventory.csv", tmp_path / "inventory.json"
    result = subprocess.run(
        [sys.executable, str(INVENTORY), "--data-root", str(original_root),
         "--output-csv", str(csv_path), "--output-json", str(json_path),
         "--local-development", "--expected-regression-count", "1"],
        text=True, capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    report, records = load_inventory(json_path)

    relocated_root = tmp_path / "relocated"
    shutil.copytree(directory, relocated_root / directory.name)
    relocated = relocated_root / directory.name
    bind_dataset_to_inventory(
        relocated, report, records, source_root=relocated_root
    )
    with pytest.raises(ValueError, match="directory identity mismatch"):
        bind_dataset_to_inventory(relocated, report, records)


def test_inventory_fails_closed_on_empty_constant_and_unattainable_roles(tmp_path):
    root = tmp_path / "datasets"
    cases = {
        "empty_val": (np.arange(12.0), np.array([]), np.arange(4.0), False),
        "constant_screen": (np.ones(30), np.ones(10), np.arange(10.0), False),
        "unattainable": (np.arange(6.0), np.arange(6.0, 8.0), np.arange(2.0), False),
    }
    for name, (y_train, y_val, y_test, _) in cases.items():
        _write_dataset(
            root / name,
            numerical={
                "train": np.arange(len(y_train), dtype=float)[:, None],
                "val": np.arange(len(y_val), dtype=float)[:, None],
                "test": np.arange(len(y_test), dtype=float)[:, None],
            },
            categorical=None,
            targets={"train": y_train, "val": y_val, "test": y_test},
        )
    json_path = tmp_path / "invalid.json"
    result = subprocess.run(
        [sys.executable, str(INVENTORY), "--data-root", str(root),
         "--output-csv", str(tmp_path / "invalid.csv"), "--output-json", str(json_path),
         "--local-development", "--expected-regression-count", "3"],
        text=True, capture_output=True,
    )
    assert result.returncode == 1
    report = json.loads(json_path.read_text())
    reasons = {record["dataset_name"]: record["error"] for record in report["datasets"]}
    assert "nonempty" in reasons["empty_val"]
    assert "positive_variation" in reasons["constant_screen"]
    assert "unattainable" in reasons["unattainable"]


def test_historical_computer_only_mismatch_and_corrected_default_all_features():
    runner = _load_oob_runner()
    source_directories = sorted(
        path
        for path in PCS_ROOT.glob("data_*")
        if path.is_dir() and (path / "X.csv").is_file()
    )
    assert len(source_directories) == 17
    historical_mismatches = []
    for directory in source_directories:
        source_features = tuple(
            map(str, pd.read_csv(directory / "X.csv", nrows=0).columns)
        )
        X, y, default_features = runner.load_dataset(directory.name, PCS_ROOT)
        assert default_features == source_features
        assert X.shape == (len(y), len(source_features))
        audit = json.loads(
            (
                HISTORICAL_AUDITS
                / directory.name
                / "seed_777"
                / "aligned_oob_audit.json"
            ).read_text()
        )
        historical = tuple(audit["features"])
        if historical != source_features:
            historical_mismatches.append(
                (directory.name, len(source_features), len(historical), historical)
            )
        del X, y
        gc.collect()
    assert historical_mismatches == [
        (
            "data_computer",
            21,
            5,
            ("freeswap", "runqsz", "freemem", "vflt", "fork"),
        )
    ]

    _, _, legacy = runner.load_dataset(
        "data_computer",
        PCS_ROOT,
        feature_policy=runner.FEATURE_POLICY_LEGACY_COMPUTER_TOP5,
    )
    assert legacy == historical_mismatches[0][3]
    _, _, unaffected = runner.load_dataset(
        "data_airfoil",
        PCS_ROOT,
        feature_policy=runner.FEATURE_POLICY_LEGACY_COMPUTER_TOP5,
    )
    assert unaffected == tuple(
        pd.read_csv(PCS_ROOT / "data_airfoil/X.csv", nrows=0).columns
    )
