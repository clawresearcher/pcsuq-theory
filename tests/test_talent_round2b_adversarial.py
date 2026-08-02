from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pandas as pd
from sklearn.linear_model import LinearRegression


ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "notes/unified-uq/talent100/talent_oob_benchmark_runner.py"


def _runner():
    name = "talent_round2b_adversarial_runner"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, RUNNER_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _synthetic_inventory(count=100):
    names = [f"dataset_{index:03d}" for index in range(count)]
    records = {
        name: {
            "dataset_name": name,
            "dataset_inventory_record_hash": f"sha256:{index:064x}",
            "file_hashes_sha256": {},
            "preprocessing_identity_hash": f"sha256:{index + count:064x}",
        }
        for index, name in enumerate(names)
    }
    report = {
        "mode": "production", "production_claim": True,
        "inventory_hash": "sha256:" + "a" * 64,
    }
    return report, records


def _minimal_rows(runner, dataset, seed):
    rows = []
    for method in runner.METHOD_NAMES:
        row = {"dataset": dataset, "seed": seed, "method": method}
        row.update({metric: 1.0 for metric in runner.NUMERIC_METRICS})
        row["calibration_status"] = "defined"
        rows.append(row)
    return pd.DataFrame(rows)


def _write_fake_job(root, runner, dataset_dir, seed_dir, audit_dataset, audit_seed, prefix="attack"):
    directory = root / runner.MAIN_PROTOCOL_FAMILY / "jobs" / dataset_dir / seed_dir
    directory.mkdir(parents=True)
    audit = {
        "dataset": audit_dataset, "seed": audit_seed, "B_ep": 20, "B_al": 10,
        "n_jobs": 1, "max_encoded_bytes": 1,
        "protocol_family": runner.MAIN_PROTOCOL_FAMILY,
        "protocol": runner.PROTOCOL.value,
        "smoke": {"enabled": True, "forced_aleatoric_oob_coverage": True, "allow_candidate_failures": False},
    }
    (directory / f"{prefix}_audit.json").write_text(json.dumps(audit))
    _minimal_rows(runner, audit_dataset, audit_seed).to_csv(directory / f"{prefix}_rows.csv", index=False)
    (directory / f"{prefix}_arrays.npz").write_bytes(b"not-used-by-mocked-validator")


def test_duplicate_low_b_smoke_attack_cannot_claim_completion(tmp_path, monkeypatch):
    runner = _runner()
    report, records = _synthetic_inventory()
    monkeypatch.setattr(runner, "load_inventory", lambda path: (report, records))
    monkeypatch.setattr(runner, "validate_job_artifacts", lambda *args, **kwargs: (True, "ok"))
    names = sorted(records)
    for dataset in names:
        for seed in runner.SEEDS:
            _write_fake_job(
                tmp_path, runner, dataset, f"seed_{seed}", names[0], runner.SEEDS[0]
            )
    _, _, result = runner.aggregate_completed(
        tmp_path, prefix="attack", inventory_json=tmp_path / "synthetic.json"
    )
    assert result["full_suite_complete"] is False
    assert result["key_suite_complete"] is False
    assert result["exact_expected_key_set"] is False
    assert result["duplicate_audit_keys"]
    assert len(result["missing_keys"]) == 1000


def test_exact_100_by_10_keys_are_recognized_but_streaming_gate_stays_closed(tmp_path, monkeypatch):
    runner = _runner()
    report, records = _synthetic_inventory()
    monkeypatch.setattr(runner, "load_inventory", lambda path: (report, records))
    monkeypatch.setattr(runner, "validate_job_artifacts", lambda *args, **kwargs: (True, "ok"))
    for dataset in sorted(records):
        for seed in runner.SEEDS:
            _write_fake_job(tmp_path, runner, dataset, f"seed_{seed}", dataset, seed, prefix="exact")
    _, _, result = runner.aggregate_completed(
        tmp_path, prefix="exact", inventory_json=tmp_path / "synthetic.json"
    )
    assert result["exact_expected_key_set"] is True
    # Synthetic records are smoke/low-B and production is additionally blocked
    # by the intentionally deferred Round 3 streaming implementation.
    assert result["production_artifacts_ok"] is False
    assert result["full_suite_complete"] is False


def test_malformed_audit_failure_marker_and_temp_directory_are_surfaced(tmp_path, monkeypatch):
    runner = _runner()
    report, records = _synthetic_inventory(1)
    monkeypatch.setattr(runner, "load_inventory", lambda path: (report, records))
    dataset = next(iter(records))
    jobs = tmp_path / runner.MAIN_PROTOCOL_FAMILY / "jobs"
    malformed = jobs / dataset / "seed_777"
    malformed.mkdir(parents=True)
    (malformed / "bad_audit.json").write_text("{")
    failure = jobs / dataset / "seed_778"
    failure.mkdir(parents=True)
    (failure / "bad_failure.json").write_text("{}")
    in_progress = jobs / dataset / ".inprogress-seed_779-42"
    in_progress.mkdir(parents=True)
    _, _, empty_result = runner.aggregate_completed(
        tmp_path, prefix="bad", inventory_json=tmp_path / "x"
    )
    assert empty_result["valid_job_count"] == 0
    assert empty_result["invalid_artifacts"]
    _write_fake_job(tmp_path, runner, dataset, "seed_779", dataset, 779, prefix="bad")
    monkeypatch.setattr(runner, "validate_job_artifacts", lambda *args, **kwargs: (True, "ok"))
    _, _, result = runner.aggregate_completed(tmp_path, prefix="bad", inventory_json=tmp_path / "x")
    assert result["invalid_artifacts"]
    assert result["in_progress_directories"]
    assert result["full_suite_complete"] is False


def test_main_and_official_sensitivity_cannot_complete_or_aggregate_each_other(
    tmp_path, monkeypatch
):
    runner = _runner()
    report, records = _synthetic_inventory(1)
    monkeypatch.setattr(runner, "load_inventory", lambda path: (report, records))
    monkeypatch.setattr(
        runner, "validate_job_artifacts", lambda *args, **kwargs: (True, "ok")
    )
    dataset = next(iter(records))
    _write_fake_job(tmp_path, runner, dataset, "seed_777", dataset, 777, prefix="iso")
    _, _, sensitivity = runner.aggregate_completed(
        tmp_path,
        prefix="iso",
        inventory_json=tmp_path / "x",
        protocol_family=runner.SENSITIVITY_PROTOCOL_FAMILY,
    )
    assert sensitivity["valid_job_count"] == 0
    assert sensitivity["exact_expected_key_set"] is False
    assert sensitivity["full_suite_complete"] is False


def test_candidate_failure_gate_is_production_closed_and_explicit_smoke_relaxable():
    runner = _runner()
    candidates = {"OLS": LinearRegression()}
    record = {
        "candidate": "OLS", "candidate_order": 0, "status": "error",
        "error": "synthetic failure", "config": runner._model_config(candidates["OLS"]),
    }
    try:
        runner._validate_screen_records((record,), candidates, label="center", allow_errors=False)
    except RuntimeError as exc:
        assert "fail-closed" in str(exc)
    else:
        raise AssertionError("production candidate failure was accepted")
    runner._validate_screen_records((record,), candidates, label="center", allow_errors=True)


def test_frozen_lambda_grid_is_architecture_stable_and_bound_to_code_identity():
    runner = _runner()
    assert len(runner.LAMBDA_GRID) == 411
    assert runner.LAMBDA_GRID.flags.writeable is False
    expected = "sha256:f88f26a4e0dbfffa16c166ed3feb2b67d9e2db7b36f8a29164e4956c7bb1f7ed"
    assert runner._array_hash(("lambda_grid", runner.LAMBDA_GRID)) == expected
    config = runner.frozen_scientific_protocol_config(n_jobs=8)
    assert config["methods"]["clear_oob"]["lambda_grid_hash"] == expected
    assert config["methods"]["clear_plus_oob"]["lambda_grid_hash"] == expected
    assert any(
        path.endswith(str(Path("notes") / "unified-uq" / "frozen_lambda_grid.py"))
        for path in runner.code_bundle_identity()["files"]
    )
    source = (ROOT / "experiments/aligned-oob-17/oob_pilot_runner.py").read_text()
    assert "np.logspace" not in source


def test_dependency_and_scientific_config_hashes_change_when_identity_changes():
    runner = _runner()
    config = runner.frozen_scientific_protocol_config(n_jobs=1)
    original = runner.canonical_config_hash(config)
    changed = json.loads(json.dumps(config))
    changed["metric_policy"] = "corrupted"
    assert runner.canonical_config_hash(changed) != original
    versions = runner.dependency_versions()
    assert {"pandas", "numpy", "scikit-learn", "xgboost", "quantile-forest", "pygam"} <= set(versions)
