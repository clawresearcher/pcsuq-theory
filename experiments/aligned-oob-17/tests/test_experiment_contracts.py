from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "experiments/aligned-oob-17"
RUNNER = EXPERIMENT / "oob_pilot_runner.py"
SCF = EXPERIMENT / "scf"


def load_runner():
    name = "aligned_oob_runner_contracts"
    spec = importlib.util.spec_from_file_location(name, RUNNER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_collector():
    name = "aligned_oob_collector_contracts"
    spec = importlib.util.spec_from_file_location(name, EXPERIMENT / "collect.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_frozen_result_csvs_are_byte_exact_and_complete():
    paths = {
        EXPERIMENT / "results/aggregate/combined_rows.csv":
            "f617dbd02407f8f5c59c2a49cdf7b74c4b04e88183f835ffa1fce26593b48382",
        EXPERIMENT / "results/split-conformal-main-50-50/raw.csv":
            "09d037ddfd0a054870f629c5432276ef81a06943aa6e9f6b63154a2f61dcc97b",
        EXPERIMENT / "results/split-conformal-alt-75-25/raw.csv":
            "5bb4e749a81b56db42d08409ecf3216d3ee07765333819990278b8cd86000b2e",
        ROOT / "experiments/table-s2/results/final/pcs_oob_table_s2_all17_seeds777_786_b1000_original.csv":
            "805a686845b05c21fb29a944ee68cbcfb0dff6b1615b960280132f53ed89921b",
    }
    assert {path: sha256(path) for path in paths} == paths

    aligned = pd.read_csv(EXPERIMENT / "results/aggregate/combined_rows.csv")
    assert len(aligned) == 1020
    assert aligned[["dataset", "seed", "method"]].duplicated().sum() == 0
    assert set(aligned.groupby(["dataset", "seed"]).size()) == {6}
    assert set(aligned.groupby("dataset")["seed"].nunique()) == {10}
    assert set(aligned["protocol"]) == {"aligned_two_stage_oob_v1"}
    assert (aligned["n_test_expected"] == aligned["n_test_evaluated"]).all()
    assert set(aligned.groupby(["dataset", "seed"])["test_row_hash"].nunique()) == {1}

    main = pd.read_csv(EXPERIMENT / "results/split-conformal-main-50-50/raw.csv")
    alternate = pd.read_csv(EXPERIMENT / "results/split-conformal-alt-75-25/raw.csv")
    assert len(main) == len(alternate) == 170
    assert set(main.groupby("dataset")["seed"].nunique()) == {10}
    assert set(alternate.groupby("dataset")["seed"].nunique()) == {10}
    assert np.all(np.abs(main["n_train"] - main["n_calib"]) <= 1)
    assert set(alternate["group_type"]) == {"all"}


def test_uncapped_outer_and_screening_splits_are_exact():
    runner = load_runner()
    pool, test, screen_train, screen_validation = runner.split_rows(101, 777)
    assert len(pool) == 80 and len(test) == 21
    assert not set(pool) & set(test)
    assert set(screen_train) | set(screen_validation) == set(pool)
    assert len(screen_train) == 60 and len(screen_validation) == 20
    args = runner.parse_args(
        [
            "--dataset", "data_airfoil", "--seed", "777",
            "--data-root", "/tmp/data", "--out-dir", "/tmp/out",
            "--b-ep", "20", "--b-al", "10", "--n-jobs", "2",
        ]
    )
    assert args.dataset == "data_airfoil" and not hasattr(args, "uncapped")


def test_compact_components_reconstruct_all_six_intervals_bitwise():
    runner = load_runner()
    center = np.array([5.0, 8.0])
    values = {
        "center_test": center,
        "epistemic_lower_test": center - [1.0, 2.0],
        "epistemic_upper_test": center + [3.0, 4.0],
        "aleatoric_test_median": np.array([0.0, 0.0]),
        "aleatoric_test_lower": np.array([-2.0, -3.0]),
        "aleatoric_test_upper": np.array([4.0, 5.0]),
    }
    for method in runner.METHODS:
        name = method.value
        values[f"param_{name}_gamma"] = np.array(2.0)
        values[f"param_{name}_lambda"] = np.array(0.5)
        values[f"param_{name}_beta"] = np.array(0.0)
    rebuilt = runner.reconstruct_intervals(values)
    assert set(rebuilt) == {method.value for method in runner.METHODS}
    np.testing.assert_array_equal(
        rebuilt["pcs_uq_oob"],
        np.column_stack([center - 2 * np.array([1.0, 2.0]), center + 2 * np.array([3.0, 4.0])]),
    )
    np.testing.assert_array_equal(
        rebuilt["clear_oob"],
        np.column_stack([center - 2 * np.array([2.5, 4.0]), center + 2 * np.array([5.5, 7.0])]),
    )


def test_default_feature_scope_uses_every_x_csv_column(tmp_path):
    runner = load_runner()
    directory = tmp_path / "data_computer"
    directory.mkdir()
    pd.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]}).to_csv(
        directory / "X.csv", index=False
    )
    np.savetxt(directory / "y.csv", [7.0, 8.0])
    pd.DataFrame({"feature": ["c", "a"]}).to_csv(
        directory / "importances.csv", index=False
    )
    X, _, features = runner.load_dataset("data_computer", tmp_path)
    assert X.shape == (2, 3)
    assert features == ("a", "b", "c")
    X, _, features = runner.load_dataset(
        "data_computer",
        tmp_path,
        feature_policy=runner.FEATURE_POLICY_LEGACY_COMPUTER_TOP5,
    )
    assert X.shape == (2, 2)
    assert features == ("c", "a")


def test_tiny_job_writes_six_reconstructable_policies(tmp_path, monkeypatch):
    from sklearn.linear_model import LinearRegression

    runner = load_runner()
    data_root = tmp_path / "data"
    directory = data_root / "data_airfoil"
    directory.mkdir(parents=True)
    rng = np.random.default_rng(20260714)
    X = rng.normal(size=(50, 3))
    y = X @ np.array([1.2, -0.7, 0.4]) + rng.normal(scale=0.25, size=50)
    pd.DataFrame(X, columns=["a", "b", "c"]).to_csv(directory / "X.csv", index=False)
    np.savetxt(directory / "y.csv", y)
    monkeypatch.setattr(
        runner, "build_center_candidates", lambda n_jobs=1: {"OLS": LinearRegression()}
    )
    rows, resumed = runner.run_job(
        "data_airfoil",
        seed=777,
        data_root=data_root,
        out_dir=tmp_path / "out",
        b_ep=32,
        b_al=8,
        n_jobs=1,
        resume=False,
    )
    assert not resumed and len(rows) == 6
    assert tuple(rows.columns) == runner.ROW_COLUMNS
    assert (rows[["calibration_seconds", "prediction_seconds"]] >= 0).all().all()
    paths = runner.job_paths(tmp_path / "out", "data_airfoil", 777)
    meta = json.loads(paths["meta"].read_text())
    assert meta["manifest"]["row_cap_policy"] == "uncapped"
    assert meta["manifest"]["row_ids"]["fit_pool"] == meta["manifest"]["row_ids"]["score"]
    assert meta["claims"] == {"two_stage_oob": True, "strict_response_exclusion": False}
    with np.load(paths["arrays"], allow_pickle=False) as arrays:
        assert arrays["manifest_hash"].item() == meta["manifest_hash"]
        assert arrays["center_config_hash"].item() == meta["manifest"]["center_config_hash"]
        assert arrays["preprocessor_config_hash"].item() == meta["manifest"]["preprocessor_config_hash"]
    assert runner.validate_job(
        paths,
        dataset="data_airfoil",
        seed=777,
        b_ep=32,
        b_al=8,
        feature_policy=runner.FEATURE_POLICY_ALL,
    )


def test_collector_rebuilds_the_1020_row_golden_shape(tmp_path):
    collector = load_collector()
    golden = pd.read_csv(EXPERIMENT / "results/aggregate/combined_rows.csv")
    jobs = tmp_path / "jobs"
    for (dataset, seed), frame in golden.groupby(["dataset", "seed"], sort=False):
        directory = jobs / dataset / f"seed_{seed}"
        directory.mkdir(parents=True)
        frame.to_csv(directory / "aligned_oob_rows.csv", index=False)
    rebuilt = collector.collect(jobs, tmp_path / "aggregate")
    assert len(rebuilt) == 1020
    assert set(rebuilt.groupby(["dataset", "seed"]).size()) == {6}
    assert not (tmp_path / "aggregate/failures_missing.csv").read_text().strip().splitlines()[1:]


def test_minimal_scf_syntax_task_mapping_and_three_dry_run_arrays(tmp_path):
    scripts = tuple(SCF / name for name in ("submit.sh", "run_task.sh", "status.sh", "collect.sh"))
    for script in scripts:
        subprocess.run(["bash", "-n", script], check=True)

    data_root = tmp_path / "data"
    results_root = tmp_path / "results"
    fake_bin = tmp_path / "bin"
    data_root.mkdir()
    results_root.mkdir()
    fake_bin.mkdir()
    fake_sbatch = fake_bin / "sbatch"
    fake_sbatch.write_text("#!/bin/sh\nexit 91\n")
    fake_sbatch.chmod(0o755)
    env = {
        **os.environ,
        "PYTHON_BIN": sys.executable,
        "DATA_ROOT": str(data_root),
        "RESULTS_ROOT": str(results_root),
        "PATH": f"{fake_bin}:/usr/bin:/bin",
        "SLURM_CPUS_PER_TASK": "12",
    }
    before = tuple(results_root.rglob("*"))

    runner = load_runner()
    boundary_ids = (0, 20, 110, 169)
    for task_id in boundary_ids:
        completed = subprocess.run(
            [SCF / "run_task.sh", "--dry-run", str(task_id)],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        expected_dataset = runner.DATASETS[task_id // 10]
        expected_seed = 777 + task_id % 10
        assert runner.job_paths(results_root, expected_dataset, expected_seed)["root"] == (
            results_root / "jobs" / expected_dataset / f"seed_{expected_seed}"
        )
        assert f"task_id={task_id} dataset={expected_dataset} seed={expected_seed}" in completed.stdout
        assert "--b-ep 1000" in completed.stdout
        assert "--b-al 100" in completed.stdout
        assert "--n-jobs 8" in completed.stdout
        assert "--feature-policy all_x_csv_columns" in completed.stdout
        assert f"--out-dir {results_root}" in completed.stdout
        assert "--no-resume" not in completed.stdout

    submission = subprocess.run(
        [SCF / "submit.sh", "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    commands = [
        shlex.split(line.removeprefix("DRY RUN:"))
        for line in submission.stdout.splitlines()
        if line.startswith("DRY RUN:")
    ]
    assert len(commands) == 3
    expected_resources = {
        "0-19,30-109,120-159%16": ("32G", "24:00:00"),
        "20-29,110-119%16": ("64G", "24:00:00"),
        "160-169%16": ("80G", "36:00:00"),
    }
    seen_ids = set()
    for command in commands:
        assert command[:2] == ["sbatch", "--parsable"]
        assert "--partition=jsteinhardt" in command
        assert "--cpus-per-task=8" in command
        assert "--nice=10000" in command and "--requeue" in command
        exports = next(value for value in command if value.startswith("--export="))
        assert exports.startswith("--export=ALL,") and exports.count(",") == 3
        assert "PYTHON_BIN=" in exports and "DATA_ROOT=" in exports and "RESULTS_ROOT=" in exports
        array = next(value.removeprefix("--array=") for value in command if value.startswith("--array="))
        memory, walltime = expected_resources[array]
        assert f"--mem={memory}" in command and f"--time={walltime}" in command
        ranges = array.rsplit("%", 1)[0]
        for item in ranges.split(","):
            start, end = map(int, item.split("-"))
            seen_ids.update(range(start, end + 1))
    assert seen_ids == set(range(170))
    assert tuple(results_root.rglob("*")) == before


def test_scf_records_earlier_job_ids_when_a_later_submission_fails(tmp_path):
    data_root = tmp_path / "data"
    results_root = tmp_path / "results"
    fake_bin = tmp_path / "bin"
    for directory in (data_root, results_root, fake_bin):
        directory.mkdir()
    counter = tmp_path / "sbatch-count"
    fake_sbatch = fake_bin / "sbatch"
    fake_sbatch.write_text(
        "#!/bin/sh\n"
        "count=0; test ! -f \"$FAKE_SBATCH_COUNT\" || count=$(cat \"$FAKE_SBATCH_COUNT\")\n"
        "count=$((count + 1)); printf '%s\\n' \"$count\" > \"$FAKE_SBATCH_COUNT\"\n"
        "test \"$count\" -eq 1 && { echo 41001; exit 0; }\n"
        "exit 91\n"
    )
    fake_sbatch.chmod(0o755)
    env = {
        **os.environ,
        "PYTHON_BIN": sys.executable,
        "DATA_ROOT": str(data_root),
        "RESULTS_ROOT": str(results_root),
        "FAKE_SBATCH_COUNT": str(counter),
        "PATH": f"{fake_bin}:/usr/bin:/bin",
    }
    completed = subprocess.run(
        [SCF / "submit.sh"], capture_output=True, text=True, env=env
    )
    assert completed.returncode != 0
    ids = (results_root / "scf/job_ids.env").read_text()
    assert ids == "ORDINARY_JOB_ID=41001\n"

    squeue_args = tmp_path / "squeue-args"
    fake_squeue = fake_bin / "squeue"
    fake_squeue.write_text(
        "#!/bin/sh\nprintf '%s\\n' \"$*\" > \"$FAKE_SQUEUE_ARGS\"\necho active\n"
    )
    fake_squeue.chmod(0o755)
    env["FAKE_SQUEUE_ARGS"] = str(squeue_args)
    blocked = subprocess.run(
        [SCF / "submit.sh"], capture_output=True, text=True, env=env
    )
    assert blocked.returncode != 0 and "still active" in blocked.stderr
    assert squeue_args.read_text().strip() == "-h -j 41001"
    assert counter.read_text().strip() == "2"
