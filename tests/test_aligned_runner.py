from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import aligned_oob as runner
from scripts import collect_aligned_oob as collector

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_frozen_result_csvs_are_byte_exact_and_complete():
    paths = {
        ROOT / "results/benchmark17/aligned_oob_jobs.csv":
            "f617dbd02407f8f5c59c2a49cdf7b74c4b04e88183f835ffa1fce26593b48382",
        ROOT / "results/benchmark17/split_50_50_jobs.csv":
            "09d037ddfd0a054870f629c5432276ef81a06943aa6e9f6b63154a2f61dcc97b",
        ROOT / "results/benchmark17/studentized_native_jobs.csv":
            "408eefc6d574f860b5a02ab25dd312042913d4530108d9cb20785f7a81986250",
        ROOT / "results/benchmark17/studentized_screened_jobs.csv":
            "84eb181bd68335ab263b0f059761dcf85473f2b8071e2c3ff7d52787aa24ad3d",
        ROOT / "results/benchmark17/studentized_screened_candidates.csv":
            "0b9dd2f2cf1ef7f5b7a207ad403c603e76765cea3e5b3c5b4aad41f248bfdd2b",
    }
    assert {path: sha256(path) for path in paths} == paths

    aligned = pd.read_csv(ROOT / "results/benchmark17/aligned_oob_jobs.csv")
    assert len(aligned) == 1020
    assert aligned[["dataset", "seed", "method"]].duplicated().sum() == 0
    assert set(aligned.groupby(["dataset", "seed"]).size()) == {6}
    assert set(aligned.groupby("dataset")["seed"].nunique()) == {10}
    assert set(aligned["protocol"]) == {"aligned_two_stage_oob_v1"}
    assert (aligned["n_test_expected"] == aligned["n_test_evaluated"]).all()
    assert set(aligned.groupby(["dataset", "seed"])["test_row_hash"].nunique()) == {1}

    main = pd.read_csv(ROOT / "results/benchmark17/split_50_50_jobs.csv")
    assert len(main) == 170
    assert set(main.groupby("dataset")["seed"].nunique()) == {10}
    assert np.all(np.abs(main["n_train"] - main["n_calib"]) <= 1)


def test_screened_studentized_selection_is_reconstructible_from_retained_scores():
    candidates = pd.read_csv(
        ROOT / "results/benchmark17/studentized_screened_candidates.csv"
    )
    jobs = pd.read_csv(ROOT / "results/benchmark17/studentized_screened_jobs.csv")
    assert len(candidates) == 17 * 10 * 8
    assert set(candidates.groupby(["dataset", "seed"]).size()) == {8}
    assert candidates[["dataset", "seed", "candidate"]].duplicated().sum() == 0
    assert candidates["status"].eq("ok").all()

    ordered = candidates.sort_values(
        ["dataset", "seed", "screen_rmse", "candidate_order"]
    )
    winners = ordered.groupby(["dataset", "seed"], as_index=False).first()
    selected = candidates.loc[candidates["selected"]].copy()
    assert len(selected) == 170
    pd.testing.assert_frame_equal(
        winners[["dataset", "seed", "candidate", "screen_rmse"]]
        .sort_values(["dataset", "seed"])
        .reset_index(drop=True),
        selected[["dataset", "seed", "candidate", "screen_rmse"]]
        .sort_values(["dataset", "seed"])
        .reset_index(drop=True),
    )
    recorded = jobs[["dataset", "seed", "selected_scale", "selected_scale_screen_rmse"]]
    merged = winners.merge(recorded, on=["dataset", "seed"], validate="one_to_one")
    assert (merged["candidate"] == merged["selected_scale"]).all()
    np.testing.assert_allclose(
        merged["screen_rmse"], merged["selected_scale_screen_rmse"], rtol=0, atol=1e-15
    )


def test_uncapped_outer_and_screening_splits_are_exact():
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
def test_tiny_job_writes_six_reconstructable_policies(tmp_path, monkeypatch):
    from sklearn.linear_model import LinearRegression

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
    golden = pd.read_csv(ROOT / "results/benchmark17/aligned_oob_jobs.csv")
    jobs = tmp_path / "jobs"
    for (dataset, seed), frame in golden.groupby(["dataset", "seed"], sort=False):
        directory = jobs / dataset / f"seed_{seed}"
        directory.mkdir(parents=True)
        frame.to_csv(directory / "aligned_oob_rows.csv", index=False)
    rebuilt = collector.collect(jobs, tmp_path / "aggregate")
    assert len(rebuilt) == 1020
    assert set(rebuilt.groupby(["dataset", "seed"]).size()) == {6}
    assert not (tmp_path / "aggregate/failures_missing.csv").read_text().strip().splitlines()[1:]
