#!/usr/bin/env python3
"""Run direct absolute-residual RF studentization on frozen aligned-OOB centers."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble._forest import (  # type: ignore[attr-defined]
    _generate_unsampled_indices,
    _get_n_samples_bootstrap,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_protocol import (  # noqa: E402
    MethodId,
    ProtocolId,
    hash_row_ids,
    strict_paired_regression_metrics,
)


def load_local_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


runner = load_local_module("studentized17_native_runner", HERE / "run.py")
analysis = load_local_module(
    "studentized17_native_analysis", HERE / "analyze_existing_oob_artifacts.py"
)

PROTOCOL = "native_rf_oob_absolute_residual_v2"
CANDIDATE = "native_rf_oob_abs"
FLOOR_POLICY = "source_no_relative_floor"
DEFAULT_ARTIFACT_ROOT = Path(
    "/root/pcsuq-artifacts/aligned-oob-17/full-feature-merged-v2/jobs"
)
DEFAULT_REFERENCE_ROWS = Path(
    "/root/pcsuq-artifacts/aligned-oob-17/full-feature-merged-v2/aggregate/combined_rows.csv"
)
DEFAULT_DATA_ROOT = ROOT.parent / "PCS_UQ/experiments/data/regression"


def scale_model(n_estimators: int) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=int(n_estimators),
        min_samples_leaf=5,
        max_features=0.33,
        random_state=42,
        n_jobs=1,
        bootstrap=True,
        oob_score=True,
    )


def explicit_native_oob_prediction(
    model: RandomForestRegressor, X: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct sklearn's OOB regression mean and per-row tree counts."""
    X_values = np.asarray(X, dtype=float)
    n_samples = len(X_values)
    n_bootstrap = _get_n_samples_bootstrap(n_samples, model.max_samples, None)
    sums = np.zeros(n_samples, dtype=float)
    counts = np.zeros(n_samples, dtype=np.int64)
    for estimator in model.estimators_:
        omitted = _generate_unsampled_indices(
            estimator.random_state, n_samples, n_bootstrap, None
        )
        if len(omitted):
            sums[omitted] += np.asarray(
                estimator.predict(X_values[omitted]), dtype=float
            ).ravel()
            counts[omitted] += 1
    if np.any(counts == 0):
        missing = np.flatnonzero(counts == 0)
        raise RuntimeError(f"native RF gives no OOB scale prediction for rows {missing[:20]}")
    prediction = sums / counts
    sklearn_prediction = np.asarray(model.oob_prediction_, dtype=float).ravel()
    np.testing.assert_allclose(prediction, sklearn_prediction, rtol=0, atol=1e-12)
    return prediction, counts


def dataset_content_hash(
    X: np.ndarray, y: np.ndarray, features: tuple[str, ...]
) -> str:
    return runner.array_hash(
        ("X", np.asarray(X, dtype=float)),
        ("y", np.asarray(y, dtype=float)),
        ("features", np.asarray(features, dtype="U")),
    )


def require_matching_dataset_content(
    source_hash: str, current_hash: str, *, dataset: str, seed: int
) -> None:
    if source_hash != current_hash:
        raise AssertionError(
            f"{dataset} seed {seed}: source dataset content/feature mismatch"
        )


def _validate_source(
    dataset: str,
    seed: int,
    *,
    jobs_root: Path,
    data_root: Path,
) -> dict[str, Any]:
    X, y, features = runner.load_dataset(dataset, data_root)
    pool_ids, test_ids = analysis.outer_rows(len(y), seed)
    job_dir = jobs_root / dataset / f"seed_{seed}"
    arrays_path = job_dir / "aligned_oob_arrays.npz"
    audit_path = job_dir / "aligned_oob_audit.json"
    if not arrays_path.is_file() or not audit_path.is_file():
        raise FileNotFoundError(f"missing aligned-OOB source for {dataset} seed {seed}")
    audit = json.loads(audit_path.read_text())
    if (
        audit.get("status") != "ok"
        or audit.get("dataset") != dataset
        or int(audit.get("seed", -1)) != seed
    ):
        raise AssertionError(f"{dataset} seed {seed}: source audit identity mismatch")

    current_dataset_hash = dataset_content_hash(X, y, features)
    with np.load(arrays_path, allow_pickle=False) as arrays:
        manifest = analysis.reconstruct_manifest(audit, arrays, pool_ids, test_ids)
        require_matching_dataset_content(
            manifest.dataset_content_hash,
            current_dataset_hash,
            dataset=dataset,
            seed=seed,
        )
        expected_pool_hash = hash_row_ids(pool_ids)
        expected_test_hash = hash_row_ids(test_ids)
        if (
            manifest.dataset_name != dataset
            or manifest.split_seed != seed
            or manifest.manifest_hash != audit["manifest_hash"]
            or manifest.fit_pool_row_hash != expected_pool_hash
            or manifest.score_row_hash != expected_pool_hash
            or manifest.test_row_hash != expected_test_hash
            or str(arrays["fit_pool_row_hash"].item()) != expected_pool_hash
            or str(arrays["score_row_hash"].item()) != expected_pool_hash
            or str(arrays["test_row_hash"].item()) != expected_test_hash
            or not np.array_equal(
                np.asarray(arrays["test_row_ids"], dtype=np.int64), test_ids
            )
            or not np.array_equal(
                np.asarray(arrays["y_test"], dtype=float), y[test_ids]
            )
        ):
            raise AssertionError(f"{dataset} seed {seed}: source manifest/row mismatch")
        center_pool = np.asarray(arrays["center_pool_oob"], dtype=float)
        center_test = np.asarray(arrays["center_test"], dtype=float)
        screen_train_ids = np.asarray(arrays["screen_train_row_ids"], dtype=np.int64)
        screen_validation_ids = np.asarray(
            arrays["screen_validation_row_ids"], dtype=np.int64
        )
        if (
            tuple(map(int, screen_train_ids)) != manifest.screen_train_row_ids
            or tuple(map(int, screen_validation_ids))
            != manifest.screen_validation_row_ids
            or set(map(int, screen_train_ids))
            | set(map(int, screen_validation_ids))
            != set(map(int, pool_ids))
            or set(map(int, screen_train_ids))
            & set(map(int, screen_validation_ids))
        ):
            raise AssertionError(f"{dataset} seed {seed}: screening row mismatch")
        center_component_hash = runner.array_hash(
            ("center_train_oob", center_pool), ("center_test", center_test)
        ).removeprefix("sha256:")
        recorded_center_hash = audit.get("component_hashes", {}).get("center")
        if (
            recorded_center_hash is not None
            and str(recorded_center_hash).removeprefix("sha256:")
            != center_component_hash
        ):
            raise AssertionError(f"{dataset} seed {seed}: center hash mismatch")
    if len(center_pool) != len(pool_ids) or len(center_test) != len(test_ids):
        raise AssertionError(f"{dataset} seed {seed}: center shape mismatch")
    if not np.isfinite(center_pool).all() or not np.isfinite(center_test).all():
        raise AssertionError(f"{dataset} seed {seed}: nonfinite center")
    return {
        "X": X,
        "y": y,
        "features": features,
        "dataset_content_hash": current_dataset_hash,
        "pool_ids": pool_ids,
        "test_ids": test_ids,
        "screen_train_ids": screen_train_ids,
        "screen_validation_ids": screen_validation_ids,
        "center_pool": center_pool,
        "center_test": center_test,
        "manifest_hash": manifest.manifest_hash,
        "test_row_hash": expected_test_hash,
        "center_component_hash": center_component_hash,
        "arrays_path": arrays_path,
        "audit_path": audit_path,
    }


def _identity(
    dataset: str,
    seed: int,
    source: dict[str, Any],
    n_estimators: int,
) -> dict[str, Any]:
    model = scale_model(n_estimators)
    return {
        "schema": "native_rf_oob_studentized_job_v1",
        "protocol": PROTOCOL,
        "dataset": dataset,
        "seed": int(seed),
        "alpha": "0.1",
        "row_cap": None,
        "residual_target": "absolute_row_oob_center_residual",
        "scale_estimand": "conditional_mean_absolute_prediction_error",
        "scale_model": runner.model_config(model),
        "scale_calibration_prediction": "native_random_forest_tree_oob_mean",
        "scale_test_prediction": "all_tree_mean",
        "floor_policy": FLOOR_POLICY,
        "source_manifest_hash": source["manifest_hash"],
        "source_center_component_hash": source["center_component_hash"],
        "pool_row_hash": hash_row_ids(source["pool_ids"]),
        "test_row_hash": source["test_row_hash"],
        "dataset_content_hash": source["dataset_content_hash"],
    }


def _paths(output_root: Path, dataset: str, seed: int) -> dict[str, Path]:
    root = output_root / dataset / f"seed_{seed}"
    return {
        "root": root,
        "rows": root / "rows.csv",
        "audit": root / "audit.json",
        "arrays": root / "components.npz",
    }


def _resume_ok(paths: dict[str, Path], identity_hash: str) -> bool:
    if not all(paths[key].is_file() for key in ("rows", "audit", "arrays")):
        return False
    audit = json.loads(paths["audit"].read_text())
    rows = pd.read_csv(paths["rows"])
    if (
        audit.get("status") != "ok"
        or audit.get("job_identity_hash") != identity_hash
        or len(rows) != 1
        or set(rows["job_identity_hash"]) != {identity_hash}
    ):
        raise runner.ResumeIdentityError("existing native-RF artifact identity differs")
    with np.load(paths["arrays"], allow_pickle=False) as arrays:
        if str(arrays["job_identity_hash"].item()) != identity_hash:
            raise runner.ResumeIdentityError("native-RF component identity differs")
    return True


def run_job(
    dataset: str,
    seed: int,
    *,
    n_estimators: int,
    jobs_root: Path,
    data_root: Path,
    output_root: Path,
    reference_path: Path,
    resume: bool,
) -> tuple[str, int, bool, float]:
    started = time.perf_counter()
    source = _validate_source(
        dataset, seed, jobs_root=jobs_root, data_root=data_root
    )
    identity = _identity(dataset, seed, source, n_estimators)
    identity_hash = runner.canonical_hash(identity)
    paths = _paths(output_root, dataset, seed)
    if resume and _resume_ok(paths, identity_hash):
        return dataset, seed, True, time.perf_counter() - started

    X_pool = source["X"][source["pool_ids"]]
    y_pool = source["y"][source["pool_ids"]]
    X_test = source["X"][source["test_ids"]]
    y_test = source["y"][source["test_ids"]]
    residual_target = np.abs(y_pool - source["center_pool"])

    model = scale_model(n_estimators)
    fit_started = time.perf_counter()
    model.fit(X_pool, residual_target)
    fit_seconds = time.perf_counter() - fit_started
    predict_started = time.perf_counter()
    raw_scale_pool, oob_counts = explicit_native_oob_prediction(model, X_pool)
    raw_scale_test = np.asarray(model.predict(X_test), dtype=float).ravel()
    if np.any(raw_scale_pool <= 0) or np.any(raw_scale_test <= 0):
        raise RuntimeError("native RF scale must be strictly positive without flooring")
    predict_seconds = time.perf_counter() - predict_started
    scale_pool, floor = runner.apply_scale_floor(
        raw_scale_pool, residual_target, y_pool, FLOOR_POLICY
    )
    scale_test, test_floor = runner.apply_scale_floor(
        raw_scale_test, residual_target, y_pool, FLOOR_POLICY
    )
    if floor != test_floor:
        raise AssertionError("pool/test floor mismatch")

    calibration_started = time.perf_counter()
    policy, intervals, rank_result = runner.calibrate_and_predict(
        "studentized",
        y_pool,
        source["center_pool"],
        source["center_test"],
        scale_score=scale_pool,
        scale_test=scale_test,
    )
    calibration_seconds = time.perf_counter() - calibration_started
    if not rank_result.attainable or rank_result.q != policy.gamma:
        raise AssertionError("studentized exact-rank calibration mismatch")
    metric = strict_paired_regression_metrics(
        y_test,
        intervals,
        test_row_ids=source["test_ids"],
        alpha="0.1",
        expected_test_row_hash=source["test_row_hash"],
        protocol=ProtocolId.ALIGNED_TWO_STAGE_OOB_V1,
        method=MethodId.STUDENTIZED_SHARED_CENTER,
        dataset=dataset,
        seed=seed,
        manifest_hash=source["manifest_hash"],
    )
    references = analysis.load_references(reference_path)
    additive = references[(dataset, seed, "additive_oob")]
    pcs = references[(dataset, seed, "pcs_uq_oob")]
    clear = references[(dataset, seed, "clear_oob")]
    scale_hash = runner.array_hash(
        ("residual_target", residual_target),
        ("raw_scale_pool", raw_scale_pool),
        ("raw_scale_test", raw_scale_test),
        ("oob_counts", oob_counts),
        ("scale_pool", scale_pool),
        ("scale_test", scale_test),
    )
    row = {
        "development_role": "direct_scale_protocol_evaluation",
        "protocol": PROTOCOL,
        "strict_response_exclusion": False,
        "dataset": dataset,
        "seed": int(seed),
        "candidate": CANDIDATE,
        "alpha": runner.ALPHA,
        "row_cap": None,
        "residual_target": "absolute_row_oob_center_residual",
        "scale_estimand": "conditional_mean_absolute_prediction_error",
        "scale_model": "RandomForestRegressor",
        "n_estimators": int(n_estimators),
        "q": float(policy.gamma),
        "floor": float(floor),
        "floor_bind_pool": float(np.mean(raw_scale_pool < floor)),
        "floor_bind_test": float(np.mean(raw_scale_test < floor)),
        "minimum_scale_oob_trees": int(oob_counts.min()),
        "mean_scale_oob_trees": float(oob_counts.mean()),
        "coverage": metric.marginal_coverage,
        "mean_width": metric.mean_width,
        "median_width": metric.median_width,
        "mean_width_scaled": metric.mean_width_scaled,
        "median_width_scaled": metric.median_width_scaled,
        "two_sided_pinball_loss": metric.two_sided_pinball_loss,
        "interval_score": metric.interval_score,
        "response_range": metric.response_range,
        "score_ratio_to_additive": metric.interval_score / additive["interval_score"],
        "score_ratio_to_pcs": metric.interval_score / pcs["interval_score"],
        "score_ratio_to_clear": metric.interval_score / clear["interval_score"],
        "width_ratio_to_additive": metric.mean_width / additive["mean_width"],
        "coverage_delta_to_additive": metric.marginal_coverage - additive["coverage"],
        "fit_seconds": float(fit_seconds),
        "predict_seconds": float(predict_seconds),
        "calibrate_predict_seconds": float(calibration_seconds),
        "manifest_hash": source["manifest_hash"],
        "center_component_hash": source["center_component_hash"],
        "scale_component_hash": scale_hash,
        "test_row_hash": metric.test_row_hash,
        "job_identity_hash": identity_hash,
    }
    arrays = {
        "job_identity_hash": np.asarray(identity_hash),
        "pool_row_ids": source["pool_ids"],
        "test_row_ids": source["test_ids"],
        "y_test": y_test,
        "center_pool_oob": source["center_pool"],
        "center_test": source["center_test"],
        "residual_target": residual_target,
        "raw_scale_pool_oob": raw_scale_pool,
        "raw_scale_test": raw_scale_test,
        "scale_pool_oob": scale_pool,
        "scale_test": scale_test,
        "scale_oob_tree_counts": oob_counts,
        "intervals": intervals,
    }
    audit = {
        "status": "ok",
        "dataset": dataset,
        "seed": int(seed),
        "job_identity": identity,
        "job_identity_hash": identity_hash,
        "source_arrays": str(source["arrays_path"]),
        "source_arrays_sha256": analysis.sha256_file(source["arrays_path"]),
        "source_audit": str(source["audit_path"]),
        "source_audit_sha256": analysis.sha256_file(source["audit_path"]),
        "model_config": runner.model_config(model),
        "claims": {
            "uncapped": True,
            "no_scale_learner_screening": True,
            "row_oob_center_prediction": True,
            "row_oob_scale_prediction": True,
            "strict_response_exclusion": False,
            "validity_label": "two_stage_approximately_oob",
        },
        "counts": {
            "pool": len(source["pool_ids"]),
            "test": len(source["test_ids"]),
            "minimum_scale_oob_trees": int(oob_counts.min()),
        },
        "component_hashes": {
            "center": source["center_component_hash"],
            "scale": scale_hash,
        },
    }

    paths["root"].mkdir(parents=True, exist_ok=True)
    runner._atomic_csv(pd.DataFrame([row]), paths["rows"])
    runner._atomic_npz(paths["arrays"], arrays)
    runner._atomic_json(audit, paths["audit"])
    return dataset, seed, False, time.perf_counter() - started


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=runner.DATASETS, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=DEFAULT_ARTIFACT_ROOT,
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
    )
    parser.add_argument(
        "--reference-rows",
        type=Path,
        default=DEFAULT_REFERENCE_ROWS,
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0 or args.n_estimators <= 0:
        parser.error("workers and n-estimators must be positive")
    output = args.output_dir.resolve()
    if output == ROOT or ROOT in output.parents:
        parser.error("raw job output must stay outside the repository")
    return args


def main() -> int:
    args = parse_args()
    jobs_root = analysis.resolve_artifact_jobs(args.artifact_root)
    tasks = [(dataset, seed) for dataset in args.datasets for seed in args.seeds]
    kwargs = {
        "n_estimators": args.n_estimators,
        "jobs_root": jobs_root,
        "data_root": args.data_root,
        "output_root": args.output_dir,
        "reference_path": args.reference_rows,
        "resume": not args.no_resume,
    }
    results = []
    if args.workers == 1:
        results = [run_job(dataset, seed, **kwargs) for dataset, seed in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(run_job, dataset, seed, **kwargs): (dataset, seed)
                for dataset, seed in tasks
            }
            for future in as_completed(futures):
                results.append(future.result())
    for dataset, seed, resumed, seconds in sorted(results):
        print(
            f"DONE dataset={dataset} seed={seed} "
            f"status={'resumed' if resumed else 'computed'} elapsed={seconds:.3f}s"
        )
    print(f"COMPLETE jobs={len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
