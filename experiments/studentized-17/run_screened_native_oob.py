#!/usr/bin/env python3
"""Run screened native-forest OOB studentization on frozen aligned centers."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, cast

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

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


native = load_local_module(
    "studentized17_screened_native_base", HERE / "run_native_rf_oob.py"
)
runner = native.runner
analysis = native.analysis

PROTOCOL = "screened_native_forest_oob_absolute_residual_v1"
CANDIDATE = "screened_native_forest_oob_abs"
FLOOR_POLICY = "source_no_relative_floor"
SCREEN_METRIC = "absolute_oob_residual_rmse"
SCREEN_TIE_POLICY = "minimum_rmse_then_declaration_order"
DEFAULT_ARTIFACT_ROOT = native.DEFAULT_ARTIFACT_ROOT
DEFAULT_REFERENCE_ROWS = native.DEFAULT_REFERENCE_ROWS


def build_scale_candidates(n_estimators: int) -> dict[str, Any]:
    """Predeclared coherent local-MAE scale family, in deterministic tie order."""
    common = {
        "n_estimators": int(n_estimators),
        "random_state": 42,
        "n_jobs": 1,
        "bootstrap": True,
        "oob_score": True,
    }
    candidates: dict[str, Any] = {}
    for family, cls in (
        ("rf", RandomForestRegressor),
        ("et", ExtraTreesRegressor),
    ):
        for leaf in (5, 10):
            for max_features, feature_label in ((0.33, "033"), (1.0, "100")):
                name = f"{family}_leaf{leaf}_mf{feature_label}"
                candidates[name] = cls(
                    min_samples_leaf=leaf,
                    max_features=max_features,
                    **common,
                )
    return candidates


def _pool_positions(pool_ids: np.ndarray, selected_ids: np.ndarray) -> np.ndarray:
    lookup = {int(row): pos for pos, row in enumerate(pool_ids)}
    try:
        positions = np.asarray([lookup[int(row)] for row in selected_ids], dtype=np.int64)
    except KeyError as exc:
        raise AssertionError(f"screen row is absent from fit pool: {exc}") from exc
    if len(np.unique(positions)) != len(positions):
        raise AssertionError("screen rows are duplicated")
    return positions


def screen_scale_candidates(
    candidates: dict[str, Any],
    X_pool: np.ndarray,
    residual_target: np.ndarray,
    train_positions: np.ndarray,
    validation_positions: np.ndarray,
) -> tuple[str, list[dict[str, Any]], np.ndarray, np.ndarray, float]:
    """Select the local-MAE learner by held-out RMSE without touching test rows."""
    names = tuple(candidates)
    predictions = np.full((len(names), len(validation_positions)), np.nan, dtype=float)
    scores = np.full(len(names), np.nan, dtype=float)
    records: list[dict[str, Any]] = []
    best: tuple[float, int, str] | None = None
    total_seconds = 0.0
    y_train = residual_target[train_positions]
    y_validation = residual_target[validation_positions]
    for order, (name, template) in enumerate(candidates.items()):
        started = time.perf_counter()
        try:
            fitted = cast(Any, clone(template)).fit(X_pool[train_positions], y_train)
            prediction = np.asarray(
                fitted.predict(X_pool[validation_positions]), dtype=float
            ).ravel()
            if prediction.shape != y_validation.shape or not np.isfinite(prediction).all():
                raise ValueError("validation prediction is nonfinite or wrong-shaped")
            if np.any(prediction <= 0):
                raise ValueError("validation scale prediction is not strictly positive")
            score = float(np.sqrt(np.mean(np.square(y_validation - prediction))))
            if not math.isfinite(score):
                raise ValueError("validation RMSE is nonfinite")
            predictions[order] = prediction
            scores[order] = score
            record = {
                "candidate": name,
                "candidate_order": order,
                "metric": SCREEN_METRIC,
                "score": score,
                "status": "ok",
                "error": None,
                "config": runner.model_config(template),
            }
            key = (score, order, name)
            if best is None or key < best:
                best = key
        except Exception as exc:  # candidate failures are retained as evidence
            record = {
                "candidate": name,
                "candidate_order": order,
                "metric": SCREEN_METRIC,
                "score": None,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "config": runner.model_config(template),
            }
        elapsed = time.perf_counter() - started
        total_seconds += elapsed
        record["seconds"] = elapsed
        records.append(record)
    if best is None:
        raise RuntimeError("all screened native-forest scale candidates failed")
    return best[2], records, predictions, scores, total_seconds


def _identity(
    dataset: str,
    seed: int,
    source: dict[str, Any],
    n_estimators: int,
) -> dict[str, Any]:
    candidates = build_scale_candidates(n_estimators)
    return {
        "schema": "screened_native_forest_oob_studentized_job_v1",
        "protocol": PROTOCOL,
        "dataset": dataset,
        "seed": int(seed),
        "alpha": "0.1",
        "row_cap": None,
        "residual_target": "absolute_row_oob_center_residual",
        "scale_estimand": "conditional_mean_absolute_prediction_error",
        "candidate_registry": [
            {"name": name, "config": runner.model_config(model)}
            for name, model in candidates.items()
        ],
        "screen_metric": SCREEN_METRIC,
        "screen_tie_policy": SCREEN_TIE_POLICY,
        "screen_train_row_hash": hash_row_ids(source["screen_train_ids"]),
        "screen_validation_row_hash": hash_row_ids(source["screen_validation_ids"]),
        "scale_calibration_prediction": "selected_native_forest_tree_oob_mean",
        "scale_test_prediction": "selected_all_tree_mean",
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
        raise runner.ResumeIdentityError("existing screened-native artifact identity differs")
    with np.load(paths["arrays"], allow_pickle=False) as arrays:
        if str(arrays["job_identity_hash"].item()) != identity_hash:
            raise runner.ResumeIdentityError("screened-native component identity differs")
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
    source = native._validate_source(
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
    train_positions = _pool_positions(source["pool_ids"], source["screen_train_ids"])
    validation_positions = _pool_positions(
        source["pool_ids"], source["screen_validation_ids"]
    )
    if set(map(int, train_positions)) & set(map(int, validation_positions)):
        raise AssertionError("screen train and validation positions overlap")
    if set(map(int, train_positions)) | set(map(int, validation_positions)) != set(
        range(len(X_pool))
    ):
        raise AssertionError("screen train/validation positions do not partition pool")

    candidates = build_scale_candidates(n_estimators)
    (
        selected_name,
        screening_records,
        screening_predictions,
        screening_scores,
        screening_seconds,
    ) = screen_scale_candidates(
        candidates,
        X_pool,
        residual_target,
        train_positions,
        validation_positions,
    )
    selected_order = tuple(candidates).index(selected_name)
    selected_screen_score = float(screening_scores[selected_order])

    model = cast(Any, clone(candidates[selected_name]))
    final_fit_started = time.perf_counter()
    model.fit(X_pool, residual_target)
    final_fit_seconds = time.perf_counter() - final_fit_started
    predict_started = time.perf_counter()
    raw_scale_pool, oob_counts = native.explicit_native_oob_prediction(model, X_pool)
    raw_scale_test = np.asarray(model.predict(X_test), dtype=float).ravel()
    if np.any(raw_scale_pool <= 0) or np.any(raw_scale_test <= 0):
        raise RuntimeError("selected native-forest scale must be positive without flooring")
    predict_seconds = time.perf_counter() - predict_started
    scale_pool, floor = runner.apply_scale_floor(
        raw_scale_pool, residual_target, y_pool, FLOOR_POLICY
    )
    scale_test, test_floor = runner.apply_scale_floor(
        raw_scale_test, residual_target, y_pool, FLOOR_POLICY
    )
    if floor != test_floor or floor != 0.0:
        raise AssertionError("screened native protocol must remain floor-free")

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
        raise AssertionError("screened studentized exact-rank calibration mismatch")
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
    screen_hash = runner.array_hash(
        ("candidate_names", np.asarray(tuple(candidates), dtype="U")),
        ("screen_validation_row_ids", source["screen_validation_ids"]),
        ("screen_validation_target", residual_target[validation_positions]),
        ("screen_validation_predictions", screening_predictions),
        ("screen_scores", screening_scores),
    )
    scale_hash = runner.array_hash(
        ("selected_candidate", np.asarray(selected_name)),
        ("residual_target", residual_target),
        ("raw_scale_pool", raw_scale_pool),
        ("raw_scale_test", raw_scale_test),
        ("oob_counts", oob_counts),
        ("scale_pool", scale_pool),
        ("scale_test", scale_test),
    )
    row = {
        "development_role": "screened_scale_protocol_evaluation",
        "protocol": PROTOCOL,
        "strict_response_exclusion": False,
        "dataset": dataset,
        "seed": int(seed),
        "candidate": CANDIDATE,
        "alpha": runner.ALPHA,
        "row_cap": None,
        "residual_target": "absolute_row_oob_center_residual",
        "scale_estimand": "conditional_mean_absolute_prediction_error",
        "screen_metric": SCREEN_METRIC,
        "screen_tie_policy": SCREEN_TIE_POLICY,
        "screen_candidate_count": len(candidates),
        "screen_success_count": int(np.isfinite(screening_scores).sum()),
        "selected_scale": selected_name,
        "selected_scale_order": selected_order,
        "selected_scale_screen_rmse": selected_screen_score,
        "scale_model": type(model).__name__,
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
        "screening_fit_seconds": float(screening_seconds),
        "final_fit_seconds": float(final_fit_seconds),
        "fit_seconds": float(screening_seconds + final_fit_seconds),
        "predict_seconds": float(predict_seconds),
        "calibrate_predict_seconds": float(calibration_seconds),
        "manifest_hash": source["manifest_hash"],
        "center_component_hash": source["center_component_hash"],
        "screen_component_hash": screen_hash,
        "scale_component_hash": scale_hash,
        "test_row_hash": metric.test_row_hash,
        "job_identity_hash": identity_hash,
    }
    arrays = {
        "job_identity_hash": np.asarray(identity_hash),
        "pool_row_ids": source["pool_ids"],
        "test_row_ids": source["test_ids"],
        "screen_train_row_ids": source["screen_train_ids"],
        "screen_validation_row_ids": source["screen_validation_ids"],
        "screen_candidate_names": np.asarray(tuple(candidates), dtype="U"),
        "screen_validation_positions": validation_positions,
        "screen_validation_target": residual_target[validation_positions],
        "screen_validation_predictions": screening_predictions,
        "screen_scores": screening_scores,
        "selected_scale": np.asarray(selected_name),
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
        "screening": {
            "metric": SCREEN_METRIC,
            "tie_policy": SCREEN_TIE_POLICY,
            "selected_candidate": selected_name,
            "selected_order": selected_order,
            "selected_score": selected_screen_score,
            "records": screening_records,
        },
        "selected_model_config": runner.model_config(model),
        "claims": {
            "uncapped": True,
            "scale_learner_screening": True,
            "screen_uses_outer_test": False,
            "row_oob_center_prediction": True,
            "row_oob_scale_prediction": True,
            "strict_response_exclusion": False,
            "validity_label": "two_stage_approximately_oob",
        },
        "counts": {
            "pool": len(source["pool_ids"]),
            "screen_train": len(train_positions),
            "screen_validation": len(validation_positions),
            "test": len(source["test_ids"]),
            "screen_candidates": len(candidates),
            "screen_successes": int(np.isfinite(screening_scores).sum()),
            "minimum_scale_oob_trees": int(oob_counts.min()),
        },
        "component_hashes": {
            "center": source["center_component_hash"],
            "screen": screen_hash,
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
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT.parent / "PCS_UQ/experiments/data/regression",
    )
    parser.add_argument("--reference-rows", type=Path, default=DEFAULT_REFERENCE_ROWS)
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
