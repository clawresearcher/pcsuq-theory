#!/usr/bin/env python3
"""Cheap direct-scale challenge using frozen aligned-OOB center artifacts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_protocol import (  # noqa: E402
    MethodId,
    ProtocolId,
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


runner = load_local_module("studentized17_runner", HERE / "run.py")
analysis = load_local_module(
    "studentized17_artifact_analysis", HERE / "analyze_existing_oob_artifacts.py"
)

SCALE_MODELS = {
    "bagged_rf_mad": "source_rf",
    "bagged_qrf_q90": "qrf_q90",
    "bagged_qxgb_q90": "qxgb_q90",
}


def load_reference_rows(path: Path) -> dict[tuple[str, int, str], dict[str, float]]:
    frame = pd.read_csv(path)
    output: dict[tuple[str, int, str], dict[str, float]] = {}
    for row in frame.itertuples(index=False):
        output[(row.dataset, int(row.seed), row.method)] = {
            "interval_score": float(row.interval_score),
            "mean_width": float(row.mean_width),
            "coverage": float(row.coverage),
        }
    return output


def load_combined_candidate(path: Path) -> dict[tuple[str, int], dict[str, float]]:
    frame = pd.read_csv(path)
    frame = frame[
        (frame["candidate"] == "aleatoric_half_span_plus_epistemic_l2")
        & (frame["floor_policy"] == "mad05")
    ]
    if len(frame) != 170:
        raise ValueError(f"combined finalist rows={len(frame)}, expected 170")
    return {
        (row.dataset, int(row.seed)): {
            "interval_score": float(row.interval_score),
            "mean_width": float(row.mean_width),
            "coverage": float(row.coverage),
        }
        for row in frame.itertuples(index=False)
    }


def run_job(
    dataset: str,
    seed: int,
    *,
    b_scale: int,
    jobs_root: Path,
    data_root: Path,
    output_root: Path,
    reference_path: Path,
    combined_path: Path,
    resume: bool,
) -> tuple[str, int, int, bool, float]:
    started = time.perf_counter()
    output_dir = output_root / dataset / f"seed_{seed}"
    rows_path = output_dir / "rows.csv"
    audit_out = output_dir / "audit.json"
    expected_rows = len(SCALE_MODELS)
    if resume and rows_path.is_file() and audit_out.is_file():
        resumed_rows = pd.read_csv(rows_path)
        audit = json.loads(audit_out.read_text())
        if (
            len(resumed_rows) == expected_rows
            and audit.get("status") == "ok"
            and audit.get("B_scale_requested") == b_scale
        ):
            return dataset, seed, len(resumed_rows), True, time.perf_counter() - started

    references = load_reference_rows(reference_path)
    combined = load_combined_candidate(combined_path)
    X, y, _ = runner.load_dataset(dataset, data_root)
    pool_ids, test_ids = analysis.outer_rows(len(y), seed)
    job_dir = jobs_root / dataset / f"seed_{seed}"
    artifact_path = job_dir / "aligned_oob_arrays.npz"
    audit_path = job_dir / "aligned_oob_audit.json"
    artifact_audit = json.loads(audit_path.read_text())
    with np.load(artifact_path, allow_pickle=False) as arrays:
        if not np.array_equal(np.asarray(arrays["test_row_ids"], dtype=np.int64), test_ids):
            raise AssertionError("frozen artifact test rows differ")
        center_pool = np.asarray(arrays["center_pool_oob"], dtype=float)
        center_test = np.asarray(arrays["center_test"], dtype=float)
        expected_test_hash = str(arrays["test_row_hash"].item())
    X_pool, y_pool = X[pool_ids], y[pool_ids]
    X_test, y_test = X[test_ids], y[test_ids]
    absolute_residual = np.abs(y_pool - center_pool)
    transformed_target, transform = runner.prepare_scale_target(
        absolute_residual, "abs", y_pool
    )
    additive = references[(dataset, seed, "additive_oob")]
    combined_finalist = combined[(dataset, seed)]

    rows: list[dict[str, object]] = []
    audits: list[dict[str, object]] = []
    for candidate, model_name in SCALE_MODELS.items():
        model = runner.build_model(model_name)
        plan = runner.coverage_completed_bootstrap_plan(
            len(pool_ids),
            b_scale,
            runner._substream_seed(seed, f"frozen_center_scale_pilot::{candidate}"),
        )
        bundle = runner.fit_bagged_scale_bundle(
            X_pool,
            transformed_target,
            X_test,
            model,
            transform,
            plan,
        )
        scale_pool, floor = runner.apply_scale_floor(
            bundle.raw_scale_pool,
            absolute_residual,
            y_pool,
            "median_fraction_0.05",
        )
        scale_test, test_floor = runner.apply_scale_floor(
            bundle.raw_scale_test,
            absolute_residual,
            y_pool,
            "median_fraction_0.05",
        )
        if floor != test_floor:
            raise AssertionError("pool/test scale floor differs")
        policy, intervals, _ = runner.calibrate_and_predict(
            "studentized",
            y_pool,
            center_pool,
            center_test,
            scale_score=scale_pool,
            scale_test=scale_test,
        )
        result = strict_paired_regression_metrics(
            y_test,
            intervals,
            test_row_ids=test_ids,
            alpha="0.1",
            expected_test_row_hash=expected_test_hash,
            protocol=ProtocolId.ALIGNED_TWO_STAGE_OOB_V1,
            method=MethodId.STUDENTIZED_SHARED_CENTER,
            dataset=dataset,
            seed=seed,
            manifest_hash=artifact_audit["manifest_hash"],
        )
        rows.append(
            {
                "development_role": "frozen_center_direct_scale_pilot",
                "dataset": dataset,
                "seed": seed,
                "candidate": candidate,
                "protocol": "two_stage_approximately_oob",
                "strict_response_exclusion": False,
                "B_scale_requested": b_scale,
                "B_scale_effective": plan.effective_fits,
                "minimum_scale_oob_count": int(plan.oob_counts.min()),
                "q": float(policy.gamma),
                "floor": floor,
                "floor_bind_pool": float(np.mean(bundle.raw_scale_pool < floor)),
                "coverage": result.marginal_coverage,
                "mean_width": result.mean_width,
                "mean_width_scaled": result.mean_width_scaled,
                "two_sided_pinball_loss": result.two_sided_pinball_loss,
                "interval_score": result.interval_score,
                "response_range": result.response_range,
                "score_ratio_to_additive": result.interval_score
                / additive["interval_score"],
                "score_ratio_to_combined_finalist": result.interval_score
                / combined_finalist["interval_score"],
                "width_ratio_to_additive": result.mean_width / additive["mean_width"],
                "fit_seconds": bundle.fit_seconds,
                "predict_seconds": bundle.predict_seconds,
                "test_row_hash": result.test_row_hash,
                "manifest_hash": result.manifest_hash,
                "scale_component_hash": bundle.component_hash,
            }
        )
        audits.append(
            {
                "candidate": candidate,
                "model_config": runner.model_config(model),
                "B_requested": b_scale,
                "B_effective": plan.effective_fits,
                "minimum_oob_count": int(plan.oob_counts.min()),
                "scale_component_hash": bundle.component_hash,
            }
        )

    frame = pd.DataFrame(rows).sort_values("candidate")
    output_dir.mkdir(parents=True, exist_ok=True)
    temporary_csv = rows_path.with_suffix(".tmp.csv")
    frame.to_csv(temporary_csv, index=False)
    temporary_csv.replace(rows_path)
    audit_payload = {
        "status": "ok",
        "dataset": dataset,
        "seed": seed,
        "B_scale_requested": b_scale,
        "source_artifact": str(artifact_path),
        "source_artifact_sha256": analysis.sha256_file(artifact_path),
        "claims": {
            "frozen_center_refit": False,
            "two_stage_oob": True,
            "strict_response_exclusion": False,
        },
        "candidates": audits,
    }
    temporary_json = audit_out.with_suffix(".tmp.json")
    temporary_json.write_text(json.dumps(audit_payload, indent=2, sort_keys=True) + "\n")
    temporary_json.replace(audit_out)
    return dataset, seed, len(frame), False, time.perf_counter() - started


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=runner.DATASETS, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--B-scale", "--b-scale", dest="b_scale", type=int, default=10)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("/root/pcsuq-artifacts/aligned-oob-17"),
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT.parent / "PCS_UQ/experiments/data/regression",
    )
    parser.add_argument(
        "--reference-rows",
        type=Path,
        default=ROOT / "experiments/aligned-oob-17/results/aggregate/combined_rows.csv",
    )
    parser.add_argument(
        "--combined-finalist-rows",
        type=Path,
        default=HERE / "results/artifact-oob-screen/candidate_rows.csv",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0 or args.b_scale <= 0:
        parser.error("workers and B-scale must be positive")
    output = args.output_dir.resolve()
    if output == ROOT or ROOT in output.parents:
        parser.error("pilot output must stay outside the repository")
    return args


def main() -> int:
    args = parse_args()
    jobs_root = analysis.resolve_artifact_jobs(args.artifact_root)
    tasks = [
        (
            dataset,
            seed,
        )
        for dataset in args.datasets
        for seed in args.seeds
    ]
    kwargs = {
        "b_scale": args.b_scale,
        "jobs_root": jobs_root,
        "data_root": args.data_root,
        "output_root": args.output_dir,
        "reference_path": args.reference_rows,
        "combined_path": args.combined_finalist_rows,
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
    for dataset, seed, rows, resumed, seconds in sorted(results):
        print(
            f"DONE dataset={dataset} seed={seed} rows={rows} "
            f"status={'resumed' if resumed else 'computed'} elapsed={seconds:.3f}s"
        )
    print(f"COMPLETE jobs={len(results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
