#!/usr/bin/env python3
"""Artifact-only studentized screen over the 170 aligned-OOB jobs.

This does not fit models. It derives candidate local scales from frozen shared
center/epistemic/aleatoric component arrays, recalibrates exact studentized
conformal intervals on the original fit pool, and evaluates the preserved test
rows with the repository's strict metric helper.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_protocol import (  # noqa: E402
    MethodId,
    OobBenchmarkManifest,
    ProtocolId,
    hash_row_ids,
    strict_paired_regression_metrics,
)
from unified_uq import RegressionUQ  # noqa: E402

ALPHA_STRING = "0.1"

DATASETS = (
    "data_energy_efficiency",
    "data_concrete",
    "data_insurance",
    "data_airfoil",
    "data_debutanizer",
    "data_qsar",
    "data_parkinsons",
    "data_kin8nm",
    "data_computer",
    "data_powerplant",
    "data_naval_propulsion",
    "data_miami_housing",
    "data_elevator",
    "data_ca_housing",
    "data_superconductor",
    "data_protein_structure",
    "data_diamond",
)
SEEDS = tuple(range(777, 787))
SCALE_CANDIDATES = (
    "aleatoric_half_span",
    "aleatoric_centered_max",
    "aleatoric_absolute_edge",
    "aleatoric_half_span_plus_epistemic_l2",
    "aleatoric_half_span_plus_epistemic_max",
)
FLOOR_POLICIES = ("none", "mad05")


def reconstruct_manifest(
    audit: dict[str, Any],
    arrays: Any,
    pool_ids: np.ndarray,
    test_ids: np.ndarray,
) -> OobBenchmarkManifest:
    """Rebuild the typed source manifest rather than trusting audit strings."""
    source = audit["manifest"]
    manifest = OobBenchmarkManifest(
        schema_version=source["schema_version"],
        protocol=source["protocol"],
        result_family=source["result_family"],
        dataset_name=source["dataset_name"],
        dataset_content_hash=source["dataset_content_hash"],
        original_row_order_hash=source["original_row_order_hash"],
        methods=tuple(source["methods"]),
        alpha=source["alpha"],
        split_seed=source["split_seed"],
        fit_pool_row_ids=tuple(map(int, pool_ids)),
        score_row_ids=tuple(map(int, pool_ids)),
        test_row_ids=tuple(map(int, test_ids)),
        screen_train_row_ids=tuple(
            map(int, np.asarray(arrays["screen_train_row_ids"], dtype=np.int64))
        ),
        screen_validation_row_ids=tuple(
            map(int, np.asarray(arrays["screen_validation_row_ids"], dtype=np.int64))
        ),
        row_cap_policy=source["row_cap_policy"],
        row_cap=source["row_cap"],
        center_config=source["center_config"],
        center_config_hash=source["center_config_hash"],
        preprocessor_config=source["preprocessor_config"],
        preprocessor_config_hash=source["preprocessor_config_hash"],
        preprocessor_fit_row_hash=source["preprocessor_fit_row_hash"],
        b_ep=source["B_ep"],
        b_al=source["B_al"],
        center_aggregation_policy=source["center_aggregation_policy"],
        bootstrap_aggregation_policy=source["bootstrap_aggregation_policy"],
        gamma_policy_id=source["gamma_policy_id"],
        rank_policy_id=source["rank_policy_id"],
        rng_policy_id=source["rng_policy_id"],
        aleatoric_learner_policy_hash=source["aleatoric_learner_policy_hash"],
        metric_policy_id=source["metric_policy_id"],
        split_algorithm_version=source["split_algorithm_version"],
        code_version=source["code_version"],
        config_version=source["config_version"],
        strict_response_exclusion=source["strict_response_exclusion"],
        two_stage_oob=source["two_stage_oob"],
        claim_aligned=source["claim_aligned"],
        claim_exact_paper=source["claim_exact_paper"],
    )
    if manifest.manifest_hash != audit["manifest_hash"]:
        raise AssertionError("reconstructed source manifest hash differs from audit")
    return manifest


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_digest(records: list[dict[str, str]]) -> str:
    payload = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def resolve_artifact_jobs(root: Path) -> Path:
    """Accept either the jobs directory or its externalized parent."""
    direct = root / DATASETS[0] / f"seed_{SEEDS[0]}"
    if direct.is_dir():
        return root
    candidates = sorted(
        path / "jobs"
        for path in root.glob("extracted-*")
        if (path / "jobs").is_dir()
    )
    if len(candidates) != 1:
        raise ValueError(
            f"expected exactly one aligned-OOB jobs tree under {root}; "
            f"found {[str(path) for path in candidates]}"
        )
    return candidates[0]


def outer_rows(n_rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    pool, test = train_test_split(
        np.arange(n_rows, dtype=np.int64),
        test_size=0.2,
        random_state=seed,
        shuffle=True,
    )
    return np.asarray(pool), np.asarray(test)


def candidate_scale(name: str, arrays: Any) -> tuple[np.ndarray, np.ndarray]:
    lower_pool = np.asarray(arrays["aleatoric_pool_lower"], dtype=float)
    median_pool = np.asarray(arrays["aleatoric_pool_median"], dtype=float)
    upper_pool = np.asarray(arrays["aleatoric_pool_upper"], dtype=float)
    lower_test = np.asarray(arrays["aleatoric_test_lower"], dtype=float)
    median_test = np.asarray(arrays["aleatoric_test_median"], dtype=float)
    upper_test = np.asarray(arrays["aleatoric_test_upper"], dtype=float)

    half_pool = 0.5 * (upper_pool - lower_pool)
    half_test = 0.5 * (upper_test - lower_test)
    centered_pool = np.maximum(median_pool - lower_pool, upper_pool - median_pool)
    centered_test = np.maximum(median_test - lower_test, upper_test - median_test)
    edge_pool = np.maximum(np.abs(lower_pool), np.abs(upper_pool))
    edge_test = np.maximum(np.abs(lower_test), np.abs(upper_test))
    center_pool = np.asarray(arrays["center_pool_oob"], dtype=float)
    center_test = np.asarray(arrays["center_test"], dtype=float)
    ep_pool = np.maximum(
        center_pool - np.asarray(arrays["epistemic_lower_pool_oob"], dtype=float),
        np.asarray(arrays["epistemic_upper_pool_oob"], dtype=float) - center_pool,
    )
    ep_test = np.maximum(
        center_test - np.asarray(arrays["epistemic_lower_test"], dtype=float),
        np.asarray(arrays["epistemic_upper_test"], dtype=float) - center_test,
    )

    if name == "aleatoric_half_span":
        pair = half_pool, half_test
    elif name == "aleatoric_centered_max":
        pair = centered_pool, centered_test
    elif name == "aleatoric_absolute_edge":
        pair = edge_pool, edge_test
    elif name == "aleatoric_half_span_plus_epistemic_l2":
        pair = np.hypot(half_pool, ep_pool), np.hypot(half_test, ep_test)
    elif name == "aleatoric_half_span_plus_epistemic_max":
        pair = np.maximum(half_pool, ep_pool), np.maximum(half_test, ep_test)
    else:
        raise ValueError(f"unknown scale candidate: {name}")

    pool, test = (np.asarray(value, dtype=float) for value in pair)
    if np.any(pool < 0) or np.any(test < 0):
        raise ValueError(f"{name}: negative scale")
    if not np.isfinite(pool).all() or not np.isfinite(test).all():
        raise ValueError(f"{name}: nonfinite scale")
    return pool, test


def apply_floor(
    scale_pool: np.ndarray,
    scale_test: np.ndarray,
    absolute_oob_residual: np.ndarray,
    policy: str,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    if policy == "none":
        floor = 0.0
    elif policy == "mad05":
        positive = absolute_oob_residual[absolute_oob_residual > 0]
        floor = 0.0 if not len(positive) else 0.05 * float(np.median(positive))
    else:
        raise ValueError(f"unknown floor policy: {policy}")
    return (
        np.maximum(scale_pool, floor),
        np.maximum(scale_test, floor),
        floor,
        float(np.mean(scale_pool < floor)),
        float(np.mean(scale_test < floor)),
    )


def load_references(path: Path) -> dict[tuple[str, int, str], dict[str, float]]:
    frame = pd.read_csv(path).drop_duplicates(["dataset", "seed", "method"])
    wanted = {"additive_oob", "pcs_uq_oob", "clear_oob"}
    frame = frame[frame["method"].isin(wanted)]
    expected = len(DATASETS) * len(SEEDS) * len(wanted)
    if len(frame) != expected:
        raise ValueError(f"reference artifact has {len(frame)} rows, expected {expected}")
    output: dict[tuple[str, int, str], dict[str, float]] = {}
    for row in frame.itertuples(index=False):
        output[(row.dataset, int(row.seed), row.method)] = {
            "interval_score": float(row.interval_score),
            "mean_width": float(row.mean_width),
            "mean_width_scaled": float(row.mean_width_scaled),
            "coverage": float(row.coverage),
        }
    return output


def process_job(
    dataset: str,
    seed: int,
    *,
    artifact_root: Path,
    data_root: Path,
    references: dict[tuple[str, int, str], dict[str, float]],
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    job_dir = artifact_root / dataset / f"seed_{seed}"
    artifact = job_dir / "aligned_oob_arrays.npz"
    audit_path = job_dir / "aligned_oob_audit.json"
    X_path = data_root / dataset / "X.csv"
    y_path = data_root / dataset / "y.csv"
    if not all(path.is_file() for path in (artifact, audit_path, X_path, y_path)):
        raise FileNotFoundError(f"missing source for {dataset} seed {seed}")

    y = np.loadtxt(y_path, dtype=float).ravel()
    pool_ids, test_ids = outer_rows(len(y), seed)
    audit = json.loads(audit_path.read_text())
    if (
        audit.get("status") != "ok"
        or audit.get("dataset") != dataset
        or int(audit.get("seed", -1)) != seed
    ):
        raise AssertionError(f"{dataset} seed {seed}: invalid audit identity")
    rows: list[dict[str, Any]] = []
    with np.load(artifact, allow_pickle=False) as arrays:
        manifest = reconstruct_manifest(audit, arrays, pool_ids, test_ids)
        if manifest.dataset_name != dataset or manifest.split_seed != seed:
            raise AssertionError(
                f"{dataset} seed {seed}: manifest/path identity mismatch"
            )
        expected_hashes = {
            "fit_pool": hash_row_ids(pool_ids),
            "score": hash_row_ids(pool_ids),
            "test": hash_row_ids(test_ids),
        }
        stored_hashes = {
            "fit_pool": str(arrays["fit_pool_row_hash"].item()),
            "score": str(arrays["score_row_hash"].item()),
            "test": str(arrays["test_row_hash"].item()),
        }
        audit_hashes = {
            "fit_pool": str(audit["fit_pool_row_hash"]),
            "score": str(audit["score_row_hash"]),
            "test": str(audit["test_row_hash"]),
        }
        if not (
            stored_hashes == audit_hashes == expected_hashes
            and audit["manifest"]["row_hashes"]["fit_pool"]
            == expected_hashes["fit_pool"]
            and audit["manifest"]["row_hashes"]["score"]
            == expected_hashes["score"]
            and audit["manifest"]["row_hashes"]["test"]
            == expected_hashes["test"]
            and manifest.fit_pool_row_hash == expected_hashes["fit_pool"]
            and manifest.score_row_hash == expected_hashes["score"]
            and manifest.test_row_hash == expected_hashes["test"]
        ):
            raise AssertionError(f"{dataset} seed {seed}: source row-hash mismatch")
        if not np.array_equal(np.asarray(arrays["test_row_ids"], dtype=np.int64), test_ids):
            raise AssertionError(f"{dataset} seed {seed}: test row mismatch")
        center_pool = np.asarray(arrays["center_pool_oob"], dtype=float)
        center_test = np.asarray(arrays["center_test"], dtype=float)
        y_pool, y_test = y[pool_ids], y[test_ids]
        if not np.array_equal(np.asarray(arrays["y_test"], dtype=float), y_test):
            raise AssertionError(f"{dataset} seed {seed}: stored test targets differ")
        if len(center_pool) != len(pool_ids) or len(center_test) != len(test_ids):
            raise AssertionError(f"{dataset} seed {seed}: center/row count mismatch")
        absolute_residual = np.abs(y_pool - center_pool)
        test_hash = expected_hashes["test"]
        manifest_hash = manifest.manifest_hash
        center_hash = str(audit["component_hashes"]["center"])

        for candidate in SCALE_CANDIDATES:
            raw_pool, raw_test = candidate_scale(candidate, arrays)
            for floor_policy in FLOOR_POLICIES:
                scale_pool, scale_test, floor, bind_pool, bind_test = apply_floor(
                    raw_pool, raw_test, absolute_residual, floor_policy
                )
                policy = RegressionUQ(method="studentized", alpha=ALPHA_STRING)
                policy.calibrate_from_center(y_pool, center_pool, scale=scale_pool)
                intervals = policy.predict_from_center(center_test, scale=scale_test)
                metric_result = strict_paired_regression_metrics(
                    y_test,
                    intervals,
                    test_row_ids=test_ids,
                    alpha=ALPHA_STRING,
                    expected_test_row_hash=test_hash,
                    protocol=ProtocolId.ALIGNED_TWO_STAGE_OOB_V1,
                    method=MethodId.STUDENTIZED_SHARED_CENTER,
                    dataset=dataset,
                    seed=seed,
                    manifest_hash=manifest_hash,
                )
                metrics = {
                    "coverage": metric_result.marginal_coverage,
                    "mean_width": metric_result.mean_width,
                    "median_width": metric_result.median_width,
                    "mean_width_scaled": metric_result.mean_width_scaled,
                    "median_width_scaled": metric_result.median_width_scaled,
                    "two_sided_pinball_loss": metric_result.two_sided_pinball_loss,
                    "interval_score": metric_result.interval_score,
                    "response_range": metric_result.response_range,
                    "test_row_hash": metric_result.test_row_hash,
                    "manifest_hash": metric_result.manifest_hash,
                    "center_component_hash": center_hash,
                }
                additive = references[(dataset, seed, "additive_oob")]
                pcs = references[(dataset, seed, "pcs_uq_oob")]
                clear = references[(dataset, seed, "clear_oob")]
                rows.append(
                    {
                        "development_role": "artifact_only_candidate_screen",
                        "dataset": dataset,
                        "seed": seed,
                        "candidate": candidate,
                        "floor_policy": floor_policy,
                        "floor": floor,
                        "floor_bind_pool": bind_pool,
                        "floor_bind_test": bind_test,
                        "q": float(policy.gamma),
                        **metrics,
                        "score_ratio_to_additive": metrics["interval_score"]
                        / additive["interval_score"],
                        "width_ratio_to_additive": metrics["mean_width"]
                        / additive["mean_width"],
                        "coverage_delta_to_additive": metrics["coverage"]
                        - additive["coverage"],
                        "score_ratio_to_pcs": metrics["interval_score"]
                        / pcs["interval_score"],
                        "score_ratio_to_clear": metrics["interval_score"]
                        / clear["interval_score"],
                        "additive_interval_score": additive["interval_score"],
                        "additive_mean_width_scaled": additive["mean_width_scaled"],
                    }
                )

    sources = [
        {"path": str(path), "sha256": sha256_file(path)}
        for path in (artifact, audit_path, y_path)
    ]
    return rows, sources


def summarize(rows: pd.DataFrame) -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    roles = {
        "development_777_781": set(range(777, 782)),
        "heldout_replication_782_786": set(range(782, 787)),
        "all_777_786": set(SEEDS),
    }
    for role, seeds in roles.items():
        subset = rows[rows["seed"].isin(seeds)].copy()
        for (candidate, floor), group in subset.groupby(
            ["candidate", "floor_policy"], sort=True
        ):
            dataset_means = group.groupby("dataset", sort=True).mean(numeric_only=True)
            pieces.append(
                pd.DataFrame(
                    [
                        {
                            "selection_role": role,
                            "candidate": candidate,
                            "floor_policy": floor,
                            "jobs": len(group),
                            "datasets": group["dataset"].nunique(),
                            "mean_coverage": group["coverage"].mean(),
                            "mean_dataset_score_ratio_to_additive": dataset_means[
                                "score_ratio_to_additive"
                            ].mean(),
                            "mean_dataset_width_ratio_to_additive": dataset_means[
                                "width_ratio_to_additive"
                            ].mean(),
                            "ratio_macro_scaled_width_to_additive": group[
                                "mean_width_scaled"
                            ].mean()
                            / group["additive_mean_width_scaled"].mean(),
                            "mean_coverage_delta_to_additive": group[
                                "coverage_delta_to_additive"
                            ].mean(),
                            "score_wins_vs_additive": int(
                                (group["score_ratio_to_additive"] < 1).sum()
                            ),
                            "mean_dataset_score_ratio_to_pcs": dataset_means[
                                "score_ratio_to_pcs"
                            ].mean(),
                            "mean_dataset_score_ratio_to_clear": dataset_means[
                                "score_ratio_to_clear"
                            ].mean(),
                            "median_q": group["q"].median(),
                            "q05": group["q"].quantile(0.05),
                            "q95": group["q"].quantile(0.95),
                            "mean_floor_bind_pool": group["floor_bind_pool"].mean(),
                        }
                    ]
                )
            )
    return pd.concat(pieces, ignore_index=True).sort_values(
        ["selection_role", "mean_dataset_score_ratio_to_additive", "candidate", "floor_policy"]
    )


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(".tmp.csv")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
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
        "--output-dir", type=Path, default=HERE / "results/artifact-oob-screen"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.artifact_root = resolve_artifact_jobs(args.artifact_root)
    references = load_references(args.reference_rows)
    all_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    sources: list[dict[str, str]] = []
    for dataset in DATASETS:
        for seed in SEEDS:
            try:
                rows, used = process_job(
                    dataset,
                    seed,
                    artifact_root=args.artifact_root,
                    data_root=args.data_root,
                    references=references,
                )
                all_rows.extend(rows)
                sources.extend(used)
            except Exception as exc:
                failures.append(
                    {
                        "dataset": dataset,
                        "seed": seed,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )

    expected = len(DATASETS) * len(SEEDS) * len(SCALE_CANDIDATES) * len(FLOOR_POLICIES)
    if failures or len(all_rows) != expected:
        raise RuntimeError(
            f"artifact screen failed closed: rows={len(all_rows)}/{expected}, "
            f"failures={len(failures)}; first={failures[:1]}"
        )
    rows = pd.DataFrame(all_rows).sort_values(
        ["dataset", "seed", "candidate", "floor_policy"]
    )
    summary = summarize(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(rows, args.output_dir / "candidate_rows.csv")
    atomic_csv(summary, args.output_dir / "summary.csv")
    atomic_csv(pd.DataFrame(failures, columns=["dataset", "seed", "error_type", "error"]), args.output_dir / "failures.csv")
    audit = {
        "status": "ok",
        "development_role": "artifact_only_candidate_screen",
        "rows": len(rows),
        "jobs": len(DATASETS) * len(SEEDS),
        "candidates": list(SCALE_CANDIDATES),
        "floor_policies": list(FLOOR_POLICIES),
        "source_records": len(sources),
        "source_digest": source_digest(sorted(sources, key=lambda item: item["path"])),
        "analyzer_sha256": sha256_file(Path(__file__)),
        "reference_rows": str(args.reference_rows),
        "reference_rows_sha256": sha256_file(args.reference_rows),
        "claims": {
            "model_fitting": False,
            "shared_literal_center": True,
            "protocol": ProtocolId.ALIGNED_TWO_STAGE_OOB_V1.value,
            "strict_response_exclusion": False,
            "selection_seeds": "777-781",
            "heldout_replication_seeds": "782-786",
        },
    }
    temporary = args.output_dir / "audit.tmp.json"
    temporary.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output_dir / "audit.json")
    print(
        f"COMPLETE rows={len(rows)} failures=0 output={args.output_dir} "
        f"source_digest={audit['source_digest']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
