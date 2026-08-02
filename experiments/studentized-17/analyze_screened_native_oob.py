#!/usr/bin/env python3
"""Aggregate and independently verify screened native-forest OOB jobs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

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


screened = load_local_module(
    "studentized17_screened_native_aggregate_method",
    HERE / "run_screened_native_oob.py",
)
runner = screened.runner
analysis = screened.analysis

BOOTSTRAP_SCHEMA = "screened_native_fixed_dataset_bootstrap_v1"
BOOTSTRAP_SEED = 20260715
BOOTSTRAP_RESAMPLES = 100_000
BOOTSTRAP_QUANTILES = (0.025, 0.5, 0.975)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fixed_native_dataset_bootstrap(by_dataset: pd.DataFrame) -> dict:
    """Deterministic bootstrap over seed-averaged datasets, not jobs."""
    ordered = by_dataset.sort_values("dataset").reset_index(drop=True)
    datasets = ordered["dataset"].astype(str).tolist()
    if len(datasets) != len(set(datasets)) or not datasets:
        raise ValueError("bootstrap requires unique nonempty dataset rows")
    metric_columns = {
        "score_ratio_to_fixed_native": "score_ratio_to_fixed_native",
        "coverage_delta_to_fixed_native": "coverage_delta_to_fixed_native",
        "width_ratio_to_fixed_native": "width_ratio_to_fixed_native",
    }
    values = {
        name: ordered[column].to_numpy(dtype=float)
        for name, column in metric_columns.items()
    }
    if not all(np.isfinite(vector).all() for vector in values.values()):
        raise ValueError("bootstrap input contains nonfinite values")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(
        0,
        len(datasets),
        size=(BOOTSTRAP_RESAMPLES, len(datasets)),
        dtype=np.int64,
    )
    index_bytes = indices.astype("<i8", copy=False).tobytes(order="C")
    metrics: dict[str, dict] = {}
    for name, vector in values.items():
        draws = vector[indices].mean(axis=1)
        quantiles = np.quantile(draws, BOOTSTRAP_QUANTILES)
        metrics[name] = {
            "observed_mean": float(vector.mean()),
            "input_by_dataset": {
                dataset: float(value)
                for dataset, value in zip(datasets, vector, strict=True)
            },
            "quantiles": {
                str(probability): float(value)
                for probability, value in zip(
                    BOOTSTRAP_QUANTILES, quantiles, strict=True
                )
            },
        }
    return {
        "schema": BOOTSTRAP_SCHEMA,
        "seed": BOOTSTRAP_SEED,
        "resamples": BOOTSTRAP_RESAMPLES,
        "resampling_unit": "dataset_after_mean_over_seeds",
        "statistic": "arithmetic_mean_across_resampled_datasets",
        "rng": "numpy.random.default_rng/PCG64",
        "numpy_version": np.__version__,
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "dataset_order": datasets,
        "resample_index_dtype": "little_endian_int64",
        "resample_index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "metrics": metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-datasets", nargs="+", required=True)
    parser.add_argument("--expected-seeds", type=int, nargs="+", required=True)
    parser.add_argument(
        "--reference-rows", type=Path, default=screened.DEFAULT_REFERENCE_ROWS
    )
    parser.add_argument(
        "--fixed-native-rows",
        type=Path,
        default=HERE / "results/native-rf-oob-full-777-786/candidate_rows.csv",
    )
    parser.add_argument(
        "--data-root", type=Path, default=screened.native.DEFAULT_DATA_ROOT
    )
    return parser.parse_args()


def load_fixed_native(path: Path, expected_pairs: set[tuple[str, int]]) -> dict:
    frame = pd.read_csv(path)
    result = {}
    for row in frame.to_dict("records"):
        key = (str(row["dataset"]), int(row["seed"]))
        if key not in expected_pairs:
            continue
        if key in result:
            raise ValueError(f"duplicate fixed-native row {key}")
        result[key] = row
    if set(result) != expected_pairs:
        raise ValueError("fixed-native dataset/seed registry mismatch")
    return result


def main() -> int:
    args = parse_args()
    expected_pairs = {
        (dataset, seed)
        for dataset in args.expected_datasets
        for seed in args.expected_seeds
    }
    files = sorted(args.input_root.rglob("rows.csv"))
    if len(files) != len(expected_pairs):
        raise ValueError(f"found {len(files)} jobs, expected {len(expected_pairs)}")
    references = analysis.load_references(args.reference_rows)
    all_reference_rows: dict[tuple[str, int, str], dict] = {}
    for reference_row in pd.read_csv(args.reference_rows).to_dict("records"):
        reference_key = (
            str(reference_row["dataset"]),
            int(reference_row["seed"]),
            str(reference_row["method"]),
        )
        if reference_key in all_reference_rows:
            raise ValueError(f"duplicate reference row {reference_key}")
        all_reference_rows[reference_key] = reference_row
    fixed_native = load_fixed_native(args.fixed_native_rows, expected_pairs)
    rows: list[pd.Series] = []
    screening_rows: list[dict] = []
    sources: list[dict[str, str]] = []
    current_dataset_hashes: dict[str, str] = {}
    observed_pairs: set[tuple[str, int]] = set()
    expected_candidate_names = tuple(screened.build_scale_candidates(100))

    for rows_path in files:
        dataset = rows_path.parent.parent.name
        seed = int(rows_path.parent.name.removeprefix("seed_"))
        pair = (dataset, seed)
        if pair in observed_pairs:
            raise ValueError(f"duplicate job path {pair}")
        observed_pairs.add(pair)
        audit_path = rows_path.with_name("audit.json")
        arrays_path = rows_path.with_name("components.npz")
        if not audit_path.is_file() or not arrays_path.is_file():
            raise FileNotFoundError(f"{pair}: incomplete job")
        frame = pd.read_csv(rows_path)
        audit = json.loads(audit_path.read_text())
        if len(frame) != 1:
            raise ValueError(f"{pair}: expected one method row")
        row = frame.iloc[0].copy()

        if dataset not in current_dataset_hashes:
            X_current, y_current, features_current = screened.native.runner.load_dataset(
                dataset, args.data_root
            )
            current_dataset_hashes[dataset] = screened.native.dataset_content_hash(
                X=X_current,
                y=y_current,
                features=features_current,
            )
        if current_dataset_hashes[dataset] != str(
            audit["job_identity"]["dataset_content_hash"]
        ):
            raise AssertionError(f"{pair}: audit dataset-content hash differs")
        for source_role in ("arrays", "audit"):
            current_source = Path(audit[f"source_{source_role}"])
            expected_source_hash = audit[f"source_{source_role}_sha256"]
            if sha256_file(current_source) != expected_source_hash:
                raise AssertionError(
                    f"{pair}: current aligned source {source_role} hash differs"
                )
            sources.append(
                {"path": str(current_source), "sha256": expected_source_hash}
            )

        identity_hash = str(audit.get("job_identity_hash"))
        if (
            audit.get("status") != "ok"
            or audit.get("dataset") != dataset
            or int(audit.get("seed", -1)) != seed
            or audit.get("claims", {}).get("uncapped") is not True
            or audit.get("claims", {}).get("scale_learner_screening") is not True
            or audit.get("claims", {}).get("screen_uses_outer_test") is not False
            or audit.get("claims", {}).get("strict_response_exclusion") is not False
            or audit.get("job_identity", {}).get("row_cap") is not None
            or runner.canonical_hash(audit["job_identity"]) != identity_hash
            or str(row["dataset"]) != dataset
            or int(row["seed"]) != seed
            or str(row["protocol"]) != screened.PROTOCOL
            or str(row["candidate"]) != screened.CANDIDATE
            or str(row["job_identity_hash"]) != identity_hash
        ):
            raise AssertionError(f"{pair}: audit/path/row identity mismatch")

        with np.load(arrays_path, allow_pickle=False) as arrays:
            if str(arrays["job_identity_hash"].item()) != identity_hash:
                raise AssertionError(f"{pair}: NPZ identity mismatch")
            pool_ids = np.asarray(arrays["pool_row_ids"], dtype=np.int64)
            test_ids = np.asarray(arrays["test_row_ids"], dtype=np.int64)
            screen_train_ids = np.asarray(arrays["screen_train_row_ids"], dtype=np.int64)
            screen_validation_ids = np.asarray(
                arrays["screen_validation_row_ids"], dtype=np.int64
            )
            candidate_names = tuple(map(str, arrays["screen_candidate_names"]))
            validation_positions = np.asarray(
                arrays["screen_validation_positions"], dtype=np.int64
            )
            validation_target = np.asarray(
                arrays["screen_validation_target"], dtype=float
            )
            screening_predictions = np.asarray(
                arrays["screen_validation_predictions"], dtype=float
            )
            screening_scores = np.asarray(arrays["screen_scores"], dtype=float)
            selected_scale = str(arrays["selected_scale"].item())
            y_test = np.asarray(arrays["y_test"], dtype=float)
            intervals = np.asarray(arrays["intervals"], dtype=float)
            residual = np.asarray(arrays["residual_target"], dtype=float)
            center_test = np.asarray(arrays["center_test"], dtype=float)
            raw_scale_pool = np.asarray(arrays["raw_scale_pool_oob"], dtype=float)
            raw_scale_test = np.asarray(arrays["raw_scale_test"], dtype=float)
            scale_pool = np.asarray(arrays["scale_pool_oob"], dtype=float)
            scale_test = np.asarray(arrays["scale_test"], dtype=float)
            counts = np.asarray(arrays["scale_oob_tree_counts"], dtype=np.int64)

        if candidate_names != expected_candidate_names:
            raise AssertionError(f"{pair}: screened candidate registry mismatch")
        if (
            set(map(int, screen_train_ids)) & set(map(int, screen_validation_ids))
            or set(map(int, screen_train_ids))
            | set(map(int, screen_validation_ids))
            != set(map(int, pool_ids))
            or set(map(int, test_ids)) & set(map(int, pool_ids))
            or hash_row_ids(screen_train_ids)
            != audit["job_identity"]["screen_train_row_hash"]
            or hash_row_ids(screen_validation_ids)
            != audit["job_identity"]["screen_validation_row_hash"]
            or not np.array_equal(validation_target, residual[validation_positions])
        ):
            raise AssertionError(f"{pair}: screening row contract mismatch")
        if screening_predictions.shape != (len(candidate_names), len(validation_target)):
            raise AssertionError(f"{pair}: screening prediction shape mismatch")

        records = audit["screening"]["records"]
        if len(records) != len(candidate_names):
            raise AssertionError(f"{pair}: screening record count mismatch")
        successful: list[tuple[float, int, str]] = []
        for order, name in enumerate(candidate_names):
            record = records[order]
            if record["candidate"] != name or int(record["candidate_order"]) != order:
                raise AssertionError(f"{pair}: screening record order mismatch")
            finite = bool(np.isfinite(screening_scores[order]))
            if finite:
                expected_score = float(
                    np.sqrt(
                        np.mean(
                            np.square(
                                validation_target - screening_predictions[order]
                            )
                        )
                    )
                )
                if (
                    record["status"] != "ok"
                    or not np.isclose(
                        screening_scores[order], expected_score, rtol=1e-14, atol=1e-14
                    )
                    or not np.isclose(
                        float(record["score"]), expected_score, rtol=1e-14, atol=1e-14
                    )
                ):
                    raise AssertionError(f"{pair}: screening RMSE differs for {name}")
                successful.append((expected_score, order, name))
            elif record["status"] != "error":
                raise AssertionError(f"{pair}: failed candidate status mismatch")
            screening_rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "candidate": name,
                    "candidate_order": order,
                    "status": record["status"],
                    "screen_rmse": screening_scores[order],
                    "selected": name == selected_scale,
                }
            )
        if not successful:
            raise AssertionError(f"{pair}: no successful screening candidate")
        expected_selected = min(successful)[2]
        if (
            selected_scale != expected_selected
            or str(row["selected_scale"]) != expected_selected
            or audit["screening"]["selected_candidate"] != expected_selected
        ):
            raise AssertionError(f"{pair}: selected candidate is not RMSE minimizer")

        screen_hash = runner.array_hash(
            ("candidate_names", np.asarray(candidate_names, dtype="U")),
            ("screen_validation_row_ids", screen_validation_ids),
            ("screen_validation_target", validation_target),
            ("screen_validation_predictions", screening_predictions),
            ("screen_scores", screening_scores),
        )
        scale_hash = runner.array_hash(
            ("selected_candidate", np.asarray(selected_scale)),
            ("residual_target", residual),
            ("raw_scale_pool", raw_scale_pool),
            ("raw_scale_test", raw_scale_test),
            ("oob_counts", counts),
            ("scale_pool", scale_pool),
            ("scale_test", scale_test),
        )
        if (
            screen_hash != str(row["screen_component_hash"])
            or screen_hash != str(audit["component_hashes"]["screen"])
            or scale_hash != str(row["scale_component_hash"])
            or scale_hash != str(audit["component_hashes"]["scale"])
        ):
            raise AssertionError(f"{pair}: screen/scale component hash mismatch")
        expected_intervals = np.column_stack(
            [
                center_test - float(row["q"]) * scale_test,
                center_test + float(row["q"]) * scale_test,
            ]
        )
        np.testing.assert_allclose(intervals, expected_intervals, rtol=1e-12, atol=1e-10)
        if (
            len(residual) != len(scale_pool)
            or np.any(scale_pool <= 0)
            or np.any(scale_test <= 0)
            or np.any(counts <= 0)
            or not np.isfinite(scale_pool).all()
            or not np.isfinite(scale_test).all()
            or float(row["floor"]) != 0.0
        ):
            raise AssertionError(f"{pair}: invalid scale arrays")

        metric = strict_paired_regression_metrics(
            y_test,
            intervals,
            test_row_ids=test_ids,
            alpha="0.1",
            expected_test_row_hash=str(row["test_row_hash"]),
            protocol=ProtocolId.ALIGNED_TWO_STAGE_OOB_V1,
            method=MethodId.STUDENTIZED_SHARED_CENTER,
            dataset=dataset,
            seed=seed,
            manifest_hash=str(row["manifest_hash"]),
        )
        checks = {
            "coverage": metric.marginal_coverage,
            "mean_width": metric.mean_width,
            "median_width": metric.median_width,
            "mean_width_scaled": metric.mean_width_scaled,
            "median_width_scaled": metric.median_width_scaled,
            "two_sided_pinball_loss": metric.two_sided_pinball_loss,
            "interval_score": metric.interval_score,
            "response_range": metric.response_range,
        }
        for field, value in checks.items():
            if not np.isclose(float(row[field]), value, rtol=1e-14, atol=1e-14):
                raise AssertionError(f"{pair}: stored {field} differs")
        for method, field in (
            ("additive_oob", "score_ratio_to_additive"),
            ("pcs_uq_oob", "score_ratio_to_pcs"),
            ("clear_oob", "score_ratio_to_clear"),
        ):
            expected = metric.interval_score / references[(dataset, seed, method)][
                "interval_score"
            ]
            if not np.isclose(float(row[field]), expected, rtol=1e-14, atol=1e-14):
                raise AssertionError(f"{pair}: stored {field} differs")
        row["score_ratio_to_pcs_plus"] = metric.interval_score / all_reference_rows[
            (dataset, seed, "pcs_uq_plus_oob")
        ]["interval_score"]
        row["score_ratio_to_clear_plus"] = metric.interval_score / all_reference_rows[
            (dataset, seed, "clear_plus_oob")
        ]["interval_score"]
        fixed = fixed_native[pair]
        if (
            str(fixed["manifest_hash"]) != str(row["manifest_hash"])
            or str(fixed["test_row_hash"]) != str(row["test_row_hash"])
        ):
            raise AssertionError(f"{pair}: fixed-native pairing mismatch")
        row["score_ratio_to_fixed_native"] = metric.interval_score / float(
            fixed["interval_score"]
        )
        row["width_ratio_to_fixed_native"] = metric.mean_width / float(
            fixed["mean_width"]
        )
        row["coverage_delta_to_fixed_native"] = metric.marginal_coverage - float(
            fixed["coverage"]
        )
        row["scale_residual_pearson"] = float(np.corrcoef(residual, scale_pool)[0, 1])
        absolute_test_residual = np.abs(y_test - center_test)
        row["test_scale_residual_pearson"] = float(
            np.corrcoef(absolute_test_residual, scale_test)[0, 1]
        )
        row["test_scale_residual_spearman"] = float(
            np.corrcoef(
                pd.Series(absolute_test_residual).rank(method="average"),
                pd.Series(scale_test).rank(method="average"),
            )[0, 1]
        )
        row["scale_q90_q10"] = float(
            np.quantile(scale_pool, 0.9) / np.quantile(scale_pool, 0.1)
        )
        rows.append(row)
        for source in (rows_path, audit_path, arrays_path):
            sources.append({"path": str(source), "sha256": sha256_file(source)})

    if observed_pairs != expected_pairs:
        raise ValueError("screened job registry mismatch")
    result = pd.DataFrame(rows).sort_values(["dataset", "seed"]).reset_index(drop=True)
    finite_fields = [
        "coverage",
        "mean_width_scaled",
        "interval_score",
        "score_ratio_to_additive",
        "score_ratio_to_pcs",
        "score_ratio_to_clear",
        "score_ratio_to_pcs_plus",
        "score_ratio_to_clear_plus",
        "score_ratio_to_fixed_native",
        "q",
        "scale_residual_pearson",
        "test_scale_residual_pearson",
        "test_scale_residual_spearman",
        "scale_q90_q10",
    ]
    if not np.isfinite(result[finite_fields].to_numpy(dtype=float)).all():
        raise ValueError("nonfinite checked metrics")
    by_dataset = pd.DataFrame(
        result.groupby("dataset", sort=True, as_index=False).mean(numeric_only=True)
    )
    screening_frame = pd.DataFrame(screening_rows).sort_values(
        ["dataset", "seed", "candidate_order"]
    )
    selection = (
        result.groupby("selected_scale", sort=True)
        .agg(jobs=("selected_scale", "size"), datasets=("dataset", "nunique"))
        .reset_index()
    )
    summary = pd.DataFrame(
        [
            {
                "protocol": screened.PROTOCOL,
                "jobs": len(result),
                "datasets": result["dataset"].nunique(),
                "seeds": result["seed"].nunique(),
                "mean_coverage": result["coverage"].mean(),
                "macro_normalized_interval_score": (
                    result["interval_score"] / result["response_range"]
                ).groupby(result["dataset"]).mean().mean(),
                "macro_mean_width_scaled": by_dataset["mean_width_scaled"].mean(),
                "mean_dataset_score_ratio_to_additive": by_dataset[
                    "score_ratio_to_additive"
                ].mean(),
                "mean_dataset_score_ratio_to_pcs": by_dataset[
                    "score_ratio_to_pcs"
                ].mean(),
                "mean_dataset_score_ratio_to_clear": by_dataset[
                    "score_ratio_to_clear"
                ].mean(),
                "mean_dataset_score_ratio_to_pcs_plus": by_dataset[
                    "score_ratio_to_pcs_plus"
                ].mean(),
                "mean_dataset_score_ratio_to_clear_plus": by_dataset[
                    "score_ratio_to_clear_plus"
                ].mean(),
                "mean_dataset_score_ratio_to_fixed_native": by_dataset[
                    "score_ratio_to_fixed_native"
                ].mean(),
                "score_wins_vs_additive": int(
                    (result["score_ratio_to_additive"] < 1).sum()
                ),
                "score_wins_vs_pcs": int((result["score_ratio_to_pcs"] < 1).sum()),
                "score_wins_vs_clear": int(
                    (result["score_ratio_to_clear"] < 1).sum()
                ),
                "score_wins_vs_pcs_plus": int(
                    (result["score_ratio_to_pcs_plus"] < 1).sum()
                ),
                "score_wins_vs_clear_plus": int(
                    (result["score_ratio_to_clear_plus"] < 1).sum()
                ),
                "score_wins_vs_fixed_native": int(
                    (result["score_ratio_to_fixed_native"] < 1).sum()
                ),
                "mean_dataset_width_ratio_to_fixed_native": by_dataset[
                    "width_ratio_to_fixed_native"
                ].mean(),
                "mean_coverage_delta_to_fixed_native": result[
                    "coverage_delta_to_fixed_native"
                ].mean(),
                "mean_scale_residual_pearson": result[
                    "scale_residual_pearson"
                ].mean(),
                "mean_test_scale_residual_spearman": result[
                    "test_scale_residual_spearman"
                ].mean(),
                "positive_test_scale_residual_spearman_jobs": int(
                    (result["test_scale_residual_spearman"] > 0).sum()
                ),
                "median_scale_q90_q10": result["scale_q90_q10"].median(),
                "median_q": result["q"].median(),
                "minimum_oob_tree_count": int(
                    result["minimum_scale_oob_trees"].min()
                ),
                "screen_candidates": len(expected_candidate_names),
                "selected_families": result["selected_scale"].nunique(),
                "total_fit_seconds": result["fit_seconds"].sum(),
            }
        ]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output_dir / "candidate_rows.csv", index=False)
    by_dataset.to_csv(args.output_dir / "by_dataset.csv", index=False)
    screening_frame.to_csv(args.output_dir / "screening_rows.csv", index=False)
    selection.to_csv(args.output_dir / "selection_frequencies.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    bootstrap = fixed_native_dataset_bootstrap(by_dataset)
    bootstrap_path = args.output_dir / "fixed_native_dataset_bootstrap.json"
    bootstrap_path.write_text(json.dumps(bootstrap, indent=2, sort_keys=True) + "\n")
    source_digest = hashlib.sha256(
        json.dumps(
            sorted(sources, key=lambda item: item["path"]),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    audit = {
        "status": "ok",
        "protocol": screened.PROTOCOL,
        "expected_datasets": args.expected_datasets,
        "expected_seeds": args.expected_seeds,
        "jobs": len(result),
        "source_digest": source_digest,
        "analyzer_sha256": sha256_file(Path(__file__)),
        "fixed_native_rows_sha256": sha256_file(args.fixed_native_rows),
        "reference_rows_sha256": sha256_file(args.reference_rows),
        "bootstrap_sha256": sha256_file(bootstrap_path),
        "bootstrap_schema": BOOTSTRAP_SCHEMA,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "data_root": str(args.data_root),
        "current_dataset_hashes": current_dataset_hashes,
    }
    (args.output_dir / "audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )
    print(
        f"COMPLETE jobs={len(result)} datasets={result.dataset.nunique()} "
        f"source_digest={source_digest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
