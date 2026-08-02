#!/usr/bin/env python3
"""Aggregate and independently verify native-RF OOB studentized jobs."""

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


runner = load_local_module("studentized17_native_aggregate_runner", HERE / "run.py")
native = load_local_module(
    "studentized17_native_aggregate_method", HERE / "run_native_rf_oob.py"
)
analysis = load_local_module(
    "studentized17_native_aggregate_artifacts",
    HERE / "analyze_existing_oob_artifacts.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-datasets", nargs="+", required=True)
    parser.add_argument("--expected-seeds", type=int, nargs="+", required=True)
    parser.add_argument(
        "--reference-rows",
        type=Path,
        default=ROOT / "experiments/aligned-oob-17/results/aggregate/combined_rows.csv",
    )
    return parser.parse_args()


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
    rows: list[pd.Series] = []
    sources: list[dict[str, str]] = []
    observed_pairs: set[tuple[str, int]] = set()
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
        identity_hash = str(audit.get("job_identity_hash"))
        if (
            audit.get("status") != "ok"
            or audit.get("dataset") != dataset
            or int(audit.get("seed", -1)) != seed
            or audit.get("claims", {}).get("uncapped") is not True
            or audit.get("claims", {}).get("strict_response_exclusion") is not False
            or audit.get("job_identity", {}).get("row_cap") is not None
            or runner.canonical_hash(audit["job_identity"]) != identity_hash
            or str(row["dataset"]) != dataset
            or int(row["seed"]) != seed
            or str(row["protocol"]) != native.PROTOCOL
            or str(row["candidate"]) != native.CANDIDATE
            or str(row["job_identity_hash"]) != identity_hash
        ):
            raise AssertionError(f"{pair}: audit/path/row identity mismatch")
        with np.load(arrays_path, allow_pickle=False) as arrays:
            if str(arrays["job_identity_hash"].item()) != identity_hash:
                raise AssertionError(f"{pair}: NPZ identity mismatch")
            test_ids = np.asarray(arrays["test_row_ids"], dtype=np.int64)
            y_test = np.asarray(arrays["y_test"], dtype=float)
            intervals = np.asarray(arrays["intervals"], dtype=float)
            residual = np.asarray(arrays["residual_target"], dtype=float)
            center_test = np.asarray(arrays["center_test"], dtype=float)
            raw_scale_pool = np.asarray(arrays["raw_scale_pool_oob"], dtype=float)
            raw_scale_test = np.asarray(arrays["raw_scale_test"], dtype=float)
            scale_pool = np.asarray(arrays["scale_pool_oob"], dtype=float)
            scale_test = np.asarray(arrays["scale_test"], dtype=float)
            counts = np.asarray(arrays["scale_oob_tree_counts"], dtype=np.int64)
        scale_hash = runner.array_hash(
            ("residual_target", residual),
            ("raw_scale_pool", raw_scale_pool),
            ("raw_scale_test", raw_scale_test),
            ("oob_counts", counts),
            ("scale_pool", scale_pool),
            ("scale_test", scale_test),
        )
        if (
            scale_hash != str(row["scale_component_hash"])
            or scale_hash != str(audit["component_hashes"]["scale"])
        ):
            raise AssertionError(f"{pair}: scale component hash mismatch")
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
        raise ValueError(
            f"registry mismatch: missing={sorted(expected_pairs-observed_pairs)}, "
            f"extra={sorted(observed_pairs-expected_pairs)}"
        )
    frame = pd.DataFrame(rows).sort_values(["dataset", "seed"]).reset_index(drop=True)
    finite = [
        "coverage",
        "mean_width_scaled",
        "interval_score",
        "score_ratio_to_additive",
        "score_ratio_to_pcs",
        "score_ratio_to_clear",
        "q",
        "scale_residual_pearson",
        "test_scale_residual_pearson",
        "test_scale_residual_spearman",
        "scale_q90_q10",
    ]
    if not np.isfinite(frame[finite].to_numpy(dtype=float)).all():
        raise ValueError("nonfinite checked metrics")
    by_dataset = frame.groupby(
        "dataset", sort=True, as_index=False
    ).mean(numeric_only=True)
    summary = pd.DataFrame(
        [
            {
                "protocol": native.PROTOCOL,
                "jobs": len(frame),
                "datasets": frame["dataset"].nunique(),
                "seeds": frame["seed"].nunique(),
                "mean_coverage": frame["coverage"].mean(),
                "macro_normalized_interval_score": (
                    frame["interval_score"] / frame["response_range"]
                ).groupby(frame["dataset"]).mean().mean(),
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
                "score_wins_vs_additive": int(
                    (frame["score_ratio_to_additive"] < 1).sum()
                ),
                "score_wins_vs_pcs": int((frame["score_ratio_to_pcs"] < 1).sum()),
                "score_wins_vs_clear": int(
                    (frame["score_ratio_to_clear"] < 1).sum()
                ),
                "mean_scale_residual_pearson": frame[
                    "scale_residual_pearson"
                ].mean(),
                "all_positive_scale_residual_correlations": bool(
                    (frame["scale_residual_pearson"] > 0).all()
                ),
                "mean_test_scale_residual_pearson": frame[
                    "test_scale_residual_pearson"
                ].mean(),
                "mean_test_scale_residual_spearman": frame[
                    "test_scale_residual_spearman"
                ].mean(),
                "positive_test_scale_residual_spearman_jobs": int(
                    (frame["test_scale_residual_spearman"] > 0).sum()
                ),
                "median_scale_q90_q10": frame["scale_q90_q10"].median(),
                "mean_q": frame["q"].mean(),
                "median_q": frame["q"].median(),
                "minimum_oob_tree_count": int(
                    frame["minimum_scale_oob_trees"].min()
                ),
                "total_fit_seconds": frame["fit_seconds"].sum(),
            }
        ]
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "candidate_rows.csv", index=False)
    by_dataset.to_csv(args.output_dir / "by_dataset.csv", index=False)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    source_digest = hashlib.sha256(
        json.dumps(
            sorted(sources, key=lambda item: item["path"]),
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    audit = {
        "status": "ok",
        "protocol": native.PROTOCOL,
        "expected_datasets": args.expected_datasets,
        "expected_seeds": args.expected_seeds,
        "jobs": len(frame),
        "source_digest": source_digest,
        "analyzer_sha256": sha256_file(Path(__file__)),
    }
    (args.output_dir / "audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )
    print(
        f"COMPLETE jobs={len(frame)} datasets={frame.dataset.nunique()} "
        f"source_digest={source_digest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
