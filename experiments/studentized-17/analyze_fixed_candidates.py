#!/usr/bin/env python3
"""Aggregate fixed studentized candidate rows with paired-additive checks."""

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
SPEC = importlib.util.spec_from_file_location(
    "studentized17_runner_for_fixed_analysis", HERE / "run.py"
)
if SPEC is None or SPEC.loader is None:
    raise ImportError(HERE / "run.py")
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)

REQUIRED_FINITE = (
    "coverage",
    "mean_width",
    "mean_width_scaled",
    "halved_two_sided_pinball",
    "interval_score",
    "response_range",
    "q",
    "center_fit_seconds",
    "scale_fit_seconds",
    "fit_seconds",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_digest(records: list[dict[str, str]]) -> str:
    payload = json.dumps(records, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(".tmp.csv")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def load_and_validate(
    input_roots: list[Path],
    expected_datasets: int,
    expected_seeds: list[int],
    expected_candidates: list[str],
) -> tuple[pd.DataFrame, list[dict[str, str]]]:
    files = sorted(path for root in input_roots for path in root.rglob("rows.csv"))
    registry = set(runner.DATASETS)
    if expected_datasets != len(registry):
        raise ValueError(
            f"expected-datasets={expected_datasets} differs from registry size {len(registry)}"
        )
    expected_pairs = {(dataset, seed) for dataset in registry for seed in expected_seeds}
    expected_jobs = len(expected_pairs)
    if len(files) != expected_jobs:
        raise ValueError(f"found {len(files)} job files, expected {expected_jobs}")
    frames: list[pd.DataFrame] = []
    sources: list[dict[str, str]] = []
    observed_pairs: set[tuple[str, int]] = set()
    for path in files:
        dataset = path.parent.parent.name
        if not path.parent.name.startswith("seed_"):
            raise ValueError(f"{path}: invalid seed directory")
        seed = int(path.parent.name.removeprefix("seed_"))
        pair = (dataset, seed)
        if pair in observed_pairs:
            raise ValueError(f"duplicate job path for {pair}")
        observed_pairs.add(pair)
        frame = pd.read_csv(path)
        audit_path = path.with_name("audit.json")
        components_path = path.with_name("components.npz")
        if not audit_path.is_file() or not components_path.is_file():
            raise FileNotFoundError(f"{path}: missing audit or components")
        audit = json.loads(audit_path.read_text())
        audit_hash = str(audit.get("job_identity_hash"))
        if (
            audit.get("status") != "ok"
            or audit.get("dataset") != dataset
            or int(audit.get("seed", -1)) != seed
            or audit.get("job_identity", {}).get("dataset") != dataset
            or int(audit.get("job_identity", {}).get("seed", -1)) != seed
            or runner.canonical_hash(audit["job_identity"]) != audit_hash
        ):
            raise ValueError(f"{audit_path}: invalid audit/job identity")
        if (
            set(frame["dataset"]) != {dataset}
            or set(map(int, frame["seed"])) != {seed}
            or frame["job_identity_hash"].nunique() != 1
            or str(frame["job_identity_hash"].iloc[0]) != audit_hash
        ):
            raise ValueError(f"{path}: row/audit identity mismatch")
        with np.load(components_path, allow_pickle=False) as arrays:
            if str(arrays["job_identity_hash"].item()) != audit_hash:
                raise ValueError(f"{components_path}: job identity mismatch")
            if str(arrays["dataset_hash"].item()) != audit["job_identity"]["dataset_hash"]:
                raise ValueError(f"{components_path}: dataset identity mismatch")
            for candidate in expected_candidates:
                candidate_rows = frame[frame["candidate"] == candidate]
                if len(candidate_rows) != 2:
                    raise ValueError(f"{path}: candidate {candidate} does not have two methods")
                prefix = f"{candidate}__"
                test_hash = runner.row_hash(
                    np.asarray(arrays[prefix + "test_row_ids"], dtype=np.int64)
                )
                if set(candidate_rows["test_row_hash"]) != {test_hash}:
                    raise ValueError(f"{path}: candidate {candidate} test hash mismatch")
                audits = [
                    item for item in audit["protocol_audit"]
                    if item["candidate"] == candidate
                ]
                if len(audits) != 1 or audits[0]["row_hashes"]["test_row_hash"] != test_hash:
                    raise ValueError(f"{audit_path}: candidate {candidate} audit mismatch")
        frames.append(frame)
        for source in (path, audit_path, components_path):
            sources.append({"path": str(source), "sha256": sha256_file(source)})
    if observed_pairs != expected_pairs:
        missing = sorted(expected_pairs - observed_pairs)
        extra = sorted(observed_pairs - expected_pairs)
        raise ValueError(f"job registry mismatch: missing={missing}, extra={extra}")
    rows = pd.concat(frames, ignore_index=True)
    expected_rows = expected_jobs * len(expected_candidates) * 2
    if len(rows) != expected_rows:
        raise ValueError(f"found {len(rows)} rows, expected {expected_rows}")
    if set(rows["candidate"]) != set(expected_candidates):
        raise ValueError(f"candidate mismatch: {sorted(set(rows['candidate']))}")
    if set(map(int, rows["seed"])) != set(expected_seeds):
        raise ValueError(f"seed mismatch: {sorted(set(rows['seed']))}")
    if set(rows["method"]) != {"additive", "studentized"}:
        raise ValueError("each candidate must have additive and studentized rows")
    key = ["dataset", "seed", "candidate", "method"]
    if rows.duplicated(key).any():
        raise ValueError("duplicate candidate/method rows")
    if rows.groupby(["dataset", "seed"])["test_row_hash"].nunique().max() != 1:
        raise ValueError("paired candidates changed outer test rows")
    if not np.isfinite(rows[list(REQUIRED_FINITE)].to_numpy(dtype=float)).all():
        raise ValueError("nonfinite required metrics or timings")
    expected_score = 40.0 * rows["halved_two_sided_pinball"]
    absolute_error = np.abs(rows["interval_score"] - expected_score)
    identity_error = float(absolute_error.max())
    relative_error = float(
        np.max(absolute_error / np.maximum(1.0, np.abs(expected_score)))
    )
    if identity_error > 2e-10 and relative_error > 2e-12:
        raise ValueError(
            f"interval-score identity error absolute={identity_error}, "
            f"relative={relative_error}"
        )
    return rows.sort_values(key), sources


def pair_studentized(rows: pd.DataFrame) -> pd.DataFrame:
    index = ["dataset", "seed", "candidate"]
    additive = rows[rows["method"] == "additive"].set_index(index)
    studentized = rows[rows["method"] == "studentized"].set_index(index).copy()
    if not studentized.index.equals(additive.index):
        raise ValueError("studentized/additive candidate index mismatch")
    if not np.array_equal(
        studentized["center_component_hash"].to_numpy(),
        additive["center_component_hash"].to_numpy(),
    ):
        raise ValueError("paired additive and studentized do not share center hash")
    for metric in ("interval_score", "mean_width", "mean_width_scaled", "coverage"):
        studentized[f"paired_additive_{metric}"] = additive[metric]
    studentized["score_ratio_to_paired_additive"] = (
        studentized["interval_score"] / studentized["paired_additive_interval_score"]
    )
    studentized["width_ratio_to_paired_additive"] = (
        studentized["mean_width"] / studentized["paired_additive_mean_width"]
    )
    studentized["coverage_delta_to_paired_additive"] = (
        studentized["coverage"] - studentized["paired_additive_coverage"]
    )
    studentized["interval_score_scaled"] = (
        studentized["interval_score"] / studentized["response_range"]
    )
    return studentized.reset_index().sort_values(index)


def summarize(studentized: pd.DataFrame, role: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    dataset_rows = (
        studentized.groupby(["candidate", "dataset"], sort=True)
        .agg(
            seeds=("seed", "count"),
            mean_coverage=("coverage", "mean"),
            mean_interval_score_scaled=("interval_score_scaled", "mean"),
            mean_score_ratio_to_paired_additive=(
                "score_ratio_to_paired_additive",
                "mean",
            ),
            mean_width_ratio_to_paired_additive=(
                "width_ratio_to_paired_additive",
                "mean",
            ),
            score_wins_vs_paired_additive=(
                "score_ratio_to_paired_additive",
                lambda values: int((values < 1).sum()),
            ),
        )
        .reset_index()
    )
    output: list[dict[str, object]] = []
    for candidate, group in studentized.groupby("candidate", sort=True):
        per_dataset = dataset_rows[dataset_rows["candidate"] == candidate]
        output.append(
            {
                "selection_role": role,
                "candidate": candidate,
                "jobs": len(group),
                "datasets": group["dataset"].nunique(),
                "mean_coverage": group["coverage"].mean(),
                "minimum_job_coverage": group["coverage"].min(),
                "jobs_below_0_88_coverage": int((group["coverage"] < 0.88).sum()),
                "macro_mean_interval_score_scaled": per_dataset[
                    "mean_interval_score_scaled"
                ].mean(),
                "mean_dataset_score_ratio_to_paired_additive": per_dataset[
                    "mean_score_ratio_to_paired_additive"
                ].mean(),
                "mean_dataset_width_ratio_to_paired_additive": per_dataset[
                    "mean_width_ratio_to_paired_additive"
                ].mean(),
                "score_wins_vs_paired_additive": int(
                    (group["score_ratio_to_paired_additive"] < 1).sum()
                ),
                "median_q": group["q"].median(),
                "q05": group["q"].quantile(0.05),
                "q95": group["q"].quantile(0.95),
                "total_standalone_fit_seconds": group["fit_seconds"].sum(),
            }
        )
    summary = pd.DataFrame(output).sort_values(
        ["macro_mean_interval_score_scaled", "candidate"]
    )
    dataset_rows.insert(0, "selection_role", role)
    return summary, dataset_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selection-role", required=True)
    parser.add_argument("--expected-datasets", type=int, required=True)
    parser.add_argument("--expected-seeds", type=int, nargs="+", required=True)
    parser.add_argument("--expected-candidates", nargs="+", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows, sources = load_and_validate(
        args.input_root,
        args.expected_datasets,
        args.expected_seeds,
        args.expected_candidates,
    )
    studentized = pair_studentized(rows)
    summary, by_dataset = summarize(studentized, args.selection_role)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(studentized, args.output_dir / "studentized_rows.csv")
    atomic_csv(summary, args.output_dir / "summary.csv")
    atomic_csv(by_dataset, args.output_dir / "by_dataset.csv")
    audit = {
        "status": "ok",
        "selection_role": args.selection_role,
        "input_roots": [str(path) for path in args.input_root],
        "job_files": len(sources) // 3,
        "source_records": len(sources),
        "source_digest": source_digest(sorted(sources, key=lambda item: item["path"])),
        "analyzer_sha256": sha256_file(Path(__file__)),
        "rows": len(rows),
        "studentized_rows": len(studentized),
        "expected_seeds": args.expected_seeds,
        "expected_candidates": args.expected_candidates,
        "interval_score_identity": "interval_score=40*halved_two_sided_pinball",
    }
    temporary = args.output_dir / "audit.tmp.json"
    temporary.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output_dir / "audit.json")
    print(
        f"COMPLETE role={args.selection_role} jobs={audit['job_files']} "
        f"studentized_rows={len(studentized)} source_digest={audit['source_digest']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
