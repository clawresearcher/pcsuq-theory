#!/usr/bin/env python3
"""Fast manifest-driven TALENT status using only stat(2), never artifact contents."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path


PREFIX = "talent_aligned_oob_v1"
SCOPES = {
    "main": ("tasks_main.tsv", 10),
    "official_sensitivity": ("tasks_official_sensitivity.tsv", 1),
}


def nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def classify(row: dict[str, str], results_base: Path) -> tuple[str, list[str]]:
    family = row["protocol_family"]
    task_id = row["global_task_id"]
    state_dir = results_base / "state" / row["output_root"]
    markers = {
        state: state_dir / f"{family}_task{task_id}.{state}.json"
        for state in ("done", "failed", "running")
    }
    present_markers = [state for state, path in markers.items() if nonempty_file(path)]

    job_dir = (
        results_base
        / row["output_root"]
        / family
        / "jobs"
        / row["dataset"]
        / f"seed_{row['seed']}"
    )
    required = {
        "rows": job_dir / f"{PREFIX}_rows.csv",
        "audit": job_dir / f"{PREFIX}_audit.json",
        "arrays": job_dir / f"{PREFIX}_arrays.npz",
    }
    missing = [name for name, path in required.items() if not nonempty_file(path)]

    if len(present_markers) > 1:
        return "inconsistent", [f"markers={','.join(present_markers)}", *missing]
    if present_markers == ["done"] and not missing:
        return "complete", []
    if present_markers == ["failed"]:
        return "failed", missing
    if present_markers == ["running"]:
        return "running", missing
    if present_markers == ["done"] or len(missing) < len(required):
        return "incomplete", missing
    return "not_started", missing


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def quick_status(bundle_root: Path, results_base: Path) -> dict:
    by_dataset: dict[str, dict] = defaultdict(
        lambda: {
            "main": {"expected": 0, "complete_seeds": [], "states": Counter()},
            "official_sensitivity": {
                "expected": 0,
                "complete_seeds": [],
                "states": Counter(),
            },
        }
    )
    totals = Counter()
    issues = []
    for family, (manifest_name, _) in SCOPES.items():
        for row in read_manifest(bundle_root / "manifests" / manifest_name):
            status, detail = classify(row, results_base)
            seed = int(row["seed"])
            entry = by_dataset[row["dataset"]][family]
            entry["expected"] += 1
            entry["states"][status] += 1
            totals[f"{family}:{status}"] += 1
            if status == "complete":
                entry["complete_seeds"].append(seed)
            elif status not in {"not_started", "running"}:
                issues.append(
                    {
                        "dataset": row["dataset"],
                        "seed": seed,
                        "protocol_family": family,
                        "status": status,
                        "detail": detail,
                    }
                )

    datasets = []
    for dataset in sorted(by_dataset):
        item: dict[str, object] = {"dataset": dataset}
        for family in SCOPES:
            source = by_dataset[dataset][family]
            item[family] = {
                "complete": len(source["complete_seeds"]),
                "expected": source["expected"],
                "complete_seeds": sorted(source["complete_seeds"]),
                "states": dict(sorted(source["states"].items())),
            }
        datasets.append(item)
    return {
        "schema": "talent100_quick_status_v1",
        "semantics": "nonempty required files plus atomic done marker; no content validation",
        "totals": dict(sorted(totals.items())),
        "datasets": datasets,
        "issues": issues,
    }


def print_text(report: dict) -> None:
    for item in report["datasets"]:
        main = item["main"]
        sens = item["official_sensitivity"]
        bad = sum(
            count
            for family in (main, sens)
            for state, count in family["states"].items()
            if state in {"failed", "incomplete", "inconsistent"}
        )
        running = main["states"].get("running", 0) + sens["states"].get("running", 0)
        seeds = ",".join(str(seed) for seed in main["complete_seeds"]) or "-"
        print(
            f"{item['dataset']}\tmain={main['complete']}/{main['expected']}\t"
            f"sens={sens['complete']}/{sens['expected']}\trunning={running}\t"
            f"problems={bad}\tmain_seeds={seeds}"
        )
    for family in SCOPES:
        states = {
            key.split(":", 1)[1]: value
            for key, value in report["totals"].items()
            if key.startswith(f"{family}:")
        }
        expected = sum(states.values())
        print(
            f"TOTAL {family} expected={expected} complete={states.get('complete', 0)} "
            f"running={states.get('running', 0)} failed={states.get('failed', 0)} "
            f"incomplete={states.get('incomplete', 0)} "
            f"inconsistent={states.get('inconsistent', 0)} "
            f"not_started={states.get('not_started', 0)}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--results-base", type=Path, required=True)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    report = quick_status(args.bundle_root.resolve(), args.results_base.resolve())
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print_text(report)
    complete = (
        report["totals"].get("main:complete", 0) == 1000
        and report["totals"].get("official_sensitivity:complete", 0) == 100
    )
    if args.require_complete and not complete:
        print("FAIL quick completeness gate is not satisfied")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
