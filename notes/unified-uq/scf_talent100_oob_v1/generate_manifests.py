#!/usr/bin/env python3
"""Generate deterministic TALENT-100 SCF task and resource manifests."""

from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANIFESTS = ROOT / "manifests"
INVENTORY = MANIFESTS / "talent_regression_inventory.json"
INVENTORY_HASH = "sha256:b70dca9050a3870065da858e4b36b46c08cafac5ef7a938c348d2ef752e4760c"
SEEDS = tuple(range(777, 787))
FIELDS = (
    "task_id",
    "global_task_id",
    "protocol_family",
    "dataset",
    "seed",
    "inventory_hash",
    "dataset_inventory_record_hash",
    "source_file_hashes_hash",
    "output_root",
    "output_key",
    "resource_tier",
)


def canonical_hash(value: object) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def resource_tier(record: dict) -> str:
    """Conservative metadata tier; it is not a fitted-model memory predictor."""
    rows = int(record["total_rows"])
    encoded_bytes = int(record["encoded_float64_dense_bytes_estimate"])
    encoded = int(record["encoded_features"])
    raw = max(int(record["raw_total_features"]), 1)
    expansion = encoded / raw
    if (
        rows >= 50_000
        or encoded_bytes >= 256 * 1024**2
        or encoded >= 2_000
        or expansion >= 50
    ):
        return "xlarge"
    if (
        rows >= 20_000
        or encoded_bytes >= 64 * 1024**2
        or encoded >= 500
        or expansion >= 10
    ):
        return "large"
    return "standard"


def write_tsv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def make_row(
    record: dict,
    *,
    task_id: int,
    global_task_id: int,
    family: str,
    seed: int,
    output_root: str,
    tier: str | None = None,
) -> dict:
    dataset = record["dataset_name"]
    return {
        "task_id": task_id,
        "global_task_id": global_task_id,
        "protocol_family": family,
        "dataset": dataset,
        "seed": seed,
        "inventory_hash": INVENTORY_HASH,
        "dataset_inventory_record_hash": record[
            "dataset_inventory_record_hash"
        ],
        "source_file_hashes_hash": canonical_hash(record["file_hashes_sha256"]),
        "output_root": output_root,
        "output_key": f"{family}/{dataset}/seed_{seed}",
        "resource_tier": tier or resource_tier(record),
    }


def reindex(rows: list[dict]) -> list[dict]:
    return [{**row, "task_id": index} for index, row in enumerate(rows)]


def main() -> None:
    report = json.loads(INVENTORY.read_text())
    if report.get("inventory_hash") != INVENTORY_HASH:
        raise SystemExit("frozen inventory scientific hash mismatch")
    records = sorted(
        (item for item in report["datasets"] if item.get("task_type") == "regression"),
        key=lambda item: item["dataset_name"],
    )
    if len(records) != 100 or len({item["dataset_name"] for item in records}) != 100:
        raise SystemExit("frozen inventory must contain exactly 100 unique regressions")
    by_name = {item["dataset_name"]: item for item in records}
    if "cpu_act" not in by_name:
        raise SystemExit("frozen pilot dataset cpu_act is absent")

    main_rows = []
    for seed in SEEDS:
        for record in records:
            task_id = len(main_rows)
            main_rows.append(
                make_row(
                    record,
                    task_id=task_id,
                    global_task_id=task_id,
                    family="main",
                    seed=seed,
                    output_root="production_main",
                )
            )
    sensitivity_rows = [
        make_row(
            record,
            task_id=index,
            global_task_id=index,
            family="official_sensitivity",
            seed=777,
            output_root="production_official_sensitivity",
        )
        for index, record in enumerate(records)
    ]
    pilot_rows = [
        make_row(
            by_name["cpu_act"],
            task_id=0,
            global_task_id=0,
            family="main",
            seed=777,
            output_root="pilot",
            tier="pilot_full_b",
        )
    ]

    write_tsv(MANIFESTS / "tasks_main.tsv", main_rows)
    write_tsv(MANIFESTS / "tasks_official_sensitivity.tsv", sensitivity_rows)
    write_tsv(MANIFESTS / "tasks_pilot.tsv", pilot_rows)
    for family, rows in (
        ("main", main_rows),
        ("official_sensitivity", sensitivity_rows),
    ):
        for tier in ("standard", "large", "xlarge"):
            write_tsv(
                MANIFESTS / f"tasks_{family}_{tier}.tsv",
                reindex([row for row in rows if row["resource_tier"] == tier]),
            )

    tier_counts = Counter(resource_tier(record) for record in records)
    resources = {
        "schema": "talent100_scf_resource_tiers_v1",
        "warning": (
            "Metadata tiers are conservative scheduling bins, not fitted-model "
            "memory predictions. Production remains blocked on the full-B cpu_act pilot."
        ),
        "observed_low_b_mobile_maxrss_gib": 1912716 / 1024**2,
        "tier_rule": {
            "xlarge": (
                "rows>=50000 or encoded_bytes>=256MiB or encoded_features>=2000 "
                "or encoded/raw expansion>=50"
            ),
            "large": (
                "rows>=20000 or encoded_bytes>=64MiB or encoded_features>=500 "
                "or encoded/raw expansion>=10"
            ),
            "standard": "all remaining datasets",
        },
        "dataset_counts": dict(sorted(tier_counts.items())),
        "defaults": {
            "pilot_full_b": {
                "cpus": 8,
                "memory": "64G",
                "time": "08:00:00",
                "partition": "jsteinhardt",
            },
            "standard": {"cpus": 8, "memory": "64G", "time": "24:00:00"},
            "large": {"cpus": 8, "memory": "96G", "time": "36:00:00"},
            "xlarge": {"cpus": 8, "memory": "96G", "time": "48:00:00"},
        },
        "partitions": ["low", "high", "epurdom", "jsteinhardt"],
        "outer_fit_policy": "one_outer_fit_at_a_time",
        "blas_threads": 1,
        "array_concurrency_throttle": None,
    }
    (MANIFESTS / "resource_tiers.json").write_text(
        json.dumps(resources, indent=2, sort_keys=True) + "\n"
    )
    schema = {
        "schema": "talent100_scf_task_manifest_v1",
        "delimiter": "tab",
        "columns": list(FIELDS),
        "master_cardinalities": {
            "main": 1000,
            "official_sensitivity": 100,
            "pilot": 1,
        },
        "ordering": {
            "main": "seed outer ascending 777..786; dataset inner frozen lexical",
            "official_sensitivity": "dataset frozen lexical; seed fixed 777",
            "pilot": "cpu_act main seed 777",
        },
    }
    (MANIFESTS / "task_schema.json").write_text(
        json.dumps(schema, indent=2, sort_keys=True) + "\n"
    )
    print(
        "MANIFESTS_OK main=1000 official_sensitivity=100 pilot=1 "
        + " ".join(f"{key}={value}" for key, value in sorted(tier_counts.items()))
    )


if __name__ == "__main__":
    main()
