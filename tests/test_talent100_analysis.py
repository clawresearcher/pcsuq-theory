from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import analyze_talent100


def inventory(path: Path) -> None:
    rows = [
        {"dataset_name": f"dataset-{index:03d}", "task_type": "regression", "status": "ok"}
        for index in range(100)
    ]
    path.write_text(
        json.dumps(
            {
                "success": True,
                "inventory_hash": analyze_talent100.EXPECTED_INVENTORY_HASH,
                "datasets": rows,
            }
        )
    )


def complete_rows(path: Path, *, sensitivity: bool = False) -> pd.DataFrame:
    seeds = [777] if sensitivity else list(analyze_talent100.SEEDS)
    protocol = (
        analyze_talent100.SENSITIVITY_PROTOCOL
        if sensitivity
        else analyze_talent100.MAIN_PROTOCOL
    )
    rows = []
    for dataset_index in range(100):
        dataset = f"dataset-{dataset_index:03d}"
        for seed in seeds:
            for method_index, method in enumerate(analyze_talent100.METHODS):
                rows.append(
                    {
                        "protocol": protocol,
                        "dataset": dataset,
                        "seed": seed,
                        "method": method,
                        "test_row_hash": f"sha256:{dataset}:{seed}:{protocol}",
                        "coverage": 0.9 + 0.001 * method_index,
                        "mean_width": 10 + method_index,
                        "mean_width_scaled": 0.1 + 0.01 * method_index,
                        "two_sided_pinball_loss": 2 + 0.1 * method_index,
                        "interval_score": 5 + 0.2 * method_index,
                        "rmse": 3 + 0.05 * method_index,
                        "B_ep": 1000,
                        "B_al": 100,
                        "smoke_enabled": False,
                        "inventory_hash": analyze_talent100.EXPECTED_INVENTORY_HASH,
                        "dataset_inventory_record_hash": f"sha256:record:{dataset}",
                        "scientific_protocol_config_hash": "sha256:science",
                        "artifact_schema_id": "talent_aligned_oob_v1",
                        "code_bundle_hash": "sha256:code",
                    }
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return frame


def collector_report(path: Path, rows_path: Path, *, sensitivity: bool = False) -> dict:
    jobs = 100 if sensitivity else 1000
    report = {
        "status": "ok",
        "protocol": (
            analyze_talent100.SENSITIVITY_PROTOCOL
            if sensitivity
            else analyze_talent100.MAIN_PROTOCOL
        ),
        "inventory_hash": analyze_talent100.EXPECTED_INVENTORY_HASH,
        "valid_job_count": jobs,
        "method_row_count": jobs * len(analyze_talent100.METHODS),
        "production_inventory": True,
        "exact_expected_key_set": True,
        "production_artifacts_ok": True,
        "key_suite_complete": True,
        "model_discarding_equivalence_satisfied": True,
        "full_suite_complete": True,
        "invalid_artifacts": [],
        "unexpected_keys": [],
        "missing_keys": [],
        "duplicate_audit_keys": [],
        "mixed_identities": [],
        "in_progress_directories": [],
        "full_suite_blockers": [],
        "completed_rows_path": str(rows_path),
    }
    path.write_text(json.dumps(report))
    return report


def load_rows(path: Path, datasets: list[str], *, sensitivity: bool = False) -> pd.DataFrame:
    report_path = path.with_suffix(".report.json")
    report = collector_report(report_path, path, sensitivity=sensitivity)
    loaded_report = analyze_talent100.load_collector_report(
        report_path, sensitivity=sensitivity, rows_path=path
    )
    assert loaded_report == report
    return analyze_talent100.load_complete_rows(
        path,
        datasets=datasets,
        sensitivity=sensitivity,
        collector_report=loaded_report,
    )


def test_complete_analysis_contract(tmp_path: Path) -> None:
    inventory_path = tmp_path / "inventory.json"
    inventory(inventory_path)
    main = complete_rows(tmp_path / "main.csv")
    sensitivity = complete_rows(tmp_path / "sensitivity.csv", sensitivity=True)

    loaded_inventory, datasets = analyze_talent100.load_inventory(inventory_path)
    assert loaded_inventory["inventory_hash"] == analyze_talent100.EXPECTED_INVENTORY_HASH
    loaded_main = load_rows(tmp_path / "main.csv", datasets)
    loaded_sensitivity = load_rows(
        tmp_path / "sensitivity.csv", datasets, sensitivity=True
    )
    assert len(loaded_main) == 7000
    assert len(loaded_sensitivity) == 700

    by_dataset = analyze_talent100.dataset_summary(loaded_main)
    by_method = analyze_talent100.method_summary(by_dataset)
    paired = analyze_talent100.paired_method_differences(loaded_main)
    split_sensitivity = analyze_talent100.sensitivity_summary(loaded_main, loaded_sensitivity)
    assert len(by_dataset) == 700
    assert len(by_method) == 7
    assert len(paired) == 7000
    assert len(split_sensitivity) == 700
    pcs = by_dataset[by_dataset.method.eq(analyze_talent100.REFERENCE)]
    assert np.allclose(pcs.mean_width_scaled_ratio_to_pcs, 1)
    paired_pcs = paired[paired.method.eq(analyze_talent100.REFERENCE)]
    assert np.allclose(paired_pcs.mean_width_scaled_minus_pcs, 0)
    assert np.allclose(paired_pcs.mean_width_scaled_ratio_to_pcs, 1)
    assert by_method.datasets.eq(100).all()
    assert np.allclose(split_sensitivity.official_minus_main_coverage, 0)
    assert len(main) == 7000
    assert len(sensitivity) == 700


def test_complete_analysis_rejects_missing_job(tmp_path: Path) -> None:
    inventory_path = tmp_path / "inventory.json"
    inventory(inventory_path)
    frame = complete_rows(tmp_path / "main.csv")
    incomplete = tmp_path / "incomplete.csv"
    frame.iloc[:-1].to_csv(incomplete, index=False)
    _, datasets = analyze_talent100.load_inventory(inventory_path)
    with pytest.raises(analyze_talent100.TalentAnalysisError, match="expected 7000"):
        load_rows(incomplete, datasets)


def test_complete_analysis_rejects_unpaired_rows(tmp_path: Path) -> None:
    inventory_path = tmp_path / "inventory.json"
    inventory(inventory_path)
    frame = complete_rows(tmp_path / "main.csv")
    frame.loc[0, "test_row_hash"] = "sha256:wrong"
    unpaired = tmp_path / "unpaired.csv"
    frame.to_csv(unpaired, index=False)
    _, datasets = analyze_talent100.load_inventory(inventory_path)
    with pytest.raises(analyze_talent100.TalentAnalysisError, match="exact test rows"):
        load_rows(unpaired, datasets)


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("B_ep", 1000.5, "bootstrap budgets"),
        ("coverage", 1.2, "coverage outside"),
        ("mean_width", -1, "negative width"),
        ("inventory_hash", "sha256:wrong", "inventory identity"),
    ],
)
def test_complete_analysis_rejects_invalid_domains(
    tmp_path: Path, column: str, value: object, message: str
) -> None:
    inventory_path = tmp_path / "inventory.json"
    inventory(inventory_path)
    frame = complete_rows(tmp_path / "main.csv")
    if column in {"B_ep", "B_al"}:
        frame[column] = frame[column].astype(float)
    frame.loc[0, column] = value
    invalid = tmp_path / "invalid.csv"
    frame.to_csv(invalid, index=False)
    _, datasets = analyze_talent100.load_inventory(inventory_path)
    with pytest.raises(analyze_talent100.TalentAnalysisError, match=message):
        load_rows(invalid, datasets)


def test_collector_report_is_mandatory_and_complete(tmp_path: Path) -> None:
    rows = tmp_path / "main.csv"
    complete_rows(rows)
    report_path = tmp_path / "report.json"
    report = collector_report(report_path, rows)
    report["full_suite_complete"] = False
    report_path.write_text(json.dumps(report))
    with pytest.raises(analyze_talent100.TalentAnalysisError, match="collector"):
        analyze_talent100.load_collector_report(
            report_path, sensitivity=False, rows_path=rows
        )
