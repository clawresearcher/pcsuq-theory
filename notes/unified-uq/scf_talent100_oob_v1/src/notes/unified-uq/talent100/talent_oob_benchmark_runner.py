#!/usr/bin/env python3
"""Canonical one-dataset/seed TALENT official-test seven-method OOB runner."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from importlib import metadata as importlib_metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
import traceback
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.base import clone


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OOB_RUNNER_DIR = ROOT / "notes" / "unified-uq"
for directory in (ROOT, OOB_RUNNER_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from benchmark_protocol import (  # noqa: E402
    ALIGNED_AGGREGATION_POLICY_ID,
    ALIGNED_RNG_POLICY_ID,
    EXACT_RANK_POLICY_ID,
    METRIC_POLICY_ID,
    TALENT_METHODS,
    TALENT_SEEDS,
    MethodId,
    ProtocolId,
    ResultFamily,
    RowCapPolicy,
    TalentOobBenchmarkManifest,
    canonical_config_hash,
    hash_row_ids,
    strict_pointwise_width_ratios,
    strict_talent_regression_metrics,
    talent_rng_substreams,
    talent_main_outer_split_positions,
    talent_screen_split_positions,
    validate_paired_metric_records,
)
from component_bundle import fit_shared_epistemic_oob_bundle  # noqa: E402
from oob_pilot_runner import (  # noqa: E402
    LAMBDA_GRID,
    _array_hash,
    _jsonable,
    _model_config,
    build_aleatoric_candidates,
    build_center_candidates,
    fit_shared_aleatoric,
    screen_aleatoric_candidates,
    screen_center_candidates,
)
from talent_dataset_adapter import (  # noqa: E402
    PREPROCESSING_POLICY_ID,
    TalentDataset,
    load_talent_regression_dataset,
    transform_talent_regression_dataset,
)
from unified_uq import RegressionUQ  # noqa: E402
from unified_uq import exact_conformal_order  # noqa: E402
from talent_inventory_contract import (  # noqa: E402
    bind_dataset_to_inventory,
    current_source_hashes,
    load_inventory,
)


ALPHA = "0.1"
B_EP = 1000
B_AL = 100
DEFAULT_PREFIX = "talent_aligned_oob_v1"
DEFAULT_MAX_ENCODED_BYTES = 16 * 1024**3
MAIN_PROTOCOL_FAMILY = "main"
SENSITIVITY_PROTOCOL_FAMILY = "official_sensitivity"
PROTOCOL_FAMILIES = (MAIN_PROTOCOL_FAMILY, SENSITIVITY_PROTOCOL_FAMILY)
PROTOCOL_BY_FAMILY = {
    MAIN_PROTOCOL_FAMILY: ProtocolId.ALIGNED_TALENT_PCS_REPEATED_SPLIT_TWO_STAGE_OOB_V1,
    SENSITIVITY_PROTOCOL_FAMILY: (
        ProtocolId.ALIGNED_TALENT_OFFICIAL_SPLIT_SENSITIVITY_TWO_STAGE_OOB_V1
    ),
}
SEEDS_BY_FAMILY = {
    MAIN_PROTOCOL_FAMILY: TALENT_SEEDS,
    SENSITIVITY_PROTOCOL_FAMILY: (777,),
}
RESULT_FAMILY_BY_FAMILY = {
    MAIN_PROTOCOL_FAMILY: "talent_pcs_repeated_split",
    SENSITIVITY_PROTOCOL_FAMILY: "talent_official_split_sensitivity",
}
# Compatibility name for metric helpers that do not select a protocol family.
PROTOCOL = PROTOCOL_BY_FAMILY[MAIN_PROTOCOL_FAMILY]
LEGACY_OFFICIAL_TEST_PROTOCOL = (
    ProtocolId.ALIGNED_TALENT_OFFICIAL_TEST_TWO_STAGE_OOB_V1
)


def _family_for_protocol(protocol):
    protocol = protocol if isinstance(protocol, ProtocolId) else ProtocolId(protocol)
    for family, expected in PROTOCOL_BY_FAMILY.items():
        if protocol is expected:
            return family
    raise ValueError(f"protocol {protocol.value!r} is not a current TALENT family")
METHODS = TALENT_METHODS
SEEDS = TALENT_SEEDS
METHOD_NAMES = tuple(method.value for method in METHODS)
EMPIRICAL_METHOD = MethodId.ADDITIVE_SPLIT_EMPIRICAL_SHARED_SCREEN
CLEAR_METHODS = {
    MethodId.CLEAR_OOB,
    MethodId.CLEAR_PLUS_OOB,
    MethodId.CLEAR_ALEATORIC_OOB,
}
PARAMETERS = ("q", "gamma", "lambda", "beta")
NUMERIC_METRICS = (
    "coverage",
    "mean_width",
    "median_width",
    "std_width",
    "mean_width_scaled",
    "median_width_scaled",
    "two_sided_pinball_loss",
    "interval_score",
    "rmse",
    "calibration_coverage",
    "width_ratio_to_pcs_mean",
    "width_ratio_to_pcs_median",
    "width_ratio_to_pcs_std",
    "width_ratio_to_pcs_min",
    "width_ratio_to_pcs_max",
)

COMPONENT_CONSUMPTION = {
    MethodId.ADDITIVE_OOB: {"shared_center": True, "epistemic_radius": False, "aleatoric": False, "empirical_single_center": False},
    MethodId.PCS_UQ_OOB: {"shared_center": True, "epistemic_radius": True, "aleatoric": False, "empirical_single_center": False},
    MethodId.PCS_UQ_PLUS_OOB: {"shared_center": True, "epistemic_radius": True, "aleatoric": False, "empirical_single_center": False},
    MethodId.CLEAR_OOB: {"shared_center": True, "epistemic_radius": True, "aleatoric": True, "empirical_single_center": False},
    MethodId.CLEAR_PLUS_OOB: {"shared_center": True, "epistemic_radius": True, "aleatoric": True, "empirical_single_center": False},
    MethodId.CLEAR_ALEATORIC_OOB: {"shared_center": True, "epistemic_radius": False, "aleatoric": True, "empirical_single_center": False},
    EMPIRICAL_METHOD: {"shared_center": False, "epistemic_radius": False, "aleatoric": False, "empirical_single_center": True},
}
PAIRED_DIAGNOSTIC_BASE_METRICS = (
    "coverage", "mean_width", "median_width", "std_width",
    "two_sided_pinball_loss", "interval_score", "rmse", "calibration_coverage",
)
NUMERIC_METRICS = NUMERIC_METRICS + tuple(
    f"{metric}_{suffix}"
    for metric in PAIRED_DIAGNOSTIC_BASE_METRICS
    for suffix in ("difference_to_pcs", "ratio_to_pcs")
)
ARTIFACT_SCHEMA_ID = "talent_oob_compact_artifact_v2"
ARTIFACT_GENERATION_ID = "talent_oob_round3_model_discarding_generation_v1"
SCIENTIFIC_CONFIG_VERSION = "frozen_pi_talent100_round3_20260713_v1"
CENTER_STORAGE_MODE = "predictions_only_model_discarding"
ALEATORIC_STORAGE_MODE = "predictions_only_model_discarding"
CODE_BUNDLE_FILES = (
    ROOT / "talent_dataset_adapter.py",
    ROOT / "talent_inventory_contract.py",
    ROOT / "benchmark_protocol.py",
    ROOT / "component_bundle.py",
    ROOT / "unified_uq.py",
    OOB_RUNNER_DIR / "frozen_lambda_grid.py",
    OOB_RUNNER_DIR / "oob_pilot_runner.py",
    Path(__file__).resolve(),
)


def _canonical_sha256(value):
    value = str(value)
    return value if value.startswith("sha256:") else "sha256:" + value


def code_bundle_identity():
    files = {str(path.relative_to(ROOT)): _sha256_file(path) for path in CODE_BUNDLE_FILES}
    return {"files": files, "hash": canonical_config_hash(files)}


def dependency_versions():
    packages = {
        "pandas": "pandas", "numpy": "numpy", "scikit-learn": "scikit-learn",
        "xgboost": "xgboost", "quantile-forest": "quantile-forest", "pygam": "pygam",
    }
    result = {}
    for label, distribution in packages.items():
        try:
            result[label] = importlib_metadata.version(distribution)
        except importlib_metadata.PackageNotFoundError:
            result[label] = "not-installed"
    return result


def frozen_scientific_protocol_config(n_jobs=1, *, protocol_family=MAIN_PROTOCOL_FAMILY):
    if protocol_family not in PROTOCOL_FAMILIES:
        raise ValueError(f"unknown TALENT protocol family {protocol_family!r}")
    protocol = PROTOCOL_BY_FAMILY[protocol_family]
    center_candidates = build_center_candidates(n_jobs=n_jobs)
    aleatoric_candidates = build_aleatoric_candidates(
        talent_rng_substreams(TALENT_SEEDS[0])["aleatoric_screen"], n_jobs=n_jobs
    )
    lambda_hash = _array_hash(("lambda_grid", np.asarray(LAMBDA_GRID, dtype=float)))
    return {
        "version": SCIENTIFIC_CONFIG_VERSION,
        "protocol_family": protocol_family,
        "protocol": protocol.value,
        "alpha": ALPHA,
        "seeds": list(SEEDS_BY_FAMILY[protocol_family]),
        "partitions": {
            "outer": (
                "pooled_official_train_val_test_direct_sklearn_80_20"
                if protocol_family == MAIN_PROTOCOL_FAMILY
                else "official_train_plus_val_vs_official_test"
            ),
            "numeric_imputation_fit": (
                "seed_specific_outer_80_percent"
                if protocol_family == MAIN_PROTOCOL_FAMILY
                else "official_train_only"
            ),
            "screen_and_empirical": "canonical_sklearn_train_test_split_75_25",
        },
        "preprocessing_policy": PREPROCESSING_POLICY_ID,
        "center_candidates": [
            {"name": name, "config": _model_config(model)} for name, model in center_candidates.items()
        ],
        "center_selection": {"metric": "screen_validation_r2", "direction": "max", "tie": "candidate_order"},
        "aleatoric_candidates": [
            {"name": name, "config": _model_config(model)} for name, model in aleatoric_candidates.items()
        ],
        "aleatoric_selection": {"metric": "signed_oob_residual_rmse", "direction": "min", "tie": "candidate_order"},
        "methods": {
            "order": list(METHOD_NAMES),
            "additive_oob": {"preset": "additive", "exact_rank": True},
            "pcs_uq_oob": {"preset": "pcs", "gamma_min": 1.0, "beta_grid": [0.0]},
            "pcs_uq_plus_oob": {"preset": "pcs-plus", "gamma_min": 1.0, "beta_grid_size": 21},
            "clear_oob": {"preset": "clear", "lambda_grid_hash": lambda_hash, "lambda_grid_count": len(LAMBDA_GRID), "beta_grid": [0.0]},
            "clear_plus_oob": {"preset": "clear-plus", "lambda_grid_hash": lambda_hash, "lambda_grid_count": len(LAMBDA_GRID), "beta_grid_size": 21},
            "clear_aleatoric_oob": {"preset": "clear-aleatoric", "lambda": 1.0, "beta": 0.0, "epistemic_radius": 0.0},
            EMPIRICAL_METHOD.value: {"single_clone": True, "fit": "screen_train", "calibration": "screen_validation", "exact_rank": True, "empirical_claim": True},
        },
        "aggregation": {"center": "median", "quantiles": "numpy_higher", "pointwise_ratio_first": True, "no_filter_epsilon_cap": True},
        "metric_policy": METRIC_POLICY_ID,
        "rng_policy": ALIGNED_RNG_POLICY_ID,
        "rank_policy": EXACT_RANK_POLICY_ID,
        "production_budgets": {"B_ep": B_EP, "B_al": B_AL},
        "claims": {"two_stage_oob": True, "strict_response_exclusion": False, "empirical_additive_not_untouched_conformal": True},
    }


@dataclass(frozen=True)
class TalentRows:
    official_train_row_ids: tuple[str, ...]
    official_validation_row_ids: tuple[str, ...]
    fit_pool_row_ids: tuple[str, ...]
    screen_train_row_ids: tuple[str, ...]
    screen_validation_row_ids: tuple[str, ...]
    test_row_ids: tuple[str, ...]
    preprocessing_discovery_row_ids: tuple[str, ...]
    numeric_imputation_fit_row_ids: tuple[str, ...]
    fit_pool_positions: np.ndarray
    test_positions: np.ndarray
    screen_train_positions: np.ndarray
    screen_validation_positions: np.ndarray


@dataclass(frozen=True)
class EmpiricalAdditiveResult:
    policy: RegressionUQ
    fitted_model: Any
    center_calibration: np.ndarray
    center_test: np.ndarray
    intervals: np.ndarray
    q: float
    calibration_rank: int
    calibration_count: int
    calibration_attainable: bool
    calibration_scores: np.ndarray
    fit_count: int
    component_hash: str


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def _source_hashes(directory: Path) -> dict[str, str]:
    paths = sorted([directory / "info.json", *directory.glob("*.npy")], key=lambda p: p.name)
    return {path.name: _sha256_file(path) for path in paths if path.is_file()}


def _strict_prediction(model, X, label):
    prediction = np.asarray(model.predict(X), dtype=float).ravel()
    if prediction.shape != (len(X),) or not np.isfinite(prediction).all():
        raise ValueError(f"single empirical additive {label} predictions are invalid")
    return prediction


def _validate_screen_records(records, expected_candidates, *, label, allow_errors=False):
    if isinstance(expected_candidates, Mapping):
        expected = [
            {"name": name, "config": _model_config(model)}
            for name, model in expected_candidates.items()
        ]
    else:
        expected = list(expected_candidates)
    if len(records) != len(expected):
        raise RuntimeError(f"{label} screen candidate count changed")
    for order, (record, candidate) in enumerate(zip(records, expected)):
        if record.get("candidate") != candidate["name"] or int(record.get("candidate_order", -1)) != order:
            raise RuntimeError(f"{label} screen candidate name/order changed at {order}")
        if record.get("config") != candidate["config"]:
            raise RuntimeError(f"{label} screen candidate deep config changed: {candidate['name']}")
        if record.get("status") != "ok" and not allow_errors:
            raise RuntimeError(
                f"{label} screen candidate failed and fail-closed screening is active: "
                f"{candidate['name']}: {record.get('error')}"
            )


def make_talent_rows(
    data: TalentDataset,
    seed: int,
    *,
    protocol_family: str = MAIN_PROTOCOL_FAMILY,
) -> TalentRows:
    """Construct exact outer and internal roles for one TALENT protocol family."""
    if protocol_family not in PROTOCOL_FAMILIES:
        raise ValueError(f"unknown TALENT protocol family {protocol_family!r}")
    if seed not in SEEDS_BY_FAMILY[protocol_family]:
        raise ValueError(
            f"seed {seed} is not declared for protocol family {protocol_family!r}"
        )
    all_ids = np.asarray(
        data.train.row_ids + data.val.row_ids + data.test.row_ids, dtype=object
    )
    if protocol_family == MAIN_PROTOCOL_FAMILY:
        fit_pos, test_pos = talent_main_outer_split_positions(len(all_ids), seed)
        imputation_fit_ids = tuple(all_ids[fit_pos].tolist())
    else:
        non_test_count = data.train.n_rows + data.val.n_rows
        fit_pos = np.arange(non_test_count, dtype=np.int64)
        test_pos = np.arange(non_test_count, len(all_ids), dtype=np.int64)
        imputation_fit_ids = data.train.row_ids
    pool_ids = all_ids[fit_pos]
    train_pos, validation_pos = talent_screen_split_positions(len(pool_ids), seed)
    return TalentRows(
        official_train_row_ids=data.train.row_ids,
        official_validation_row_ids=data.val.row_ids,
        fit_pool_row_ids=tuple(pool_ids.tolist()),
        screen_train_row_ids=tuple(pool_ids[train_pos].tolist()),
        screen_validation_row_ids=tuple(pool_ids[validation_pos].tolist()),
        test_row_ids=tuple(all_ids[test_pos].tolist()),
        preprocessing_discovery_row_ids=tuple(all_ids.tolist()),
        numeric_imputation_fit_row_ids=tuple(imputation_fit_ids),
        fit_pool_positions=np.asarray(fit_pos, dtype=np.int64),
        test_positions=np.asarray(test_pos, dtype=np.int64),
        screen_train_positions=np.asarray(train_pos, dtype=np.int64),
        screen_validation_positions=np.asarray(validation_pos, dtype=np.int64),
    )


def fit_empirical_additive(
    selected_template,
    X_pool,
    y_pool,
    X_test,
    rows: TalentRows,
    *,
    alpha=ALPHA,
) -> EmpiricalAdditiveResult:
    """Fit one clone on screen-train and calibrate on screen-validation once."""
    model = clone(selected_template)
    if _model_config(model) != _model_config(selected_template):
        raise AssertionError("additive clone deep config differs from selected template")
    fit_pos = rows.screen_train_positions
    cal_pos = rows.screen_validation_positions
    model.fit(X_pool[fit_pos], y_pool[fit_pos])
    center_calibration = _strict_prediction(model, X_pool[cal_pos], "calibration")
    center_test = _strict_prediction(model, X_test, "test")
    policy = RegressionUQ(method="additive", alpha=alpha)
    q = float(policy.calibrate_from_center(y_pool[cal_pos], center_calibration))
    order = exact_conformal_order(len(cal_pos), alpha)
    if not order.attainable or not np.isfinite(q):
        raise ValueError(
            f"empirical additive exact rank is unattainable: count={order.count} rank={order.rank}"
        )
    intervals = np.asarray(policy.predict_from_center(center_test), dtype=float)
    rank = policy.calibration_rank_
    component_hash = _array_hash(
        ("center_calibration", center_calibration),
        ("center_test", center_test),
        ("intervals", intervals),
        ("q", np.asarray(q)),
    )
    return EmpiricalAdditiveResult(
        policy=policy,
        fitted_model=model,
        center_calibration=center_calibration,
        center_test=center_test,
        intervals=intervals,
        q=q,
        calibration_rank=rank,
        calibration_count=policy.calibration_count_,
        calibration_attainable=policy.calibration_attainable_,
        calibration_scores=np.asarray(policy.calibration_scores_, dtype=float),
        fit_count=1,
        component_hash=component_hash,
    )


def make_manifest(
    data: TalentDataset,
    rows: TalentRows,
    center_screen,
    *,
    seed,
    b_ep,
    b_al,
    n_jobs,
    max_encoded_bytes,
    source_hashes,
    inventory_hash=None,
    dataset_inventory_record_hash=None,
    scientific_config=None,
    code_bundle_hash=None,
    protocol_family=MAIN_PROTOCOL_FAMILY,
):
    inventory_hash = inventory_hash or canonical_config_hash({"local_manifest_only": data.name})
    dataset_inventory_record_hash = dataset_inventory_record_hash or canonical_config_hash({"local_dataset_manifest_only": data.name})
    protocol = PROTOCOL_BY_FAMILY[protocol_family]
    scientific_config = scientific_config or frozen_scientific_protocol_config(
        n_jobs=n_jobs, protocol_family=protocol_family
    )
    code_bundle_hash = code_bundle_hash or code_bundle_identity()["hash"]
    center_config = {
        "candidates": scientific_config["center_candidates"],
        "selection": "shared_screen_validation_r2_desc_top1_order_tie_v1",
        "selected_name": center_screen.selected_name,
        "selected_template": _model_config(center_screen.selected_template),
        "oob_refit_rows": "outer_fit_pool",
        "empirical_additive_fit_rows": "screen_train_75_percent",
    }
    preprocessor = {
        "policy_id": PREPROCESSING_POLICY_ID,
        "provenance": _jsonable(data.preprocessing_provenance),
        "raw_numeric_feature_names": list(data.raw_numeric_feature_names),
        "raw_categorical_feature_names": list(data.raw_categorical_feature_names),
        "encoded_feature_names": list(data.encoded_feature_names),
        "category_config_hash": data.category_config_hash,
        "source_dtypes": dict(data.source_dtypes),
    }
    aleatoric_policy = {
        "candidates": scientific_config["aleatoric_candidates"],
        "selection": "temporary_screen_signed_shared_oob_residual_rmse_asc_v1",
        "features": "append_shared_center_oob",
        "target": "y_pool_minus_shared_center_oob",
        "B_al": int(b_al),
        "two_stage_oob": True,
        "strict_response_exclusion": False,
    }
    all_row_ids = rows.preprocessing_discovery_row_ids
    X_all = np.vstack([data.train.X, data.val.X, data.test.X])
    y_all = np.concatenate([data.train.y, data.val.y, data.test.y])
    dataset_content_hash = _array_hash(
        ("X_fit_pool", X_all[rows.fit_pool_positions]),
        ("y_fit_pool", y_all[rows.fit_pool_positions]),
        ("X_test", X_all[rows.test_positions]),
        ("y_test", y_all[rows.test_positions]),
        ("encoded_features", np.asarray(data.encoded_feature_names, dtype="U")),
    )
    return TalentOobBenchmarkManifest(
        schema_version="talent_oob_benchmark_manifest_v1",
        protocol=protocol,
        result_family=ResultFamily.ALIGNED,
        dataset_name=data.name,
        inventory_hash=inventory_hash,
        dataset_inventory_record_hash=dataset_inventory_record_hash,
        dataset_content_hash=dataset_content_hash,
        source_file_hashes=source_hashes,
        source_file_hashes_hash=canonical_config_hash(source_hashes),
        original_row_order_hash=hash_row_ids(all_row_ids),
        methods=METHODS,
        alpha=ALPHA,
        split_seed=int(seed),
        official_train_row_ids=rows.official_train_row_ids,
        official_validation_row_ids=rows.official_validation_row_ids,
        fit_pool_row_ids=rows.fit_pool_row_ids,
        score_row_ids=rows.fit_pool_row_ids,
        screen_train_row_ids=rows.screen_train_row_ids,
        screen_validation_row_ids=rows.screen_validation_row_ids,
        additive_fit_row_ids=rows.screen_train_row_ids,
        additive_calibration_row_ids=rows.screen_validation_row_ids,
        test_row_ids=rows.test_row_ids,
        preprocessing_discovery_row_ids=all_row_ids,
        numeric_imputation_fit_row_ids=rows.numeric_imputation_fit_row_ids,
        row_cap_policy=RowCapPolicy.UNCAPPED,
        row_cap=None,
        center_config=center_config,
        center_config_hash=canonical_config_hash(center_config),
        preprocessor_config=preprocessor,
        preprocessor_config_hash=canonical_config_hash(preprocessor),
        preprocessing_discovery_row_hash=hash_row_ids(all_row_ids),
        b_ep=int(b_ep),
        b_al=int(b_al),
        center_aggregation_policy="median",
        bootstrap_aggregation_policy=ALIGNED_AGGREGATION_POLICY_ID,
        gamma_policy_id="exact_rank_pcs_floor_one_clear_unfloored_oob_and_empirical_additive_v1",
        rank_policy_id=EXACT_RANK_POLICY_ID,
        rng_policy_id=ALIGNED_RNG_POLICY_ID,
        rng_substreams=talent_rng_substreams(seed),
        aleatoric_learner_policy_hash=canonical_config_hash(aleatoric_policy),
        aleatoric_learner_policy=aleatoric_policy,
        scientific_protocol_config=scientific_config,
        scientific_protocol_config_hash=canonical_config_hash(scientific_config),
        metric_policy_id=METRIC_POLICY_ID,
        split_algorithm_version=(
            "pooled_sklearn80_20_then_screen75_25_v1"
            if protocol_family == MAIN_PROTOCOL_FAMILY
            else "official_split_then_screen75_25_v1"
        ),
        code_version="talent_oob_benchmark_runner_round3_v1",
        config_version=SCIENTIFIC_CONFIG_VERSION,
        artifact_schema_id=ARTIFACT_SCHEMA_ID,
        artifact_generation_id=ARTIFACT_GENERATION_ID,
        code_bundle_hash=code_bundle_hash,
        strict_response_exclusion=False,
        two_stage_oob=True,
        additive_screening_reuses_calibration_labels=True,
        additive_strict_conformal_theorem_claim=False,
        claim_aligned=True,
        claim_exact_paper=False,
    )


def job_paths(output_root, prefix, dataset, seed, *, protocol_family=None):
    root = Path(output_root)
    if protocol_family is not None:
        if protocol_family not in PROTOCOL_FAMILIES:
            raise ValueError(f"unknown TALENT protocol family {protocol_family!r}")
        root = root / protocol_family
    directory = root / "jobs" / dataset / f"seed_{int(seed)}"
    return {
        "job_dir": directory,
        "rows": directory / f"{prefix}_rows.csv",
        "audit": directory / f"{prefix}_audit.json",
        "arrays": directory / f"{prefix}_arrays.npz",
        "failure": directory / f"{prefix}_failure.json",
    }


def _atomic_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _npz_scalar(arrays, name):
    value = np.asarray(arrays[name])
    if value.ndim != 0:
        raise ValueError(f"{name} must be a scalar")
    return value.item()


def _compact_manifest(manifest):
    """Persist exact row hashes/counts without repeating every long string ID."""
    data = manifest.canonical_data()
    row_ids = data.pop("row_ids")
    data["row_counts"] = {name: len(values) for name, values in row_ids.items()}
    data["compacted_row_ids"] = True
    data["manifest_hash"] = manifest.manifest_hash
    return data


def _reconstruct_manifest(
    compact, fit_pool_row_ids, test_row_ids, preprocessing_discovery_row_ids
):
    """Rebuild the validated manifest from compact config plus persisted base rows."""
    if compact.get("compacted_row_ids") is not True:
        raise ValueError("artifact must use the Round2B compact manifest")
    pool = tuple(map(str, fit_pool_row_ids))
    test = tuple(map(str, test_row_ids))
    discovery = tuple(map(str, preprocessing_discovery_row_ids))
    counts = compact.get("row_counts", {})
    n_train = int(counts.get("official_train", -1))
    n_validation = int(counts.get("official_validation", -1))
    if n_train <= 0 or n_validation <= 0 or n_train + n_validation >= len(discovery):
        raise ValueError("compact manifest official train/validation counts are invalid")
    train_pos, validation_pos = talent_screen_split_positions(len(pool), int(compact["split_seed"]))
    screen_train = tuple(pool[index] for index in train_pos)
    screen_validation = tuple(pool[index] for index in validation_pos)
    protocol = ProtocolId(compact["protocol"])
    numeric_fit = (
        pool
        if protocol
        is ProtocolId.ALIGNED_TALENT_PCS_REPEATED_SPLIT_TWO_STAGE_OOB_V1
        else discovery[:n_train]
    )
    row_values = {
        "official_train_row_ids": discovery[:n_train],
        "official_validation_row_ids": discovery[n_train:n_train + n_validation],
        "fit_pool_row_ids": pool,
        "score_row_ids": pool,
        "screen_train_row_ids": screen_train,
        "screen_validation_row_ids": screen_validation,
        "additive_fit_row_ids": screen_train,
        "additive_calibration_row_ids": screen_validation,
        "test_row_ids": test,
        "preprocessing_discovery_row_ids": discovery,
        "numeric_imputation_fit_row_ids": numeric_fit,
    }
    excluded = {"row_hashes", "row_counts", "compacted_row_ids", "manifest_hash", "B_ep", "B_al"}
    kwargs = {key: value for key, value in compact.items() if key not in excluded}
    kwargs.update(row_values)
    kwargs["b_ep"] = int(compact["B_ep"])
    kwargs["b_al"] = int(compact["B_al"])
    manifest = TalentOobBenchmarkManifest(**kwargs)
    if manifest.manifest_hash != compact.get("manifest_hash"):
        raise ValueError("reconstructed manifest hash differs from persisted hash")
    expected_hashes = manifest.canonical_data()["row_hashes"]
    if compact.get("row_hashes") != expected_hashes:
        raise ValueError("reconstructed manifest row hashes differ from compact audit")
    expected_counts = {name: len(values) for name, values in manifest.canonical_data()["row_ids"].items()}
    if counts != expected_counts:
        raise ValueError("reconstructed manifest row counts differ from compact audit")
    return manifest


def _parameter_values(method, policy):
    if method in {MethodId.ADDITIVE_OOB, EMPIRICAL_METHOD}:
        return {"q": float(policy.gamma), "gamma": None, "lambda": None, "beta": None}
    if method is MethodId.PCS_UQ_OOB:
        return {"q": None, "gamma": float(policy.gamma), "lambda": None, "beta": None}
    if method is MethodId.PCS_UQ_PLUS_OOB:
        return {"q": None, "gamma": float(policy.gamma), "lambda": None, "beta": float(policy.beta)}
    if method is MethodId.CLEAR_PLUS_OOB:
        return {
            "q": None, "gamma": float(policy.gamma),
            "lambda": float(policy.optimal_lambda), "beta": float(policy.beta),
        }
    return {
        "q": None, "gamma": float(policy.gamma),
        "lambda": float(policy.optimal_lambda), "beta": None,
    }


def _metric_row(
    metric,
    extra,
    ratio,
    *,
    method,
    parameters,
    manifest,
    component_hashes,
    selected_center,
    selected_aleatoric,
    b_ep,
    b_al,
    timing,
    calibration_coverage,
    calibration_count,
    identity_fields,
):
    mask = COMPONENT_CONSUMPTION[method]
    return {
        "result_family": RESULT_FAMILY_BY_FAMILY[_family_for_protocol(metric.protocol)],
        "protocol": metric.protocol.value,
        "dataset": metric.dataset,
        "seed": metric.seed,
        "method": method.value,
        "alpha": metric.alpha,
        "manifest_hash": metric.manifest_hash,
        "dataset_content_hash": manifest.dataset_content_hash,
        "source_file_hashes_hash": manifest.source_file_hashes_hash,
        "test_row_hash": metric.test_row_hash,
        "center_component_hash": component_hashes["center"] if mask["shared_center"] else None,
        "epistemic_component_hash": component_hashes["epistemic"] if mask["epistemic_radius"] else None,
        "aleatoric_component_hash": component_hashes["aleatoric"] if mask["aleatoric"] else None,
        "empirical_additive_component_hash": component_hashes["empirical_additive"] if mask["empirical_single_center"] else None,
        "component_consumption_mask": json.dumps(mask, sort_keys=True, separators=(",", ":")),
        "n_test_expected": metric.n_test_expected,
        "n_test_evaluated": metric.n_test_evaluated,
        "response_range": metric.response_range,
        "normalized_metric_status": metric.normalized_metric_status.value,
        "coverage": metric.marginal_coverage,
        "mean_width": metric.mean_width,
        "median_width": metric.median_width,
        "std_width": extra["std_width"],
        "mean_width_scaled": metric.mean_width_scaled,
        "median_width_scaled": metric.median_width_scaled,
        "two_sided_pinball_loss": metric.two_sided_pinball_loss,
        "interval_score": metric.interval_score,
        "rmse": extra["rmse"],
        "calibration_coverage": calibration_coverage,
        "calibration_count": int(calibration_count),
        "calibration_status": "defined",
        "width_ratio_to_pcs_status": ratio.status.value,
        "width_ratio_to_pcs_mean": ratio.mean,
        "width_ratio_to_pcs_median": ratio.median,
        "width_ratio_to_pcs_std": ratio.std,
        "width_ratio_to_pcs_min": ratio.minimum,
        "width_ratio_to_pcs_max": ratio.maximum,
        "zero_pcs_width_count": ratio.zero_baseline_width_count,
        **parameters,
        "selected_center": selected_center,
        "selected_aleatoric": selected_aleatoric,
        "B_ep": int(b_ep),
        "B_al": int(b_al),
        **identity_fields,
        **timing,
    }


def _compare_optional(actual, expected, *, atol=1e-12, rtol=1e-12):
    if expected is None:
        return pd.isna(actual)
    return math.isclose(float(actual), float(expected), rel_tol=rtol, abs_tol=atol)


def _validate_round2_legacy_job_artifacts(
    paths,
    *,
    dataset,
    seed,
    b_ep=None,
    b_al=None,
    max_encoded_bytes=None,
):
    """Independently validate compact intervals, ratios, metrics, and identity."""
    try:
        for key in ("rows", "audit", "arrays"):
            if not Path(paths[key]).is_file():
                return False, f"missing {key}"
        audit = json.loads(Path(paths["audit"]).read_text())
        frame = pd.read_csv(paths["rows"])
        if len(frame) != 7 or tuple(frame["method"]) != METHOD_NAMES:
            return False, "result CSV must contain the canonical seven methods"
        if audit.get("status") != "ok" or audit.get("protocol") != LEGACY_OFFICIAL_TEST_PROTOCOL.value:
            return False, "audit status/protocol mismatch"
        if audit.get("dataset") != dataset or int(audit.get("seed")) != int(seed):
            return False, "audit dataset/seed mismatch"
        if set(frame["dataset"].astype(str)) != {dataset} or set(frame["seed"].astype(int)) != {int(seed)}:
            return False, "CSV dataset/seed mismatch"
        if set(frame["protocol"].astype(str)) != {LEGACY_OFFICIAL_TEST_PROTOCOL.value}:
            return False, "CSV protocol mismatch"
        if b_ep is not None and int(audit.get("B_ep")) != int(b_ep):
            return False, "B_ep mismatch"
        if b_al is not None and int(audit.get("B_al")) != int(b_al):
            return False, "B_al mismatch"
        if max_encoded_bytes is not None and int(audit.get("max_encoded_bytes")) != int(max_encoded_bytes):
            return False, "max encoded bytes mismatch"
        manifest_data = audit.get("manifest")
        if not isinstance(manifest_data, dict):
            return False, "missing full manifest"
        if manifest_data.get("compacted_row_ids") is True:
            if manifest_data.get("manifest_hash") != audit.get("manifest_hash"):
                return False, "compacted manifest hash mismatch"
            if manifest_data.get("protocol") != LEGACY_OFFICIAL_TEST_PROTOCOL.value:
                return False, "compacted manifest protocol mismatch"
            if tuple(manifest_data.get("methods", ())) != METHOD_NAMES:
                return False, "compacted manifest method mismatch"
            if int(manifest_data.get("B_ep", -1)) != int(audit.get("B_ep")) or int(manifest_data.get("B_al", -1)) != int(audit.get("B_al")):
                return False, "compacted manifest B mismatch"
            if manifest_data.get("center_config_hash") != audit.get("center_config_hash") or manifest_data.get("preprocessor_config_hash") != audit.get("preprocessor_config_hash"):
                return False, "compacted manifest config mismatch"
        elif canonical_config_hash(manifest_data) != audit.get("manifest_hash"):
            return False, "manifest hash mismatch"
        for key in (
            "manifest_hash", "dataset_content_hash", "source_file_hashes_hash",
            "test_row_hash",
        ):
            if key not in frame or frame[key].nunique(dropna=False) != 1:
                return False, f"CSV paired identity mismatch: {key}"
        for key in (
            "center_component_hash", "epistemic_component_hash",
            "aleatoric_component_hash",
        ):
            if key not in frame:
                return False, f"CSV missing component identity: {key}"
        if frame["manifest_hash"].iat[0] != audit.get("manifest_hash"):
            return False, "CSV manifest hash mismatch"
        claims = audit.get("claims", {})
        if (
            claims.get("two_stage_oob") is not True
            or claims.get("strict_response_exclusion") is not False
            or claims.get("additive_screening_reuses_calibration_labels") is not True
            or claims.get("additive_strict_conformal_theorem_claim") is not False
        ):
            return False, "scientific claim fields are invalid"
        with np.load(paths["arrays"], allow_pickle=False) as arrays:
            required = {
                "test_row_ids", "y_test", "center_test", "single_center_test",
                "manifest_hash", "test_row_hash", "dataset_content_hash",
                "source_file_hashes_hash", "center_config_hash",
                "preprocessor_config_hash", "epistemic_component_hash",
                "aleatoric_component_hash", "empirical_additive_component_hash",
            }
            for method in METHOD_NAMES:
                required.update({f"lower_{method}", f"upper_{method}", f"width_ratio_to_pcs_{method}"})
                for parameter in PARAMETERS:
                    required.update({f"param_{method}_{parameter}", f"param_{method}_{parameter}_active"})
            missing = required - set(arrays.files)
            if missing:
                return False, f"NPZ missing keys: {sorted(missing)}"
            row_ids = tuple(np.asarray(arrays["test_row_ids"]).tolist())
            test_hash = hash_row_ids(row_ids)
            if test_hash != _npz_scalar(arrays, "test_row_hash") or test_hash != audit.get("test_row_hash"):
                return False, "wrong test hash"
            if _npz_scalar(arrays, "manifest_hash") != audit.get("manifest_hash"):
                return False, "NPZ manifest hash mismatch"
            for key in ("dataset_content_hash", "source_file_hashes_hash", "center_config_hash", "preprocessor_config_hash"):
                if _npz_scalar(arrays, key) != audit.get(key):
                    return False, f"NPZ/audit {key} mismatch"
            components = audit.get("component_hashes", {})
            for npz_key, audit_key in (
                ("epistemic_component_hash", "epistemic"),
                ("aleatoric_component_hash", "aleatoric"),
                ("empirical_additive_component_hash", "empirical_additive"),
            ):
                if _npz_scalar(arrays, npz_key) != components.get(audit_key):
                    return False, f"NPZ/audit component hash mismatch: {audit_key}"
            y = np.asarray(arrays["y_test"], dtype=float)
            centers = {
                method: np.asarray(
                    arrays["single_center_test"] if method == EMPIRICAL_METHOD.value else arrays["center_test"],
                    dtype=float,
                )
                for method in METHOD_NAMES
            }
            intervals = {}
            for method in METHOD_NAMES:
                lower = np.asarray(arrays[f"lower_{method}"], dtype=float)
                upper = np.asarray(arrays[f"upper_{method}"], dtype=float)
                if lower.shape != y.shape or upper.shape != y.shape:
                    return False, f"interval length mismatch for {method}"
                if not np.isfinite(lower).all() or not np.isfinite(upper).all():
                    return False, f"nonfinite intervals for {method}"
                if np.any(upper < lower):
                    return False, f"crossed intervals for {method}"
                intervals[method] = np.column_stack([lower, upper])
            ratios = strict_pointwise_width_ratios(
                intervals,
                test_row_ids=row_ids,
                expected_test_row_hash=test_hash,
                expected_methods=METHODS,
            )
            for index, method_name in enumerate(METHOD_NAMES):
                method = MethodId(method_name)
                record, extra = strict_talent_regression_metrics(
                    y,
                    intervals[method_name],
                    centers[method_name],
                    test_row_ids=row_ids,
                    alpha=ALPHA,
                    expected_test_row_hash=test_hash,
                    protocol=LEGACY_OFFICIAL_TEST_PROTOCOL,
                    method=method,
                    dataset=dataset,
                    seed=seed,
                    manifest_hash=audit["manifest_hash"],
                )
                row = frame.iloc[index]
                expected_metrics = {
                    "coverage": record.marginal_coverage,
                    "mean_width": record.mean_width,
                    "median_width": record.median_width,
                    "std_width": extra["std_width"],
                    "mean_width_scaled": record.mean_width_scaled,
                    "median_width_scaled": record.median_width_scaled,
                    "two_sided_pinball_loss": record.two_sided_pinball_loss,
                    "interval_score": record.interval_score,
                    "rmse": extra["rmse"],
                    "width_ratio_to_pcs_mean": ratios[method].mean,
                    "width_ratio_to_pcs_median": ratios[method].median,
                    "width_ratio_to_pcs_std": ratios[method].std,
                    "width_ratio_to_pcs_min": ratios[method].minimum,
                    "width_ratio_to_pcs_max": ratios[method].maximum,
                }
                for column, expected in expected_metrics.items():
                    if not _compare_optional(row[column], expected):
                        return False, f"metric reconstruction mismatch: {method_name} {column}"
                stored_ratio = np.asarray(arrays[f"width_ratio_to_pcs_{method_name}"], dtype=float)
                if not np.allclose(stored_ratio, ratios[method].pointwise, equal_nan=True, rtol=0, atol=0):
                    return False, f"pointwise ratio reconstruction mismatch for {method_name}"
                if row["width_ratio_to_pcs_status"] != ratios[method].status.value:
                    return False, f"pointwise ratio status mismatch for {method_name}"
                if int(row["zero_pcs_width_count"]) != ratios[method].zero_baseline_width_count:
                    return False, f"zero PCS width count mismatch for {method_name}"
                params = audit["policy_parameters"][method_name]
                for parameter in PARAMETERS:
                    active = bool(_npz_scalar(arrays, f"param_{method_name}_{parameter}_active"))
                    value = float(_npz_scalar(arrays, f"param_{method_name}_{parameter}"))
                    expected = params[parameter]
                    if active != (expected is not None):
                        return False, f"parameter active flag mismatch: {method_name} {parameter}"
                    if expected is None:
                        if not math.isnan(value) or not pd.isna(row[parameter]):
                            return False, f"inactive parameter serialization mismatch: {method_name} {parameter}"
                    elif not math.isclose(value, float(expected), rel_tol=0, abs_tol=0):
                        return False, f"active parameter mismatch: {method_name} {parameter}"
        return True, "ok"
    except Exception as exc:  # validator is a resumability boundary
        return False, f"{type(exc).__name__}: {exc}"


def _validate_scalar_equal(actual, expected, label):
    if expected is None:
        if not pd.isna(actual):
            raise ValueError(f"{label} must be inactive/null")
    elif isinstance(expected, float):
        if not math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{label} mismatch")
    elif actual != expected:
        raise ValueError(f"{label} mismatch")


def validate_job_artifacts(
    paths,
    *,
    dataset,
    seed,
    b_ep=None,
    b_al=None,
    max_encoded_bytes=None,
    inventory_report=None,
    inventory_record=None,
    n_jobs=None,
    smoke=None,
    allow_candidate_failures_smoke=False,
):
    """Reconstruct and validate every scientific field in a Round2B job."""
    try:
        if Path(paths["failure"]).is_file():
            return False, "failure marker coexists with job artifacts"
        for key in ("rows", "audit", "arrays"):
            if not Path(paths[key]).is_file():
                return False, f"missing {key}"
        audit = json.loads(Path(paths["audit"]).read_text())
        if not isinstance(audit, dict):
            return False, "audit JSON is not an object"
        if (
            audit.get("artifact_schema_id") is None
            and inventory_report is None and inventory_record is None
            and n_jobs is None and smoke is None
        ):
            return _validate_round2_legacy_job_artifacts(
                paths, dataset=dataset, seed=seed, b_ep=b_ep, b_al=b_al,
                max_encoded_bytes=max_encoded_bytes,
            )
        if (
            audit.get("protocol_family") is None
            and audit.get("protocol")
            == ProtocolId.ALIGNED_TALENT_OFFICIAL_TEST_TWO_STAGE_OOB_V1.value
        ):
            return _validate_round2_legacy_job_artifacts(
                paths, dataset=dataset, seed=seed, b_ep=b_ep, b_al=b_al,
                max_encoded_bytes=max_encoded_bytes,
            )
        protocol_family = audit.get("protocol_family")
        if protocol_family not in PROTOCOL_FAMILIES:
            return False, "unknown or missing protocol family"
        protocol = PROTOCOL_BY_FAMILY[protocol_family]
        frame = pd.read_csv(paths["rows"])
        if len(frame) != len(METHODS) or tuple(frame.get("method", ())) != METHOD_NAMES:
            return False, "result CSV must contain the canonical seven methods"
        if audit.get("status") != "ok" or audit.get("protocol") != protocol.value:
            return False, "audit status/protocol mismatch"
        if set(frame["protocol"].astype(str)) != {protocol.value}:
            return False, "CSV protocol mismatch"
        if set(frame["result_family"].astype(str)) != {
            RESULT_FAMILY_BY_FAMILY[protocol_family]
        }:
            return False, "CSV result family mismatch"
        if audit.get("artifact_schema_id") != ARTIFACT_SCHEMA_ID or audit.get("artifact_generation_id") != ARTIFACT_GENERATION_ID:
            return False, "artifact schema/generation mismatch"
        if audit.get("dataset") != dataset or int(audit.get("seed", -1)) != int(seed):
            return False, "audit dataset/seed mismatch"
        if b_ep is not None and int(audit.get("B_ep", -1)) != int(b_ep):
            return False, "B_ep mismatch"
        if b_al is not None and int(audit.get("B_al", -1)) != int(b_al):
            return False, "B_al mismatch"
        if n_jobs is not None and int(audit.get("n_jobs", -1)) != int(n_jobs):
            return False, "n_jobs mismatch"
        if max_encoded_bytes is not None and int(audit.get("max_encoded_bytes", -1)) != int(max_encoded_bytes):
            return False, "max encoded bytes mismatch"
        if smoke is not None and audit.get("smoke", {}).get("enabled") is not bool(smoke):
            return False, "smoke state mismatch"
        if audit.get("smoke", {}).get("allow_candidate_failures") is not bool(allow_candidate_failures_smoke):
            return False, "candidate failure relaxation mismatch"

        if inventory_report is not None:
            if audit.get("inventory_hash") != inventory_report.get("inventory_hash"):
                return False, "inventory hash mismatch"
        if inventory_record is not None:
            if audit.get("dataset_inventory_record_hash") != inventory_record.get("dataset_inventory_record_hash"):
                return False, "dataset inventory record hash mismatch"
            if audit.get("source_file_hashes") != inventory_record.get("file_hashes_sha256"):
                return False, "source hashes mismatch inventory"
            if audit.get("inventory_preprocessing_identity_hash") != inventory_record.get("preprocessing_identity_hash"):
                return False, "preprocessing identity mismatch inventory"

        expected_code = code_bundle_identity()
        if audit.get("code_bundle") != expected_code or audit.get("code_bundle_hash") != expected_code["hash"]:
            return False, "code bundle identity mismatch"
        expected_science = frozen_scientific_protocol_config(
            n_jobs=int(audit["n_jobs"]), protocol_family=protocol_family
        )
        if audit.get("scientific_protocol_config") != expected_science:
            return False, "scientific protocol config mismatch"
        if audit.get("scientific_protocol_config_hash") != canonical_config_hash(expected_science):
            return False, "scientific protocol config hash mismatch"
        execution = audit.get("execution_config")
        if not isinstance(execution, dict) or canonical_config_hash(execution) != audit.get("execution_config_hash"):
            return False, "execution config hash mismatch"
        if execution.get("dependency_versions") != dependency_versions():
            return False, "dependency version identity mismatch"
        if (
            execution.get("center_storage_mode") != CENTER_STORAGE_MODE
            or execution.get("aleatoric_storage_mode") != ALEATORIC_STORAGE_MODE
        ):
            return False, "model-discarding execution mode mismatch"
        storage = audit.get("model_storage", {})
        expected_storage = {
            "center_storage_mode": CENTER_STORAGE_MODE,
            "center_fit_count": int(audit["B_ep"]),
            "retained_center_model_count": 0,
            "aleatoric_storage_mode": ALEATORIC_STORAGE_MODE,
            "aleatoric_fit_count": 3 * int(audit["B_al"]),
            "retained_aleatoric_model_count": 0,
            "prediction_arrays_in_ram": True,
            "memmap_used": False,
        }
        if storage != expected_storage:
            return False, "model-discarding runtime audit mismatch"
        claims = audit.get("claims", {})
        if (
            claims.get("model_discarding_equivalence_satisfied") is not True
            or claims.get("memmap_required_for_talent100") is not False
        ):
            return False, "model-discarding scientific gate mismatch"
        for label, value in audit.get("component_hashes", {}).items():
            if not isinstance(value, str) or re.fullmatch(r"sha256:[0-9a-f]{64}", value) is None:
                return False, f"noncanonical component hash: {label}"

        with np.load(paths["arrays"], allow_pickle=False) as arrays:
            required = {
                "fit_pool_row_ids", "test_row_ids", "preprocessing_discovery_row_ids",
                "y_test", "center_test", "single_center_test",
                "empirical_calibration_row_ids", "empirical_y_calibration",
                "empirical_center_calibration", "empirical_calibration_scores",
                "empirical_calibration_rank", "empirical_calibration_attainable",
            }
            for method in METHOD_NAMES:
                required.update({
                    f"lower_{method}", f"upper_{method}", f"width_ratio_to_pcs_{method}",
                    f"calibration_covered_{method}", f"component_consumption_mask_{method}",
                })
                for parameter in PARAMETERS:
                    required.update({f"param_{method}_{parameter}", f"param_{method}_{parameter}_active"})
            missing = required - set(arrays.files)
            if missing:
                return False, f"NPZ missing keys: {sorted(missing)}"
            fit_ids = tuple(map(str, np.asarray(arrays["fit_pool_row_ids"]).tolist()))
            test_ids = tuple(map(str, np.asarray(arrays["test_row_ids"]).tolist()))
            discovery_ids = tuple(
                map(str, np.asarray(arrays["preprocessing_discovery_row_ids"]).tolist())
            )
            manifest = _reconstruct_manifest(
                audit.get("manifest", {}), fit_ids, test_ids, discovery_ids
            )
            if manifest.manifest_hash != audit.get("manifest_hash"):
                return False, "reconstructed manifest/audit hash mismatch"
            if (
                manifest.preprocessor_config["provenance"].get("role_transform_hash")
                != audit.get("role_preprocessing_hash")
            ):
                return False, "manifest/audit role preprocessing hash mismatch"
            if inventory_record is not None:
                expected_role = inventory_record.get("protocol_feasibility", {}).get(
                    protocol_family, {}
                ).get(str(seed), {})
                if expected_role and expected_role.get("role_transform_hash") != audit.get(
                    "role_preprocessing_hash"
                ):
                    return False, "role preprocessing hash mismatch inventory"
            identity_checks = {
                "dataset_name": dataset,
                "split_seed": int(seed),
                "inventory_hash": audit.get("inventory_hash"),
                "dataset_inventory_record_hash": audit.get("dataset_inventory_record_hash"),
                "scientific_protocol_config_hash": audit.get("scientific_protocol_config_hash"),
                "code_bundle_hash": audit.get("code_bundle_hash"),
            }
            for attribute, expected in identity_checks.items():
                if getattr(manifest, attribute) != expected:
                    return False, f"manifest {attribute} mismatch"
            for key in (
                "inventory_hash", "dataset_inventory_record_hash",
                "inventory_preprocessing_identity_hash", "scientific_protocol_config_hash",
                "role_preprocessing_hash",
                "execution_config_hash", "artifact_schema_id", "artifact_generation_id",
                "code_bundle_hash", "selected_center_config_hash", "selected_aleatoric_config_hash",
                "smoke_enabled", "forced_aleatoric_oob_coverage",
            ):
                expected = (
                    audit.get("smoke", {}).get(
                        "enabled" if key == "smoke_enabled" else "forced_aleatoric_oob_coverage"
                    )
                    if key in {"smoke_enabled", "forced_aleatoric_oob_coverage"}
                    else audit.get(key)
                )
                if key not in arrays.files or _npz_scalar(arrays, key) != expected:
                    return False, f"NPZ/audit identity mismatch: {key}"
            for npz_key, audit_key in (
                ("epistemic_component_hash", "epistemic"),
                ("aleatoric_component_hash", "aleatoric"),
                ("empirical_additive_component_hash", "empirical_additive"),
            ):
                if npz_key not in arrays.files or _npz_scalar(arrays, npz_key) != audit["component_hashes"][audit_key]:
                    return False, f"NPZ/audit component hash mismatch: {audit_key}"
            counts = audit.get("counts", {})
            expected_counts = {
                "official_train": len(manifest.official_train_row_ids),
                "official_validation": len(manifest.official_validation_row_ids),
                "fit_pool": len(fit_ids), "score": len(fit_ids),
                "screen_train": len(manifest.screen_train_row_ids),
                "screen_validation": len(manifest.screen_validation_row_ids),
                "additive_fit": len(manifest.additive_fit_row_ids),
                "additive_calibration": len(manifest.additive_calibration_row_ids),
                "numeric_imputation_fit": len(manifest.numeric_imputation_fit_row_ids),
                "test_expected": len(test_ids), "test_evaluated": len(test_ids),
            }
            for key, expected in expected_counts.items():
                if int(counts.get(key, -1)) != expected:
                    return False, f"audit row count mismatch: {key}"
            for key, expected in (
                ("fit_pool_row_hash", manifest.fit_pool_row_hash),
                ("score_row_hash", manifest.score_row_hash),
                ("test_row_hash", manifest.test_row_hash),
            ):
                if audit.get(key) != expected:
                    return False, f"audit row hash mismatch: {key}"

            center_expected = build_center_candidates(n_jobs=int(audit["n_jobs"]))
            _validate_screen_records(audit.get("center_screening", ()), center_expected, label="center", allow_errors=allow_candidate_failures_smoke)
            aleatoric_expected = build_aleatoric_candidates(
                talent_rng_substreams(int(seed))["aleatoric_screen"], n_jobs=int(audit["n_jobs"])
            )
            _validate_screen_records(audit.get("aleatoric_screening", ()), aleatoric_expected, label="aleatoric", allow_errors=allow_candidate_failures_smoke)
            center_records = audit["center_screening"]
            best_center = max((record for record in center_records if record["status"] == "ok"), key=lambda record: (record["score"], -record["candidate_order"]))
            if audit.get("selected_center") != best_center["candidate"] or not math.isclose(float(audit.get("selected_center_r2")), float(best_center["score"])):
                return False, "selected center name/score mismatch"
            aleatoric_records = audit["aleatoric_screening"]
            best_aleatoric = min((record for record in aleatoric_records if record["status"] == "ok"), key=lambda record: (record["score"], record["candidate_order"]))
            if audit.get("selected_aleatoric") != best_aleatoric["candidate"] or not math.isclose(float(audit.get("selected_aleatoric_rmse")), float(best_aleatoric["score"])):
                return False, "selected aleatoric name/score mismatch"
            if canonical_config_hash(audit["selected_center_template"]) != audit.get("selected_center_config_hash"):
                return False, "selected center config hash mismatch"
            if canonical_config_hash(audit["selected_aleatoric_template"]) != audit.get("selected_aleatoric_config_hash"):
                return False, "selected aleatoric config hash mismatch"

            empirical = audit.get("empirical_additive", {})
            cal_ids = tuple(map(str, np.asarray(arrays["empirical_calibration_row_ids"]).tolist()))
            if cal_ids != manifest.additive_calibration_row_ids:
                return False, "empirical calibration row membership/order mismatch"
            y_cal = np.asarray(arrays["empirical_y_calibration"], dtype=float)
            center_cal = np.asarray(arrays["empirical_center_calibration"], dtype=float)
            scores = np.asarray(arrays["empirical_calibration_scores"], dtype=float)
            if y_cal.shape != center_cal.shape or scores.shape != y_cal.shape or not np.array_equal(scores, np.abs(y_cal - center_cal)):
                return False, "empirical calibration scores mismatch"
            order = exact_conformal_order(len(scores), ALPHA)
            if not order.attainable:
                return False, "empirical calibration rank is unattainable"
            q = float(np.sort(scores)[order.rank - 1])
            if int(_npz_scalar(arrays, "empirical_calibration_rank")) != order.rank or bool(_npz_scalar(arrays, "empirical_calibration_attainable")) is not True:
                return False, "empirical rank/attainability mismatch"
            if int(empirical.get("calibration_count", -1)) != order.count or int(empirical.get("calibration_rank", -1)) != order.rank or empirical.get("calibration_attainable") is not True or not math.isclose(float(empirical.get("q")), q, rel_tol=0, abs_tol=0):
                return False, "empirical audit q/rank/count mismatch"
            if empirical.get("fit_count") != 1 or empirical.get("uses_bootstrap") is not False or empirical.get("uses_ensemble") is not False or empirical.get("uses_oob_artifact") is not False:
                return False, "empirical single-fit consumption claim mismatch"
            if empirical.get("selected_template_config") != empirical.get("fitted_clone_config") or empirical.get("selected_template_config") != audit.get("selected_center_template"):
                return False, "empirical template/fitted-clone deep config mismatch"
            if empirical.get("fit_row_hash") != hash_row_ids(manifest.additive_fit_row_ids) or empirical.get("calibration_row_hash") != hash_row_ids(cal_ids):
                return False, "empirical fit/calibration row hash mismatch"

            y = np.asarray(arrays["y_test"], dtype=float)
            shared_center = np.asarray(arrays["center_test"], dtype=float)
            single_center = np.asarray(arrays["single_center_test"], dtype=float)
            if y.shape != (len(test_ids),) or shared_center.shape != y.shape or single_center.shape != y.shape:
                return False, "test target/center shape mismatch"
            intervals = {}
            for method_name in METHOD_NAMES:
                lower = np.asarray(arrays[f"lower_{method_name}"], dtype=float)
                upper = np.asarray(arrays[f"upper_{method_name}"], dtype=float)
                if lower.shape != y.shape or upper.shape != y.shape or not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(upper < lower):
                    return False, f"invalid intervals for {method_name}"
                intervals[method_name] = np.column_stack([lower, upper])
            empirical_bounds = intervals[EMPIRICAL_METHOD.value]
            if not np.array_equal(empirical_bounds[:, 0], single_center - q) or not np.array_equal(empirical_bounds[:, 1], single_center + q):
                return False, "empirical test bounds are not exactly center plus/minus q"
            ratios = strict_pointwise_width_ratios(
                intervals, test_row_ids=test_ids, expected_test_row_hash=manifest.test_row_hash,
                expected_methods=METHODS,
            )

            reconstructed_rows = []
            for index, method in enumerate(METHODS):
                method_name = method.value
                center = single_center if method is EMPIRICAL_METHOD else shared_center
                metric, extra = strict_talent_regression_metrics(
                    y, intervals[method_name], center, test_row_ids=test_ids, alpha=ALPHA,
                    expected_test_row_hash=manifest.test_row_hash, protocol=protocol,
                    method=method, dataset=dataset, seed=seed, manifest_hash=manifest.manifest_hash,
                )
                covered = np.asarray(arrays[f"calibration_covered_{method_name}"])
                if covered.ndim != 1 or covered.dtype.kind != "b" or len(covered) == 0:
                    return False, f"invalid calibration covered bits for {method_name}"
                calibration_coverage = float(np.mean(covered))
                diagnostic = audit.get("calibration_diagnostics", {}).get(method_name, {})
                if int(diagnostic.get("count", -1)) != len(covered) or not math.isclose(float(diagnostic.get("coverage")), calibration_coverage, rel_tol=0, abs_tol=0) or diagnostic.get("status") != "defined":
                    return False, f"calibration diagnostic mismatch for {method_name}"
                if diagnostic.get("covered_bits_hash") != _array_hash((f"covered_{method_name}", covered)):
                    return False, f"calibration covered-bit hash mismatch for {method_name}"
                if method is EMPIRICAL_METHOD and not np.array_equal(covered, (y_cal >= center_cal - q) & (y_cal <= center_cal + q)):
                    return False, "empirical calibration covered bits mismatch"
                mask_text = json.dumps(COMPONENT_CONSUMPTION[method], sort_keys=True, separators=(",", ":"))
                if _npz_scalar(arrays, f"component_consumption_mask_{method_name}") != mask_text or audit.get("component_consumption", {}).get(method_name) != COMPONENT_CONSUMPTION[method]:
                    return False, f"component consumption mask mismatch for {method_name}"
                row = frame.iloc[index]
                expected = {
                    "result_family": RESULT_FAMILY_BY_FAMILY[protocol_family],
                    "protocol": protocol.value, "dataset": dataset,
                    "seed": int(seed), "method": method_name, "alpha": float(ALPHA),
                    "manifest_hash": manifest.manifest_hash,
                    "dataset_content_hash": manifest.dataset_content_hash,
                    "source_file_hashes_hash": manifest.source_file_hashes_hash,
                    "test_row_hash": manifest.test_row_hash,
                    "n_test_expected": len(test_ids), "n_test_evaluated": len(test_ids),
                    "response_range": metric.response_range,
                    "normalized_metric_status": metric.normalized_metric_status.value,
                    "coverage": metric.marginal_coverage, "mean_width": metric.mean_width,
                    "median_width": metric.median_width, "std_width": extra["std_width"],
                    "mean_width_scaled": metric.mean_width_scaled, "median_width_scaled": metric.median_width_scaled,
                    "two_sided_pinball_loss": metric.two_sided_pinball_loss,
                    "interval_score": metric.interval_score, "rmse": extra["rmse"],
                    "calibration_coverage": calibration_coverage, "calibration_count": len(covered),
                    "calibration_status": "defined", "width_ratio_to_pcs_status": ratios[method].status.value,
                    "width_ratio_to_pcs_mean": ratios[method].mean, "width_ratio_to_pcs_median": ratios[method].median,
                    "width_ratio_to_pcs_std": ratios[method].std, "width_ratio_to_pcs_min": ratios[method].minimum,
                    "width_ratio_to_pcs_max": ratios[method].maximum,
                    "zero_pcs_width_count": ratios[method].zero_baseline_width_count,
                    "selected_center": audit["selected_center"], "selected_aleatoric": audit["selected_aleatoric"],
                    "B_ep": int(audit["B_ep"]), "B_al": int(audit["B_al"]),
                    "inventory_hash": audit["inventory_hash"],
                    "dataset_inventory_record_hash": audit["dataset_inventory_record_hash"],
                    "inventory_preprocessing_identity_hash": audit["inventory_preprocessing_identity_hash"],
                    "role_preprocessing_hash": audit["role_preprocessing_hash"],
                    "scientific_protocol_config_hash": audit["scientific_protocol_config_hash"],
                    "execution_config_hash": audit["execution_config_hash"],
                    "artifact_schema_id": ARTIFACT_SCHEMA_ID, "artifact_generation_id": ARTIFACT_GENERATION_ID,
                    "code_bundle_hash": audit["code_bundle_hash"],
                    "selected_center_config_hash": audit["selected_center_config_hash"],
                    "selected_aleatoric_config_hash": audit["selected_aleatoric_config_hash"],
                    "smoke_enabled": audit["smoke"]["enabled"],
                    "forced_aleatoric_oob_coverage": audit["smoke"]["forced_aleatoric_oob_coverage"],
                    "component_consumption_mask": mask_text,
                }
                mask = COMPONENT_CONSUMPTION[method]
                expected.update({
                    "center_component_hash": audit["component_hashes"]["center"] if mask["shared_center"] else None,
                    "epistemic_component_hash": audit["component_hashes"]["epistemic"] if mask["epistemic_radius"] else None,
                    "aleatoric_component_hash": audit["component_hashes"]["aleatoric"] if mask["aleatoric"] else None,
                    "empirical_additive_component_hash": audit["component_hashes"]["empirical_additive"] if mask["empirical_single_center"] else None,
                })
                params = audit.get("policy_parameters", {}).get(method_name, {})
                for parameter in PARAMETERS:
                    active = bool(_npz_scalar(arrays, f"param_{method_name}_{parameter}_active"))
                    stored = float(_npz_scalar(arrays, f"param_{method_name}_{parameter}"))
                    value = params.get(parameter)
                    if active != (value is not None) or (value is None and not math.isnan(stored)) or (value is not None and stored != float(value)):
                        return False, f"NPZ parameter mismatch: {method_name} {parameter}"
                    expected[parameter] = value
                for column, value in expected.items():
                    if column not in frame:
                        return False, f"CSV missing scientific field: {column}"
                    _validate_scalar_equal(row[column], value, f"CSV {method_name} {column}")
                for timing in ("calibration_seconds", "prediction_seconds"):
                    if timing not in frame or not math.isfinite(float(row[timing])) or float(row[timing]) < 0:
                        return False, f"invalid timing field: {method_name} {timing}"
                stored_ratio = np.asarray(arrays[f"width_ratio_to_pcs_{method_name}"], dtype=float)
                if not np.array_equal(stored_ratio, ratios[method].pointwise, equal_nan=True):
                    return False, f"pointwise width ratio mismatch for {method_name}"
                reconstructed_rows.append((row, expected))

            pcs_values = reconstructed_rows[METHODS.index(MethodId.PCS_UQ_OOB)][1]
            for row, expected in reconstructed_rows:
                for metric_name in ("coverage", "mean_width", "median_width", "std_width", "two_sided_pinball_loss", "interval_score", "rmse", "calibration_coverage"):
                    baseline = float(pcs_values[metric_name])
                    value = float(expected[metric_name])
                    _validate_scalar_equal(row[f"{metric_name}_difference_to_pcs"], value - baseline, f"paired difference {metric_name}")
                    ratio = None if baseline == 0 else value / baseline
                    status = "undefined_zero_pcs_denominator" if baseline == 0 else "defined"
                    _validate_scalar_equal(row[f"{metric_name}_ratio_to_pcs"], ratio, f"paired ratio {metric_name}")
                    _validate_scalar_equal(row[f"{metric_name}_ratio_to_pcs_status"], status, f"paired ratio status {metric_name}")
        return True, "ok"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _run_job(
    dataset_directory,
    *,
    seed,
    paths,
    b_ep,
    b_al,
    n_jobs,
    max_encoded_bytes,
    smoke,
    inventory_report,
    inventory_record,
    allow_candidate_failures_smoke=False,
    protocol_family=MAIN_PROTOCOL_FAMILY,
):
    started = time.perf_counter()
    phase_times = {}
    phase = time.perf_counter()
    raw_data = load_talent_regression_dataset(
        dataset_directory,
        materialize_encoded=False,
        max_encoded_bytes=int(max_encoded_bytes),
    )
    rows = make_talent_rows(raw_data, seed, protocol_family=protocol_family)
    data = transform_talent_regression_dataset(
        raw_data,
        numeric_imputation_fit_row_ids=rows.numeric_imputation_fit_row_ids,
        imputation_scope=(
            "main_outer_80_percent"
            if protocol_family == MAIN_PROTOCOL_FAMILY
            else "official_train_sensitivity"
        ),
        materialize_encoded=True,
    )
    role_inventory = inventory_record.get("protocol_feasibility", {}).get(
        protocol_family, {}
    ).get(str(seed))
    if role_inventory is not None:
        if (
            role_inventory.get("role_transform_hash")
            != data.preprocessing_provenance["role_transform_hash"]
        ):
            raise ValueError("role-aware preprocessing hash differs from inventory")
        if (
            role_inventory.get("numeric_imputation_fit_row_hash")
            != hash_row_ids(rows.numeric_imputation_fit_row_ids)
        ):
            raise ValueError("numeric imputation fit rows differ from inventory")
    X_all = np.vstack([data.train.X, data.val.X, data.test.X])
    y_all = np.concatenate([data.train.y, data.val.y, data.test.y])
    X_pool, y_pool = X_all[rows.fit_pool_positions], y_all[rows.fit_pool_positions]
    X_test, y_test = X_all[rows.test_positions], y_all[rows.test_positions]
    source_hashes = current_source_hashes(data.directory)
    if source_hashes != inventory_record["file_hashes_sha256"]:
        raise ValueError("current source hashes changed after inventory binding")
    scientific_config = frozen_scientific_protocol_config(
        n_jobs=n_jobs, protocol_family=protocol_family
    )
    code_identity = code_bundle_identity()
    phase_times["load_preprocess_split_seconds"] = time.perf_counter() - phase

    phase = time.perf_counter()
    center_screen = screen_center_candidates(
        build_center_candidates(n_jobs=n_jobs),
        X_pool[rows.screen_train_positions],
        y_pool[rows.screen_train_positions],
        X_pool[rows.screen_validation_positions],
        y_pool[rows.screen_validation_positions],
    )
    _validate_screen_records(
        center_screen.records,
        scientific_config["center_candidates"],
        label="center",
        allow_errors=bool(smoke and allow_candidate_failures_smoke),
    )
    phase_times["center_screen_seconds"] = time.perf_counter() - phase
    manifest = make_manifest(
        data,
        rows,
        center_screen,
        seed=seed,
        b_ep=b_ep,
        b_al=b_al,
        n_jobs=n_jobs,
        max_encoded_bytes=max_encoded_bytes,
        source_hashes=source_hashes,
        inventory_hash=inventory_report["inventory_hash"],
        dataset_inventory_record_hash=inventory_record["dataset_inventory_record_hash"],
        scientific_config=scientific_config,
        code_bundle_hash=code_identity["hash"],
        protocol_family=protocol_family,
    )

    phase = time.perf_counter()
    empirical = fit_empirical_additive(
        center_screen.selected_template, X_pool, y_pool, X_test, rows, alpha=ALPHA
    )
    if empirical.fit_count != 1:
        raise AssertionError("empirical additive did not fit exactly one clone")
    phase_times["empirical_additive_seconds"] = time.perf_counter() - phase

    substreams = talent_rng_substreams(seed)
    phase = time.perf_counter()
    selected_template_config = _model_config(center_screen.selected_template)
    shared_center_template = clone(center_screen.selected_template)
    if _model_config(shared_center_template) != selected_template_config:
        raise AssertionError("shared center clone deep config differs from screened winner")
    bundle = fit_shared_epistemic_oob_bundle(
        X_pool,
        y_pool,
        X_test,
        center_estimator=shared_center_template,
        alpha=ALPHA,
        n_bootstraps=int(b_ep),
        seed=substreams["epistemic_bootstrap"],
        manifest=manifest,
        storage_mode=CENTER_STORAGE_MODE,
    )
    if bundle.center_fit_count != int(b_ep):
        raise AssertionError("shared center bundle did not fit exactly B_ep clones")
    if bundle.storage_mode != CENTER_STORAGE_MODE or bundle.fitted_center_models:
        raise AssertionError("shared center fitted models were retained")
    phase_times["shared_bundle_seconds"] = time.perf_counter() - phase

    augmented = np.column_stack([X_pool, bundle.center_train_oob])
    phase = time.perf_counter()
    aleatoric_screen = screen_aleatoric_candidates(
        build_aleatoric_candidates(substreams["aleatoric_screen"], n_jobs=n_jobs),
        augmented[rows.screen_train_positions],
        bundle.shared_residual_train[rows.screen_train_positions],
        augmented[rows.screen_validation_positions],
        bundle.shared_residual_train[rows.screen_validation_positions],
    )
    _validate_screen_records(
        aleatoric_screen.records,
        build_aleatoric_candidates(substreams["aleatoric_screen"], n_jobs=n_jobs),
        label="aleatoric",
        allow_errors=bool(smoke and allow_candidate_failures_smoke),
    )
    phase_times["aleatoric_screen_seconds"] = time.perf_counter() - phase
    forced_coverage = bool(smoke and int(b_al) < 20)
    phase = time.perf_counter()
    shared_aleatoric = fit_shared_aleatoric(
        aleatoric_screen,
        X_pool,
        X_test,
        bundle,
        b_al=b_al,
        seed=seed,
        n_jobs=n_jobs,
        ensure_oob_coverage=forced_coverage,
        storage_mode=ALEATORIC_STORAGE_MODE,
    )
    if shared_aleatoric.fit_count != 3 * int(b_al):
        raise AssertionError("shared aleatoric collection did not fit exactly 3*B_al models")
    if (
        shared_aleatoric.storage_mode != ALEATORIC_STORAGE_MODE
        or shared_aleatoric.retained_model_count != 0
    ):
        raise AssertionError("shared aleatoric fitted models were retained")
    phase_times["aleatoric_fit_predict_seconds"] = time.perf_counter() - phase

    policies = {}
    intervals = {}
    timings = {}

    def evaluate(method, policy):
        began = time.perf_counter()
        policy.calibrate_oob_from_bundle(
            y_pool,
            bundle,
            aleatoric=shared_aleatoric.pool if method in CLEAR_METHODS else None,
        )
        calibration_seconds = time.perf_counter() - began
        began = time.perf_counter()
        bounds = policy.predict_from_bundle(
            bundle,
            aleatoric=shared_aleatoric.test if method in CLEAR_METHODS else None,
        )
        policies[method] = policy
        intervals[method] = np.asarray(bounds, dtype=float)
        timings[method] = {
            "calibration_seconds": calibration_seconds,
            "prediction_seconds": time.perf_counter() - began,
        }

    phase = time.perf_counter()
    evaluate(MethodId.ADDITIVE_OOB, RegressionUQ(method="additive", alpha=ALPHA))
    evaluate(MethodId.PCS_UQ_OOB, RegressionUQ(method="pcs", alpha=ALPHA, gamma_min=1.0))
    evaluate(
        MethodId.PCS_UQ_PLUS_OOB,
        RegressionUQ(method="pcs-plus", alpha=ALPHA, gamma_min=1.0, beta_grid_size=21),
    )
    evaluate(MethodId.CLEAR_OOB, shared_aleatoric.producer)
    evaluate(
        MethodId.CLEAR_PLUS_OOB,
        RegressionUQ(method="clear-plus", alpha=ALPHA, lambda_grid=LAMBDA_GRID, beta_grid_size=21),
    )
    evaluate(MethodId.CLEAR_ALEATORIC_OOB, RegressionUQ(method="clear-aleatoric", alpha=ALPHA))
    policies[EMPIRICAL_METHOD] = empirical.policy
    intervals[EMPIRICAL_METHOD] = empirical.intervals
    timings[EMPIRICAL_METHOD] = {
        "calibration_seconds": phase_times["empirical_additive_seconds"],
        "prediction_seconds": 0.0,
    }
    phase_times["seven_policy_seconds"] = time.perf_counter() - phase

    # Restore the production-time literal component and beta-zero assertions.
    for method, policy in policies.items():
        if method is not EMPIRICAL_METHOD and policy.shared_component_bundle_ is not bundle:
            raise AssertionError(f"{method.value} did not retain the literal shared bundle")
    for method in (MethodId.PCS_UQ_OOB, MethodId.PCS_UQ_PLUS_OOB):
        if policies[method].external_components_calib_["epistemic"]["median"] is not bundle.center_train_oob:
            raise AssertionError(f"{method.value} did not consume the literal OOB center")
    for method in CLEAR_METHODS:
        policy = policies[method]
        for key in ("lower", "median", "upper"):
            if policy.external_components_calib_["aleatoric"][key] is not shared_aleatoric.pool[key]:
                raise AssertionError(f"{method.value} pool aleatoric component identity changed")
            if policy.external_components_predict_["aleatoric"][key] is not shared_aleatoric.test[key]:
                raise AssertionError(f"{method.value} test aleatoric component identity changed")
    beta_zero_equivalence = {"pcs_plus": None, "clear_plus": None}
    if policies[MethodId.PCS_UQ_PLUS_OOB].beta == 0.0:
        beta_zero_equivalence["pcs_plus"] = bool(np.array_equal(intervals[MethodId.PCS_UQ_OOB], intervals[MethodId.PCS_UQ_PLUS_OOB]))
        if not beta_zero_equivalence["pcs_plus"]:
            raise AssertionError("PCS+ beta-zero intervals are not bitwise PCS intervals")
    if policies[MethodId.CLEAR_PLUS_OOB].beta == 0.0:
        beta_zero_equivalence["clear_plus"] = bool(np.array_equal(intervals[MethodId.CLEAR_OOB], intervals[MethodId.CLEAR_PLUS_OOB]))
        if not beta_zero_equivalence["clear_plus"]:
            raise AssertionError("CLEAR+ beta-zero intervals are not bitwise CLEAR intervals")

    calibration_intervals = {}
    calibration_covered = {}
    for method in METHODS:
        if method is EMPIRICAL_METHOD:
            bounds = np.column_stack([
                empirical.center_calibration - empirical.q,
                empirical.center_calibration + empirical.q,
            ])
            target = y_pool[rows.screen_validation_positions]
        elif method is MethodId.ADDITIVE_OOB:
            bounds = policies[method].predict_from_center(bundle.center_train_oob)
            target = y_pool
        elif method in {MethodId.PCS_UQ_OOB, MethodId.PCS_UQ_PLUS_OOB}:
            bounds = policies[method].predict_from_components(bundle.epistemic_components("train_oob"))
            target = y_pool
        else:
            bounds = policies[method].predict_from_components(
                bundle.epistemic_components("train_oob"), shared_aleatoric.pool
            )
            target = y_pool
        calibration_intervals[method] = np.asarray(bounds, dtype=float)
        calibration_covered[method] = np.asarray(
            (target >= bounds[:, 0]) & (target <= bounds[:, 1]), dtype=bool
        )

    ratio_results = strict_pointwise_width_ratios(
        intervals,
        test_row_ids=rows.test_row_ids,
        expected_test_row_hash=manifest.test_row_hash,
        expected_methods=METHODS,
    )
    component_hashes = {
        "center": _canonical_sha256(bundle.component_hashes["center"]),
        "epistemic": _canonical_sha256(bundle.component_hashes["epistemic"]),
        "shared_residual_train": _canonical_sha256(bundle.component_hashes["shared_residual_train"]),
        "bundle_config": _canonical_sha256(bundle.config_hash),
        "aleatoric": _canonical_sha256(shared_aleatoric.component_hash),
        "empirical_additive": _canonical_sha256(empirical.component_hash),
    }
    parameters = {
        method.value: _parameter_values(method, policies[method]) for method in METHODS
    }
    selected_center_config = _model_config(center_screen.selected_template)
    selected_aleatoric_config = _model_config(aleatoric_screen.selected_template)
    selected_center_config_hash = canonical_config_hash(selected_center_config)
    selected_aleatoric_config_hash = canonical_config_hash(selected_aleatoric_config)
    execution_config = {
        "n_jobs": int(n_jobs), "max_encoded_bytes": int(max_encoded_bytes),
        "smoke": bool(smoke), "forced_aleatoric_oob_coverage": forced_coverage,
        "allow_candidate_failures_smoke": bool(allow_candidate_failures_smoke),
        "center_storage_mode": bundle.storage_mode,
        "aleatoric_storage_mode": shared_aleatoric.storage_mode,
        "dependency_versions": dependency_versions(),
    }
    execution_config_hash = canonical_config_hash(execution_config)
    identity_fields = {
        "inventory_hash": manifest.inventory_hash,
        "dataset_inventory_record_hash": manifest.dataset_inventory_record_hash,
        "inventory_preprocessing_identity_hash": inventory_record["preprocessing_identity_hash"],
        "role_preprocessing_hash": data.preprocessing_provenance["role_transform_hash"],
        "scientific_protocol_config_hash": manifest.scientific_protocol_config_hash,
        "execution_config_hash": execution_config_hash,
        "artifact_schema_id": ARTIFACT_SCHEMA_ID,
        "artifact_generation_id": ARTIFACT_GENERATION_ID,
        "code_bundle_hash": manifest.code_bundle_hash,
        "selected_center_config_hash": selected_center_config_hash,
        "selected_aleatoric_config_hash": selected_aleatoric_config_hash,
        "smoke_enabled": bool(smoke),
        "forced_aleatoric_oob_coverage": forced_coverage,
    }
    records = []
    metric_rows = []
    for method in METHODS:
        center = empirical.center_test if method is EMPIRICAL_METHOD else bundle.center_test
        record, extra = strict_talent_regression_metrics(
            y_test,
            intervals[method],
            center,
            test_row_ids=rows.test_row_ids,
            alpha=ALPHA,
            expected_test_row_hash=manifest.test_row_hash,
            protocol=PROTOCOL_BY_FAMILY[protocol_family],
            method=method,
            dataset=data.name,
            seed=seed,
            manifest_hash=manifest.manifest_hash,
        )
        records.append(record)
        metric_rows.append(
            _metric_row(
                record,
                extra,
                ratio_results[method],
                method=method,
                parameters=parameters[method.value],
                manifest=manifest,
                component_hashes=component_hashes,
                selected_center=center_screen.selected_name,
                selected_aleatoric=aleatoric_screen.selected_name,
                b_ep=b_ep,
                b_al=b_al,
                timing=timings[method],
                calibration_coverage=float(np.mean(calibration_covered[method])),
                calibration_count=len(calibration_covered[method]),
                identity_fields=identity_fields,
            )
        )
    validate_paired_metric_records(records, expected_methods=METHODS)

    pcs_row = metric_rows[METHODS.index(MethodId.PCS_UQ_OOB)]
    paired_metrics = (
        "coverage", "mean_width", "median_width", "std_width",
        "two_sided_pinball_loss", "interval_score", "rmse", "calibration_coverage",
    )
    for row in metric_rows:
        for metric_name in paired_metrics:
            value = float(row[metric_name])
            baseline = float(pcs_row[metric_name])
            row[f"{metric_name}_difference_to_pcs"] = value - baseline
            if baseline == 0.0:
                row[f"{metric_name}_ratio_to_pcs"] = None
                row[f"{metric_name}_ratio_to_pcs_status"] = "undefined_zero_pcs_denominator"
            else:
                row[f"{metric_name}_ratio_to_pcs"] = value / baseline
                row[f"{metric_name}_ratio_to_pcs_status"] = "defined"

    arrays = {
        "fit_pool_row_ids": np.asarray(rows.fit_pool_row_ids, dtype="U"),
        "test_row_ids": np.asarray(rows.test_row_ids, dtype="U"),
        "preprocessing_discovery_row_ids": np.asarray(
            rows.preprocessing_discovery_row_ids, dtype="U"
        ),
        "y_test": np.asarray(y_test, dtype=float),
        "center_test": np.asarray(bundle.center_test, dtype=float),
        "single_center_test": empirical.center_test,
        "manifest_hash": np.asarray(manifest.manifest_hash),
        "test_row_hash": np.asarray(manifest.test_row_hash),
        "dataset_content_hash": np.asarray(manifest.dataset_content_hash),
        "source_file_hashes_hash": np.asarray(manifest.source_file_hashes_hash),
        "center_config_hash": np.asarray(manifest.center_config_hash),
        "preprocessor_config_hash": np.asarray(manifest.preprocessor_config_hash),
        "epistemic_component_hash": np.asarray(component_hashes["epistemic"]),
        "aleatoric_component_hash": np.asarray(component_hashes["aleatoric"]),
        "empirical_additive_component_hash": np.asarray(component_hashes["empirical_additive"]),
        "empirical_calibration_row_ids": np.asarray(rows.screen_validation_row_ids, dtype="U"),
        "empirical_y_calibration": np.asarray(y_pool[rows.screen_validation_positions], dtype=float),
        "empirical_center_calibration": empirical.center_calibration,
        "empirical_calibration_scores": empirical.calibration_scores,
        "empirical_calibration_rank": np.asarray(empirical.calibration_rank, dtype=np.int64),
        "empirical_calibration_attainable": np.asarray(empirical.calibration_attainable),
        **{key: np.asarray(value) for key, value in identity_fields.items() if isinstance(value, (str, bool, int, float))},
    }
    for method in METHODS:
        name = method.value
        arrays[f"lower_{name}"] = intervals[method][:, 0]
        arrays[f"upper_{name}"] = intervals[method][:, 1]
        arrays[f"width_ratio_to_pcs_{name}"] = ratio_results[method].pointwise
        arrays[f"calibration_covered_{name}"] = calibration_covered[method]
        arrays[f"component_consumption_mask_{name}"] = np.asarray(
            json.dumps(COMPONENT_CONSUMPTION[method], sort_keys=True, separators=(",", ":"))
        )
        for parameter in PARAMETERS:
            value = parameters[name][parameter]
            arrays[f"param_{name}_{parameter}"] = np.asarray(np.nan if value is None else value)
            arrays[f"param_{name}_{parameter}_active"] = np.asarray(value is not None)

    audit = {
        "status": "ok",
        "protocol_family": protocol_family,
        "protocol": PROTOCOL_BY_FAMILY[protocol_family].value,
        "result_family": RESULT_FAMILY_BY_FAMILY[protocol_family],
        "dataset": data.name,
        "dataset_directory": str(data.directory),
        "seed": int(seed),
        "alpha": ALPHA,
        "inventory_hash": manifest.inventory_hash,
        "dataset_inventory_record_hash": manifest.dataset_inventory_record_hash,
        "inventory_preprocessing_identity_hash": inventory_record["preprocessing_identity_hash"],
        "role_preprocessing_hash": data.preprocessing_provenance["role_transform_hash"],
        "B_ep": int(b_ep),
        "B_al": int(b_al),
        "n_jobs": int(n_jobs),
        "max_encoded_bytes": int(max_encoded_bytes),
        "artifact_schema_id": ARTIFACT_SCHEMA_ID,
        "artifact_generation_id": ARTIFACT_GENERATION_ID,
        "code_bundle": code_identity,
        "code_bundle_hash": code_identity["hash"],
        "scientific_protocol_config": scientific_config,
        "scientific_protocol_config_hash": manifest.scientific_protocol_config_hash,
        "execution_config": execution_config,
        "execution_config_hash": execution_config_hash,
        "dependency_versions": execution_config["dependency_versions"],
        "manifest": _compact_manifest(manifest),
        "manifest_hash": manifest.manifest_hash,
        "dataset_content_hash": manifest.dataset_content_hash,
        "source_file_hashes": dict(manifest.source_file_hashes),
        "source_file_hashes_hash": manifest.source_file_hashes_hash,
        "center_config_hash": manifest.center_config_hash,
        "preprocessor_config_hash": manifest.preprocessor_config_hash,
        "fit_pool_row_hash": manifest.fit_pool_row_hash,
        "score_row_hash": manifest.score_row_hash,
        "test_row_hash": manifest.test_row_hash,
        "counts": {
            "official_train": data.train.n_rows,
            "official_validation": data.val.n_rows,
            "fit_pool": data.non_test.n_rows,
            "score": data.non_test.n_rows,
            "screen_train": len(rows.screen_train_row_ids),
            "screen_validation": len(rows.screen_validation_row_ids),
            "additive_fit": len(rows.screen_train_row_ids),
            "additive_calibration": len(rows.screen_validation_row_ids),
            "numeric_imputation_fit": len(rows.numeric_imputation_fit_row_ids),
            "test_expected": len(rows.test_row_ids),
            "test_evaluated": len(rows.test_row_ids),
            "encoded_features": data.n_encoded_features,
        },
        "claims": {
            "official_test_partition_fixed": (
                protocol_family == SENSITIVITY_PROTOCOL_FAMILY
            ),
            "pooled_repeated_outer_split": (
                protocol_family == MAIN_PROTOCOL_FAMILY
            ),
            "uncapped_rows": True,
            "all_encoded_features": True,
            "two_stage_oob": True,
            "strict_response_exclusion": False,
            "additive_empirical_label": True,
            "additive_screening_reuses_calibration_labels": True,
            "additive_strict_conformal_theorem_claim": False,
            "model_discarding_equivalence_satisfied": True,
            "memmap_required_for_talent100": False,
            "full_b_local_pilot_required_before_scf_submission": True,
        },
        "rng_substreams": substreams,
        "center_screening": list(center_screen.records),
        "selected_center": center_screen.selected_name,
        "selected_center_r2": center_screen.selected_score,
        "selected_center_template": _model_config(center_screen.selected_template),
        "selected_center_config_hash": selected_center_config_hash,
        "empirical_additive": {
            "method": EMPIRICAL_METHOD.value,
            "fit_count": empirical.fit_count,
            "uses_bootstrap": False,
            "uses_ensemble": False,
            "uses_oob_artifact": False,
            "fit_row_hash": hash_row_ids(rows.screen_train_row_ids),
            "calibration_row_hash": hash_row_ids(rows.screen_validation_row_ids),
            "selected_template_config": _model_config(center_screen.selected_template),
            "fitted_clone_config": _model_config(empirical.fitted_model),
            "calibration_count": len(rows.screen_validation_row_ids),
            "calibration_rank": empirical.calibration_rank,
            "calibration_attainable": empirical.calibration_attainable,
            "calibration_scores_hash": _array_hash(("empirical_calibration_scores", empirical.calibration_scores)),
            "calibration_coverage": float(np.mean(calibration_covered[EMPIRICAL_METHOD])),
            "q": empirical.q,
            "screening_reused_calibration_labels": True,
            "strict_conformal_theorem_claim": False,
        },
        "aleatoric_screening": list(aleatoric_screen.records),
        "selected_aleatoric": aleatoric_screen.selected_name,
        "selected_aleatoric_rmse": aleatoric_screen.selected_score,
        "selected_aleatoric_template": selected_aleatoric_config,
        "selected_aleatoric_config_hash": selected_aleatoric_config_hash,
        "component_hashes": component_hashes,
        "component_consumption": {method.value: COMPONENT_CONSUMPTION[method] for method in METHODS},
        "calibration_diagnostics": {
            method.value: {
                "count": len(calibration_covered[method]),
                "coverage": float(np.mean(calibration_covered[method])),
                "status": "defined",
                "covered_bits_hash": _array_hash((f"covered_{method.value}", calibration_covered[method])),
            }
            for method in METHODS
        },
        "beta_zero_equivalence": beta_zero_equivalence,
        "model_storage": {
            "center_storage_mode": bundle.storage_mode,
            "center_fit_count": bundle.center_fit_count,
            "retained_center_model_count": len(bundle.fitted_center_models),
            "aleatoric_storage_mode": shared_aleatoric.storage_mode,
            "aleatoric_fit_count": shared_aleatoric.fit_count,
            "retained_aleatoric_model_count": shared_aleatoric.retained_model_count,
            "prediction_arrays_in_ram": True,
            "memmap_used": False,
        },
        "literal_template_identity": {
            "shared_bundle_input_clone_matches_selected_deep_config": True,
            "empirical_additive_clone_matches_selected_deep_config": True,
            "shared_and_empirical_fitted_objects_are_distinct": True,
            "shared_fitted_objects_discarded_after_prediction": True,
        },
        "policy_parameters": parameters,
        "smoke": {
            "enabled": bool(smoke),
            "low_b_not_scientific": bool(smoke),
            "forced_aleatoric_oob_coverage": forced_coverage,
            "allow_candidate_failures": bool(allow_candidate_failures_smoke),
            "production_b_al_uses_forced_coverage": bool(int(b_al) == B_AL and forced_coverage),
        },
        "phase_times": phase_times,
        "total_seconds": time.perf_counter() - started,
    }
    paths["job_dir"].mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metric_rows).to_csv(paths["rows"], index=False)
    np.savez_compressed(paths["arrays"], **arrays)
    paths["audit"].write_text(json.dumps(_jsonable(audit), indent=2, sort_keys=True) + "\n")
    return metric_rows, audit


def run_job(
    dataset_directory,
    *,
    seed,
    output_root,
    prefix=DEFAULT_PREFIX,
    b_ep=B_EP,
    b_al=B_AL,
    n_jobs=1,
    max_encoded_bytes=DEFAULT_MAX_ENCODED_BYTES,
    smoke=False,
    inventory_json=None,
    smoke_without_production_inventory=False,
    allow_candidate_failures_smoke=False,
    resume_policy="skip-valid",
    protocol_family=MAIN_PROTOCOL_FAMILY,
):
    dataset_directory = Path(dataset_directory).resolve()
    if not dataset_directory.is_dir():
        raise ValueError(f"dataset directory does not exist: {dataset_directory}")
    if int(seed) < 0 or int(b_ep) <= 0 or int(b_al) <= 0 or int(n_jobs) <= 0:
        raise ValueError("seed must be nonnegative and B/n_jobs values must be positive")
    if protocol_family not in PROTOCOL_FAMILIES:
        raise ValueError(f"unknown TALENT protocol family {protocol_family!r}")
    if int(seed) not in SEEDS_BY_FAMILY[protocol_family]:
        raise ValueError(
            f"seed {seed} is not declared for protocol family {protocol_family!r}"
        )
    if int(max_encoded_bytes) <= 0:
        raise ValueError("max_encoded_bytes must be a positive explicit gate")
    if not smoke and (int(b_ep) != B_EP or int(b_al) != B_AL):
        raise ValueError("non-production B values require smoke=True")
    if resume_policy not in {"skip-valid", "overwrite-invalid", "overwrite-all"}:
        raise ValueError("unknown resume policy")
    if allow_candidate_failures_smoke and not smoke:
        raise ValueError("candidate-failure relaxation is smoke-only")
    if inventory_json is None:
        if not (smoke and smoke_without_production_inventory):
            raise ValueError(
                "--inventory-json is mandatory; inventory-free local smoke requires "
                "--smoke-without-production-inventory explicitly"
            )
        # Build a deliberately nonproduction ephemeral binding from current source.
        source = current_source_hashes(dataset_directory)
        inventory_record = {
            "dataset_name": dataset_directory.name,
            "dataset_inventory_record_hash": canonical_config_hash({"ephemeral_source": source}),
            "file_hashes_sha256": source,
            "preprocessing_identity_hash": canonical_config_hash({"ephemeral_preprocessing": PREPROCESSING_POLICY_ID}),
        }
        inventory_report = {
            "mode": "smoke-without-production-inventory",
            "production_claim": False,
            "inventory_hash": canonical_config_hash({"ephemeral_dataset": dataset_directory.name, "source": source}),
        }
    else:
        inventory_report, inventory_records = load_inventory(
            inventory_json, require_production=not smoke
        )
        inventory_record = bind_dataset_to_inventory(
            dataset_directory,
            inventory_report,
            inventory_records,
            source_root=dataset_directory.parent,
        )
    dataset = dataset_directory.name
    final_paths = job_paths(
        output_root, prefix, dataset, seed, protocol_family=protocol_family
    )
    if final_paths["job_dir"].exists():
        valid, reason = validate_job_artifacts(
            final_paths,
            dataset=dataset,
            seed=seed,
            b_ep=b_ep,
            b_al=b_al,
            max_encoded_bytes=max_encoded_bytes,
            inventory_report=inventory_report,
            inventory_record=inventory_record,
            n_jobs=n_jobs,
            smoke=smoke,
            allow_candidate_failures_smoke=allow_candidate_failures_smoke,
        )
        if valid and resume_policy != "overwrite-all":
            return pd.read_csv(final_paths["rows"]).to_dict("records"), json.loads(final_paths["audit"].read_text()), True
        if not valid and resume_policy == "skip-valid":
            raise RuntimeError(
                f"existing artifacts are malformed/incompatible ({reason}); use --resume-policy overwrite-invalid explicitly"
            )

    temporary_dir = final_paths["job_dir"].with_name(
        f".inprogress-{final_paths['job_dir'].name}-{os.getpid()}"
    )
    if temporary_dir.exists():
        shutil.rmtree(temporary_dir)
    temporary_paths = {
        key: temporary_dir if key == "job_dir" else temporary_dir / value.name
        for key, value in final_paths.items()
    }
    temporary_dir.mkdir(parents=True)
    try:
        metric_rows, audit = _run_job(
            dataset_directory,
            seed=int(seed),
            paths=temporary_paths,
            b_ep=int(b_ep),
            b_al=int(b_al),
            n_jobs=int(n_jobs),
            max_encoded_bytes=int(max_encoded_bytes),
            smoke=bool(smoke),
            inventory_report=inventory_report,
            inventory_record=inventory_record,
            allow_candidate_failures_smoke=allow_candidate_failures_smoke,
            protocol_family=protocol_family,
        )
        valid, reason = validate_job_artifacts(
            temporary_paths,
            dataset=dataset,
            seed=seed,
            b_ep=b_ep,
            b_al=b_al,
            max_encoded_bytes=max_encoded_bytes,
            inventory_report=inventory_report,
            inventory_record=inventory_record,
            n_jobs=n_jobs,
            smoke=smoke,
            allow_candidate_failures_smoke=allow_candidate_failures_smoke,
        )
        if not valid:
            raise RuntimeError(f"atomic pre-publication validation failed: {reason}")
        final_paths["job_dir"].parent.mkdir(parents=True, exist_ok=True)
        displaced = None
        if final_paths["job_dir"].exists():
            displaced = final_paths["job_dir"].with_name(
                final_paths["job_dir"].name + f".invalid-{os.getpid()}"
            )
            if displaced.exists():
                shutil.rmtree(displaced)
            final_paths["job_dir"].replace(displaced)
        temporary_dir.replace(final_paths["job_dir"])
        if displaced is not None:
            shutil.rmtree(displaced)
        return metric_rows, audit, False
    except Exception as exc:
        _atomic_json(
            {
                "status": "fatal",
                "dataset": dataset,
                "seed": int(seed),
                "protocol_family": protocol_family,
                "protocol": PROTOCOL_BY_FAMILY[protocol_family].value,
                "B_ep": int(b_ep),
                "B_al": int(b_al),
                "smoke": bool(smoke),
                "inventory_hash": inventory_report["inventory_hash"],
                "dataset_inventory_record_hash": inventory_record["dataset_inventory_record_hash"],
                "artifact_schema_id": ARTIFACT_SCHEMA_ID,
                "artifact_generation_id": ARTIFACT_GENERATION_ID,
                "code_bundle_hash": code_bundle_identity()["hash"],
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "timestamp_unix": time.time(),
            },
            final_paths["failure"],
        )
        raise
    finally:
        if temporary_dir.exists():
            shutil.rmtree(temporary_dir)


def _summary_scope(frame, group_columns, scope):
    rows = []
    for keys, group in frame.groupby(group_columns, sort=True, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {
            "scope": scope, **dict(zip(group_columns, keys)), "job_count": len(group),
            "completed_key_count": len(set(zip(group["dataset"], group["seed"]))),
            "exact_seed_count": int(group["seed"].nunique()),
        }
        for metric in NUMERIC_METRICS:
            values = pd.to_numeric(group[metric], errors="coerce")
            finite = values[np.isfinite(values)]
            row[f"{metric}_count"] = len(finite)
            row[f"{metric}_mean"] = float(finite.mean()) if len(finite) else None
            row[f"{metric}_std"] = float(finite.std(ddof=1)) if len(finite) > 1 else 0.0 if len(finite) == 1 else None
            row[f"{metric}_se"] = (
                row[f"{metric}_std"] / math.sqrt(len(finite)) if len(finite) else None
            )
            for label, probability in (("q05", 0.05), ("q25", 0.25), ("q50", 0.5), ("q75", 0.75), ("q95", 0.95)):
                row[f"{metric}_{label}"] = float(finite.quantile(probability)) if len(finite) else None
        status_columns = [column for column in group if column.endswith("_status")]
        row["status_counts_json"] = json.dumps(
            {
                column: {str(key): int(value) for key, value in group[column].fillna("<null>").value_counts().sort_index().items()}
                for column in status_columns
            }, sort_keys=True, separators=(",", ":")
        )
        rows.append(row)
    return rows


def aggregate_completed(output_root, *, prefix=DEFAULT_PREFIX):
    """Validate and aggregate every currently completed job; partial is valid."""
    output_root = Path(output_root)
    frames = []
    audits = []
    invalid = []
    for audit_path in sorted(output_root.glob(f"jobs/*/seed_*/{prefix}_audit.json")):
        directory = audit_path.parent
        audit = json.loads(audit_path.read_text())
        paths = {
            "job_dir": directory,
            "audit": audit_path,
            "rows": directory / f"{prefix}_rows.csv",
            "arrays": directory / f"{prefix}_arrays.npz",
            "failure": directory / f"{prefix}_failure.json",
        }
        valid, reason = validate_job_artifacts(
            paths,
            dataset=str(audit.get("dataset")),
            seed=int(audit.get("seed")),
            b_ep=int(audit.get("B_ep")),
            b_al=int(audit.get("B_al")),
            max_encoded_bytes=int(audit.get("max_encoded_bytes")),
        )
        if not valid:
            invalid.append({"path": str(directory), "reason": reason})
            continue
        frames.append(pd.read_csv(paths["rows"]))
        audits.append(audit)
    if not frames:
        raise FileNotFoundError("no valid completed TALENT jobs found")
    combined = pd.concat(frames, ignore_index=True)
    summaries = [
        *_summary_scope(combined, ["dataset", "method"], "dataset_across_seeds"),
        *_summary_scope(combined, ["seed", "method"], "seed_across_datasets"),
        *_summary_scope(combined, ["method"], "all_completed_jobs"),
    ]
    aggregate = pd.DataFrame(summaries)
    combined_path = output_root / f"{prefix}_completed_rows.csv"
    aggregate_path = output_root / f"{prefix}_incremental_aggregate.csv"
    report_path = output_root / f"{prefix}_incremental_aggregate.json"
    combined.to_csv(combined_path.with_suffix(".csv.tmp"), index=False)
    combined_path.with_suffix(".csv.tmp").replace(combined_path)
    aggregate.to_csv(aggregate_path.with_suffix(".csv.tmp"), index=False)
    aggregate_path.with_suffix(".csv.tmp").replace(aggregate_path)
    report = {
        "status": "ok",
        "valid_job_count": len(audits),
        "method_row_count": len(combined),
        "expected_full_suite_jobs": 1000,
        "expected_full_suite_method_rows": 7000,
        "full_suite_complete": len(audits) == 1000 and len(combined) == 7000,
        "invalid_artifacts": invalid,
        "aggregation_scopes": ["dataset_across_seeds", "seed_across_datasets", "all_completed_jobs"],
        "completed_rows_path": str(combined_path),
        "aggregate_path": str(aggregate_path),
    }
    _atomic_json(report, report_path)
    return combined, aggregate, report


def aggregate_completed(
    output_root,
    *,
    prefix=DEFAULT_PREFIX,
    inventory_json=None,
    smoke_without_production_inventory=False,
    protocol_family=MAIN_PROTOCOL_FAMILY,
):
    """Fail-closed exact-key aggregation; partial summaries remain available."""
    if protocol_family not in PROTOCOL_FAMILIES:
        raise ValueError(f"unknown TALENT protocol family {protocol_family!r}")
    output_root = Path(output_root) / protocol_family
    output_root.mkdir(parents=True, exist_ok=True)
    inventory_report = None
    inventory_records = None
    expected_keys = set()
    production_inventory = False
    if inventory_json is not None:
        inventory_report, inventory_records = load_inventory(inventory_json)
        expected_keys = {
            (dataset, seed)
            for dataset in sorted(inventory_records)
            for seed in SEEDS_BY_FAMILY[protocol_family]
        }
        production_inventory = inventory_report.get("mode") == "production" and inventory_report.get("production_claim") is True
    elif not smoke_without_production_inventory:
        raise ValueError(
            "aggregation requires --inventory-json; inventory-free smoke aggregation "
            "requires --smoke-without-production-inventory"
        )

    frames = []
    audits = []
    invalid = []
    unexpected = []
    in_progress = []
    completed_keys = set()
    audit_keys = {}
    jobs_root = output_root / "jobs"
    seed_pattern = re.compile(r"^seed_([0-9]+)$")
    if jobs_root.is_dir():
        for dataset_dir in sorted(jobs_root.iterdir(), key=lambda path: path.name):
            if not dataset_dir.is_dir():
                invalid.append({"path": str(dataset_dir), "reason": "non-directory entry under jobs"})
                continue
            for directory in sorted(dataset_dir.iterdir(), key=lambda path: path.name):
                if not directory.is_dir():
                    invalid.append({"path": str(directory), "reason": "non-directory job entry"})
                    continue
                match = seed_pattern.fullmatch(directory.name)
                if match is None:
                    target = in_progress if directory.name.startswith(".inprogress-") else invalid
                    target.append({"path": str(directory), "reason": "noncanonical/in-progress seed directory"})
                    continue
                directory_key = (dataset_dir.name, int(match.group(1)))
                if expected_keys and directory_key not in expected_keys:
                    unexpected.append({"dataset": directory_key[0], "seed": directory_key[1], "path": str(directory)})
                    continue
                paths = {
                    "job_dir": directory,
                    "audit": directory / f"{prefix}_audit.json",
                    "rows": directory / f"{prefix}_rows.csv",
                    "arrays": directory / f"{prefix}_arrays.npz",
                    "failure": directory / f"{prefix}_failure.json",
                }
                if not paths["audit"].is_file():
                    reason = "failure-only job" if paths["failure"].is_file() else "incomplete job missing audit"
                    invalid.append({"dataset": directory_key[0], "seed": directory_key[1], "path": str(directory), "reason": reason})
                    continue
                try:
                    audit = json.loads(paths["audit"].read_text())
                    audit_key = (str(audit.get("dataset")), int(audit.get("seed")))
                except Exception as exc:
                    invalid.append({"dataset": directory_key[0], "seed": directory_key[1], "path": str(directory), "reason": f"malformed audit: {type(exc).__name__}: {exc}"})
                    continue
                if audit.get("protocol_family") != protocol_family:
                    invalid.append({
                        "dataset": directory_key[0], "seed": directory_key[1],
                        "path": str(directory),
                        "reason": "artifact protocol family differs from aggregation family",
                    })
                    continue
                audit_keys.setdefault(audit_key, []).append(str(directory))
                if audit_key != directory_key:
                    invalid.append({"dataset": directory_key[0], "seed": directory_key[1], "path": str(directory), "reason": f"directory key {directory_key} differs from audit key {audit_key}"})
                    continue
                record = inventory_records.get(directory_key[0]) if inventory_records else None
                valid, reason = validate_job_artifacts(
                    paths, dataset=directory_key[0], seed=directory_key[1],
                    b_ep=int(audit.get("B_ep", -1)), b_al=int(audit.get("B_al", -1)),
                    max_encoded_bytes=int(audit.get("max_encoded_bytes", -1)),
                    inventory_report=inventory_report, inventory_record=record,
                    n_jobs=int(audit.get("n_jobs", -1)), smoke=audit.get("smoke", {}).get("enabled"),
                    allow_candidate_failures_smoke=audit.get("smoke", {}).get("allow_candidate_failures", False),
                )
                if not valid:
                    invalid.append({"dataset": directory_key[0], "seed": directory_key[1], "path": str(directory), "reason": reason})
                    continue
                frames.append(pd.read_csv(paths["rows"]))
                audits.append(audit)
                completed_keys.add(directory_key)

    duplicate_audit_keys = [
        {"dataset": key[0], "seed": key[1], "paths": paths}
        for key, paths in sorted(audit_keys.items()) if len(paths) > 1
    ]
    for duplicate in duplicate_audit_keys:
        completed_keys.discard((duplicate["dataset"], duplicate["seed"]))
        invalid.append({**duplicate, "reason": "duplicate audit dataset-seed key"})
    missing_keys = sorted(expected_keys - completed_keys) if expected_keys else []
    unexpected_keys = sorted({(item["dataset"], item["seed"]) for item in unexpected})

    if frames:
        combined = pd.concat(frames, ignore_index=True)
        summaries = [
            *_summary_scope(combined, ["dataset", "method"], "dataset_across_seeds"),
            *_summary_scope(combined, ["seed", "method"], "seed_across_datasets"),
            *_summary_scope(combined, ["method"], "all_completed_jobs"),
        ]
        aggregate = pd.DataFrame(summaries)
    else:
        combined = pd.DataFrame()
        aggregate = pd.DataFrame()

    exact_key_set = bool(expected_keys) and completed_keys == expected_keys
    production_artifacts_ok = bool(audits) and all(
        audit.get("smoke", {}).get("enabled") is False
        and audit.get("smoke", {}).get("forced_aleatoric_oob_coverage") is False
        and audit.get("smoke", {}).get("allow_candidate_failures") is False
        and int(audit.get("B_ep", -1)) == B_EP and int(audit.get("B_al", -1)) == B_AL
        for audit in audits
    )
    identity_fields = (
        "protocol_family", "protocol", "inventory_hash",
        "scientific_protocol_config_hash", "artifact_schema_id",
        "artifact_generation_id", "code_bundle_hash",
    )
    mixed_identities = {
        field: sorted({str(audit.get(field)) for audit in audits})
        for field in identity_fields
        if len({str(audit.get(field)) for audit in audits}) > 1
    }
    model_discarding_equivalence_satisfied = bool(audits) and all(
        audit.get("claims", {}).get("model_discarding_equivalence_satisfied") is True
        and audit.get("model_storage", {}).get("retained_center_model_count") == 0
        and audit.get("model_storage", {}).get("retained_aleatoric_model_count") == 0
        for audit in audits
    )
    key_suite_complete = (
        production_inventory and exact_key_set and not invalid and not unexpected
        and not duplicate_audit_keys and production_artifacts_ok and not mixed_identities
        and len(combined) == len(expected_keys) * len(METHODS)
    )
    full_suite_complete = key_suite_complete and model_discarding_equivalence_satisfied

    combined_path = output_root / f"{prefix}_completed_rows.csv"
    aggregate_path = output_root / f"{prefix}_incremental_aggregate.csv"
    report_path = output_root / f"{prefix}_incremental_aggregate.json"
    combined.to_csv(combined_path.with_suffix(".csv.tmp"), index=False)
    combined_path.with_suffix(".csv.tmp").replace(combined_path)
    aggregate.to_csv(aggregate_path.with_suffix(".csv.tmp"), index=False)
    aggregate_path.with_suffix(".csv.tmp").replace(aggregate_path)
    report = {
        "status": "ok", "protocol_family": protocol_family,
        "protocol": PROTOCOL_BY_FAMILY[protocol_family].value,
        "result_family": RESULT_FAMILY_BY_FAMILY[protocol_family],
        "inventory_hash": inventory_report.get("inventory_hash") if inventory_report else None,
        "production_inventory": production_inventory, "valid_job_count": len(completed_keys),
        "method_row_count": len(combined), "expected_key_count": len(expected_keys),
        "completed_keys": [{"dataset": dataset, "seed": seed} for dataset, seed in sorted(completed_keys)],
        "missing_keys": [{"dataset": dataset, "seed": seed} for dataset, seed in missing_keys],
        "invalid_artifacts": invalid, "unexpected_keys": [{"dataset": dataset, "seed": seed} for dataset, seed in unexpected_keys],
        "in_progress_directories": in_progress, "duplicate_audit_keys": duplicate_audit_keys,
        "mixed_identities": mixed_identities, "exact_expected_key_set": exact_key_set,
        "production_artifacts_ok": production_artifacts_ok,
        "key_suite_complete": key_suite_complete,
        "model_discarding_equivalence_satisfied": model_discarding_equivalence_satisfied,
        "full_suite_complete": full_suite_complete,
        "full_suite_blockers": ["model_discarding_equivalence_not_satisfied"] if key_suite_complete and not model_discarding_equivalence_satisfied else [],
        "completed_rows_path": str(combined_path), "aggregate_path": str(aggregate_path),
    }
    _atomic_json(report, report_path)
    return combined, aggregate, report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate-only", action="store_true")
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--dataset-dir", type=Path)
    location.add_argument("--dataset-root", type=Path)
    parser.add_argument("--dataset-name")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    parser.add_argument(
        "--protocol-family",
        choices=PROTOCOL_FAMILIES,
        default=MAIN_PROTOCOL_FAMILY,
    )
    parser.add_argument("--b-ep", type=int, default=B_EP)
    parser.add_argument("--b-al", type=int, default=B_AL)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--max-encoded-bytes", type=int, default=DEFAULT_MAX_ENCODED_BYTES)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--inventory-json", type=Path)
    parser.add_argument("--smoke-without-production-inventory", action="store_true")
    parser.add_argument("--allow-candidate-failures-smoke", action="store_true")
    parser.add_argument(
        "--resume-policy",
        choices=("skip-valid", "overwrite-invalid", "overwrite-all"),
        default="skip-valid",
    )
    args = parser.parse_args(argv)
    if args.aggregate_only:
        if args.dataset_dir or args.dataset_root or args.dataset_name or args.seed is not None:
            parser.error("--aggregate-only accepts only output/prefix options")
        return args
    if args.seed is None:
        parser.error("one-job mode requires --seed")
    if args.dataset_dir is None and args.dataset_root is None:
        parser.error("one-job mode requires --dataset-dir or --dataset-root plus --dataset-name")
    if args.dataset_root is not None and not args.dataset_name:
        parser.error("--dataset-root requires --dataset-name")
    if args.dataset_dir is not None and args.dataset_name:
        parser.error("--dataset-name is used only with --dataset-root")
    if min(args.b_ep, args.b_al, args.n_jobs, args.max_encoded_bytes) <= 0:
        parser.error("B values, n_jobs, and max encoded bytes must be positive")
    if not args.smoke and (args.b_ep != B_EP or args.b_al != B_AL):
        parser.error("non-production B values require --smoke")
    if args.inventory_json is None and not (args.smoke and args.smoke_without_production_inventory):
        parser.error("production jobs require --inventory-json; inventory-free smoke requires the explicit smoke flag")
    if args.allow_candidate_failures_smoke and not args.smoke:
        parser.error("--allow-candidate-failures-smoke requires --smoke")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.aggregate_only:
        combined, _, report = aggregate_completed(
            args.output_root, prefix=args.prefix, inventory_json=args.inventory_json,
            smoke_without_production_inventory=args.smoke_without_production_inventory,
            protocol_family=args.protocol_family,
        )
        print(
            f"AGGREGATED jobs={report['valid_job_count']} rows={len(combined)} full_suite={report['full_suite_complete']}",
            flush=True,
        )
        return 0
    dataset_directory = args.dataset_dir or (args.dataset_root / args.dataset_name)
    rows, audit, resumed = run_job(
        dataset_directory,
        seed=args.seed,
        output_root=args.output_root,
        prefix=args.prefix,
        b_ep=args.b_ep,
        b_al=args.b_al,
        n_jobs=args.n_jobs,
        max_encoded_bytes=args.max_encoded_bytes,
        smoke=args.smoke,
        inventory_json=args.inventory_json,
        smoke_without_production_inventory=args.smoke_without_production_inventory,
        allow_candidate_failures_smoke=args.allow_candidate_failures_smoke,
        resume_policy=args.resume_policy,
        protocol_family=args.protocol_family,
    )
    print(
        f"DONE dataset={audit['dataset']} seed={args.seed} rows={len(rows)} "
        f"status={'SKIP_VALID' if resumed else 'OK'} seconds={audit.get('total_seconds', 0):.3f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
