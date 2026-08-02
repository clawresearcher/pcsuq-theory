#!/usr/bin/env python3
"""Run one aligned practical two-stage-OOB dataset/seed job.

The filename is retained for the frozen TALENT helper symlink.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import AdaBoostRegressor, ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for directory in (ROOT, HERE):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from benchmark_protocol import (  # noqa: E402
    ALIGNED_AGGREGATION_POLICY_ID,
    ALIGNED_RNG_POLICY_ID,
    EXACT_RANK_POLICY_ID,
    METRIC_POLICY_ID,
    MethodId,
    OobBenchmarkManifest,
    ProtocolId,
    ResultFamily,
    RowCapPolicy,
    canonical_config_hash,
    hash_row_ids,
    strict_paired_regression_metrics,
    validate_paired_metric_records,
)
from component_bundle import fit_shared_epistemic_oob_bundle  # noqa: E402
from frozen_lambda_grid import LAMBDA_GRID  # noqa: E402
from unified_uq import RegressionUQ  # noqa: E402


ALPHA = "0.1"
B_EP = 1000
B_AL = 100
PROTOCOL = ProtocolId.ALIGNED_TWO_STAGE_OOB_V1
FEATURE_POLICY_ALL = "all_x_csv_columns"
FEATURE_POLICY_LEGACY_COMPUTER_TOP5 = "legacy_computer_top5_ablation"
FEATURE_POLICIES = (FEATURE_POLICY_ALL, FEATURE_POLICY_LEGACY_COMPUTER_TOP5)
DATASETS = (
    "data_naval_propulsion", "data_energy_efficiency", "data_computer",
    "data_miami_housing", "data_diamond", "data_insurance", "data_elevator",
    "data_airfoil", "data_powerplant", "data_concrete", "data_debutanizer",
    "data_superconductor", "data_parkinsons", "data_ca_housing", "data_kin8nm",
    "data_qsar", "data_protein_structure",
)
METHODS = (
    MethodId.ADDITIVE_OOB, MethodId.PCS_UQ_OOB, MethodId.PCS_UQ_PLUS_OOB,
    MethodId.CLEAR_OOB, MethodId.CLEAR_PLUS_OOB, MethodId.CLEAR_ALEATORIC_OOB,
)
METHOD_DESCRIPTIONS = {
    method: label for method, label in zip(METHODS, (
        "Additive conformal (OOB)", "PCS-UQ (OOB)", "PCS-UQ+ (OOB)",
        "CLEAR (OOB)", "CLEAR+ (OOB)", "Aleatoric-only CLEAR (OOB)",
    ))
}
CLEAR_METHODS = {MethodId.CLEAR_OOB, MethodId.CLEAR_PLUS_OOB, MethodId.CLEAR_ALEATORIC_OOB}
ROW_COLUMNS = (
    "result_family", "protocol", "dataset", "seed", "method", "method_description",
    "alpha", "manifest_hash", "test_row_hash", "n_test_expected", "n_test_evaluated",
    "response_range", "coverage", "mean_width", "median_width", "mean_width_scaled",
    "median_width_scaled", "two_sided_pinball_loss", "interval_score", "q", "gamma",
    "lambda", "beta", "selected_center", "selected_center_r2", "selected_aleatoric",
    "selected_aleatoric_rmse", "B_ep", "B_al", "calibration_seconds",
    "prediction_seconds",
)


@dataclass(frozen=True)
class ScreeningResult:
    selected_name: str
    selected_score: float
    selected_template: Any
    records: tuple[dict, ...]


@dataclass(frozen=True)
class SharedAleatoric:
    selected_name: str
    producer: RegressionUQ
    pool: dict[str, np.ndarray]
    test: dict[str, np.ndarray]
    fit_count: int
    storage_mode: str
    retained_model_count: int
    component_hash: str


def _jsonable(value):
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _array_hash(*named_arrays):
    digest = hashlib.sha256()
    for name, values in named_arrays:
        array = np.ascontiguousarray(np.asarray(values))
        digest.update(str(name).encode())
        digest.update(b"\0")
        digest.update(array.dtype.str.encode())
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return "sha256:" + digest.hexdigest()


def _model_config(model):
    return {
        "class": f"{type(model).__module__}.{type(model).__qualname__}",
        "params": _jsonable(model.get_params(deep=True)),
    }


def _substream_seed(seed, role):
    role_code = int.from_bytes(hashlib.sha256(role.encode()).digest()[:4], "little")
    child = np.random.SeedSequence([int(seed), role_code]).generate_state(1)[0]
    return int(child % (2**31 - 1))


def build_center_candidates(n_jobs=1):
    n_jobs = int(n_jobs)
    return {
        "XGBoost": XGBRegressor(random_state=42, n_jobs=n_jobs),
        "RandomForest": RandomForestRegressor(
            min_samples_leaf=5, max_features=0.33, n_estimators=100,
            random_state=42, n_jobs=n_jobs,
        ),
        "ExtraTrees": ExtraTreesRegressor(
            min_samples_leaf=5, max_features=0.33, n_estimators=100,
            random_state=42, n_jobs=n_jobs,
        ),
        "AdaBoost": AdaBoostRegressor(random_state=42),
        "OLS": LinearRegression(n_jobs=n_jobs),
        "Ridge": RidgeCV(),
        "Lasso": LassoCV(cv=3, n_jobs=n_jobs),
        "ElasticNet": ElasticNetCV(cv=3, n_jobs=n_jobs),
        "MLP": MLPRegressor(random_state=42, hidden_layer_sizes=(64,)),
    }


def build_aleatoric_candidates(seed, n_jobs=1):
    from pygam import ExpectileGAM
    from quantile_forest import RandomForestQuantileRegressor

    return {
        "QRF": RandomForestQuantileRegressor(
            n_estimators=100, default_quantiles=0.5, min_samples_leaf=10,
            n_jobs=int(n_jobs), random_state=int(seed),
        ),
        "QXGB": XGBRegressor(
            objective="reg:quantileerror", quantile_alpha=0.5, n_estimators=100,
            tree_method="hist", min_child_weight=10,
            n_jobs=int(n_jobs), random_state=int(seed),
        ),
        "ExpectileGAM": ExpectileGAM(expectile=0.5, n_splines=10, lam=0.6),
    }


def _screen(candidates, X_train, y_train, X_validation, y_validation, *, metric):
    best = None
    records = []
    target = np.asarray(y_validation, dtype=float).ravel()
    metric_name = "screen_validation_r2" if metric == "r2" else "signed_oob_residual_rmse"
    for order, (name, template) in enumerate(candidates.items()):
        started = time.perf_counter()
        try:
            prediction = np.asarray(
                clone(template).fit(X_train, y_train).predict(X_validation),
                dtype=float,
            ).ravel()
            if prediction.shape != target.shape or not np.isfinite(prediction).all():
                raise ValueError("validation predictions are nonfinite or wrong-shaped")
            score = (
                float(r2_score(target, prediction))
                if metric == "r2"
                else float(np.sqrt(mean_squared_error(target, prediction)))
            )
            if not math.isfinite(score):
                raise ValueError(f"validation {metric} is nonfinite")
            record = {
                "candidate": name,
                "candidate_order": order,
                "metric": metric_name,
                "score": score,
                "status": "ok",
                "error": None,
                "seconds": time.perf_counter() - started,
                "config": _model_config(template),
            }
            if best is None or (score > best[0] if metric == "r2" else score < best[0]):
                best = (score, name, template)
        except Exception as exc:
            record = {
                "candidate": name,
                "candidate_order": order,
                "metric": metric_name,
                "score": None,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": time.perf_counter() - started,
                "config": _model_config(template),
            }
        records.append(record)
    if best is None:
        raise RuntimeError(f"All {metric} screening candidates failed")
    return ScreeningResult(best[1], best[0], clone(best[2]), tuple(records))


def screen_center_candidates(candidates, X_train, y_train, X_validation, y_validation):
    return _screen(
        candidates, X_train, y_train, X_validation, y_validation, metric="r2"
    )


def screen_aleatoric_candidates(
    candidates,
    X_train_augmented,
    residual_train,
    X_validation_augmented,
    residual_validation,
):
    return _screen(
        candidates,
        X_train_augmented,
        residual_train,
        X_validation_augmented,
        residual_validation,
        metric="rmse",
    )


def load_dataset(name, data_root, *, feature_policy=FEATURE_POLICY_ALL):
    if feature_policy not in FEATURE_POLICIES:
        raise ValueError(f"Unknown feature policy: {feature_policy}")
    directory = Path(data_root) / name
    frame = pd.read_csv(directory / "X.csv")
    y = np.loadtxt(directory / "y.csv", dtype=float).ravel()
    if len(frame) != len(y):
        raise ValueError(f"{name}: X/y row mismatch")
    if feature_policy == FEATURE_POLICY_LEGACY_COMPUTER_TOP5 and name == "data_computer":
        importance = pd.read_csv(directory / "importances.csv")
        column = "feature" if "feature" in importance else importance.columns[0]
        features = list(map(str, importance[column].iloc[:5]))
        frame = frame.loc[:, features]
    features = tuple(map(str, frame.columns))
    X = frame.to_numpy(dtype=float)
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f"{name}: nonfinite source data")
    return X, y, features


def split_rows(n_rows, seed):
    pool, test = train_test_split(
        np.arange(int(n_rows), dtype=np.int64),
        test_size=0.2,
        random_state=int(seed),
        shuffle=True,
    )
    screen_train, screen_validation = train_test_split(
        pool, test_size=0.25, random_state=int(seed), shuffle=True
    )
    return pool, test, screen_train, screen_validation


def _positions(pool, selected):
    lookup = {int(row): pos for pos, row in enumerate(pool)}
    return np.asarray([lookup[int(row)] for row in selected], dtype=np.int64)


def make_manifest(
    dataset,
    X,
    y,
    features,
    pool_ids,
    test_ids,
    screen_train,
    screen_validation,
    center_candidates,
    center_screen,
    aleatoric_candidates,
    *,
    seed,
    b_ep,
    b_al,
    feature_policy,
):
    center_config = {
        "candidates": [
            {"name": name, "config": _model_config(model)}
            for name, model in center_candidates.items()
        ],
        "selection": "screen_validation_r2_desc_top1_order_tie_v1",
        "selected_name": center_screen.selected_name,
        "selected_template": _model_config(center_screen.selected_template),
    }
    preprocessor_config = {
        "family": "identity",
        "feature_policy": feature_policy,
        "feature_names": list(features),
    }
    aleatoric_policy = {
        "candidates": [
            {"name": name, "config": _model_config(model)}
            for name, model in aleatoric_candidates.items()
        ],
        "selection": "signed_oob_residual_rmse_asc_top1_order_tie_v1",
        "features": "x_plus_shared_center_oob",
        "target": "signed_shared_oob_residual",
    }
    return OobBenchmarkManifest(
        schema_version="oob_benchmark_manifest_v1",
        protocol=PROTOCOL,
        result_family=ResultFamily.ALIGNED,
        dataset_name=dataset,
        dataset_content_hash=_array_hash(
            ("X", X), ("y", y), ("features", np.asarray(features, dtype="U"))
        ),
        original_row_order_hash=hash_row_ids(tuple(range(len(y)))),
        methods=METHODS,
        alpha=ALPHA,
        split_seed=int(seed),
        fit_pool_row_ids=tuple(map(int, pool_ids)),
        score_row_ids=tuple(map(int, pool_ids)),
        test_row_ids=tuple(map(int, test_ids)),
        screen_train_row_ids=tuple(map(int, screen_train)),
        screen_validation_row_ids=tuple(map(int, screen_validation)),
        row_cap_policy=RowCapPolicy.UNCAPPED,
        row_cap=None,
        center_config=center_config,
        center_config_hash=canonical_config_hash(center_config),
        preprocessor_config=preprocessor_config,
        preprocessor_config_hash=canonical_config_hash(preprocessor_config),
        preprocessor_fit_row_hash=hash_row_ids(tuple(map(int, pool_ids))),
        b_ep=int(b_ep),
        b_al=int(b_al),
        center_aggregation_policy="median",
        bootstrap_aggregation_policy=ALIGNED_AGGREGATION_POLICY_ID,
        gamma_policy_id="exact_rank_pcs_floor_one_clear_unfloored_oob_v1",
        rank_policy_id=EXACT_RANK_POLICY_ID,
        rng_policy_id=ALIGNED_RNG_POLICY_ID,
        aleatoric_learner_policy_hash=canonical_config_hash(aleatoric_policy),
        metric_policy_id=METRIC_POLICY_ID,
        split_algorithm_version="outer80_uncapped_screen75_25_refit_pool_v1",
        code_version="aligned_oob_runner_v2",
        config_version="aligned_oob_17_v2",
        strict_response_exclusion=False,
        two_stage_oob=True,
        claim_aligned=True,
        claim_exact_paper=False,
    )


def fit_shared_aleatoric(
    screening,
    X_pool,
    X_test,
    bundle,
    *,
    b_al,
    seed=777,
    n_jobs=1,
    ensure_oob_coverage=False,
    storage_mode="retain_models",
):
    producer = RegressionUQ(
        method="clear",
        alpha=ALPHA,
        n_bootstraps=int(b_al),
        model="linear",
        aleatoric_model={"QRF": "qrf", "QXGB": "qxgb", "ExpectileGAM": "gam"}[
            screening.selected_name
        ],
        random_state=_substream_seed(seed, "aleatoric_bootstrap"),
        n_jobs=int(n_jobs),
        lambda_grid=LAMBDA_GRID,
        beta_grid=[0.0],
        calibration_mode="oob",
    )
    producer.train_aleatoric_from_bundle(
        X_pool,
        bundle,
        ensure_oob_coverage=ensure_oob_coverage,
        storage_mode=storage_mode,
        X_test=X_test if storage_mode == "predictions_only_model_discarding" else None,
    )
    pool = producer.aleatoric_components_from_bundle(X_pool, bundle, split="train_oob")
    test = producer.aleatoric_components_from_bundle(X_test, bundle, split="test")
    component_hash = _array_hash(
        ("bootstrap_indices", np.asarray(producer.aleatoric_bootstrap_indices_)),
        ("oob_mask", producer.aleatoric_oob_mask_),
        ("oob_counts", producer.aleatoric_oob_counts_),
        ("estimator_seeds", np.asarray(producer.aleatoric_estimator_seeds_)),
        *[(f"pool_{key}", value) for key, value in pool.items()],
        *[(f"test_{key}", value) for key, value in test.items()],
    )
    return SharedAleatoric(
        selected_name=screening.selected_name,
        producer=producer,
        pool=pool,
        test=test,
        fit_count=producer.aleatoric_fit_count_,
        storage_mode=producer.aleatoric_storage_mode_,
        retained_model_count=producer.aleatoric_retained_model_count_,
        component_hash=component_hash,
    )


def reconstruct_intervals(arrays):
    center = np.asarray(arrays["center_test"], dtype=float)
    ep_left = center - arrays["epistemic_lower_test"]
    ep_right = arrays["epistemic_upper_test"] - center
    al_median = arrays["aleatoric_test_median"]
    al_left = al_median - arrays["aleatoric_test_lower"]
    al_right = arrays["aleatoric_test_upper"] - al_median
    rebuilt = {}
    for method in METHODS:
        name = method.value
        gamma = float(arrays[f"param_{name}_gamma"])
        lam = float(arrays[f"param_{name}_lambda"])
        beta = float(arrays[f"param_{name}_beta"])
        if method is MethodId.ADDITIVE_OOB:
            left = right = np.full_like(center, gamma)
            scale = 1.0
        elif method in {MethodId.PCS_UQ_OOB, MethodId.PCS_UQ_PLUS_OOB}:
            left, right, scale = ep_left + beta, ep_right + beta, gamma
        else:
            if method is MethodId.CLEAR_ALEATORIC_OOB:
                ep_left = np.zeros_like(ep_left)
                ep_right = np.zeros_like(ep_right)
            left, right, scale = al_left + lam * ep_left + beta, al_right + lam * ep_right + beta, gamma
        rebuilt[name] = np.column_stack([center - scale * left, center + scale * right])
    return rebuilt


def job_paths(out_dir, dataset, seed):
    root = Path(out_dir) / "jobs" / dataset / f"seed_{int(seed)}"
    return {
        "root": root,
        "rows": root / "aligned_oob_rows.csv",
        "arrays": root / "aligned_oob_arrays.npz",
        "meta": root / "aligned_oob_audit.json",
        "failure": root / "aligned_oob_failure.json",
    }


def _atomic_csv(frame, path):
    temporary = path.with_suffix(".tmp.csv")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _atomic_npz(path, arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def _atomic_json(payload, path):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def validate_job(paths, *, dataset, seed, b_ep, b_al, feature_policy):
    try:
        if not all(paths[key].is_file() for key in ("rows", "arrays", "meta")):
            return False
        rows = pd.read_csv(paths["rows"])
        meta = json.loads(paths["meta"].read_text())
        if (
            len(rows) != 6
            or tuple(rows.columns) != ROW_COLUMNS
            or set(rows["method"]) != {method.value for method in METHODS}
        ):
            return False
        expected = (dataset, int(seed), int(b_ep), int(b_al), feature_policy, PROTOCOL.value)
        actual = (
            meta.get("dataset"),
            meta.get("seed"),
            meta.get("B_ep"),
            meta.get("B_al"),
            meta.get("feature_policy"),
            meta.get("protocol"),
        )
        claims = meta.get("claims", {})
        if (
            actual != expected
            or claims.get("two_stage_oob") is not True
            or claims.get("strict_response_exclusion") is not False
            or rows["manifest_hash"].nunique() != 1
            or rows["manifest_hash"].iloc[0] != meta.get("manifest_hash")
        ):
            return False
        with np.load(paths["arrays"], allow_pickle=False) as arrays:
            if (
                str(arrays["manifest_hash"].item()) != meta["manifest_hash"]
                or str(arrays["test_row_hash"].item()) != rows["test_row_hash"].iloc[0]
            ):
                return False
            rebuilt = reconstruct_intervals(arrays)
            return all(
                np.array_equal(rebuilt[name], arrays[f"interval_{name}"])
                for name in rebuilt
            )
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return False


def _metric_row(metric, policy, center_screen, aleatoric_screen, b_ep, b_al, timing):
    method = metric.method
    return {
        "result_family": "aligned",
        "protocol": metric.protocol.value,
        "dataset": metric.dataset,
        "seed": metric.seed,
        "method": method.value,
        "method_description": METHOD_DESCRIPTIONS[method],
        "alpha": metric.alpha,
        "manifest_hash": metric.manifest_hash,
        "test_row_hash": metric.test_row_hash,
        "n_test_expected": metric.n_test_expected,
        "n_test_evaluated": metric.n_test_evaluated,
        "response_range": metric.response_range,
        "coverage": metric.marginal_coverage,
        "mean_width": metric.mean_width,
        "median_width": metric.median_width,
        "mean_width_scaled": metric.mean_width_scaled,
        "median_width_scaled": metric.median_width_scaled,
        "two_sided_pinball_loss": metric.two_sided_pinball_loss,
        "interval_score": metric.interval_score,
        "q": float(policy.gamma) if method is MethodId.ADDITIVE_OOB else None,
        "gamma": None if method is MethodId.ADDITIVE_OOB else float(policy.gamma),
        "lambda": float(policy.optimal_lambda) if method in CLEAR_METHODS else None,
        "beta": float(policy.beta)
        if method in {MethodId.PCS_UQ_PLUS_OOB, MethodId.CLEAR_PLUS_OOB}
        else None,
        "selected_center": center_screen.selected_name,
        "selected_center_r2": center_screen.selected_score,
        "selected_aleatoric": aleatoric_screen.selected_name,
        "selected_aleatoric_rmse": aleatoric_screen.selected_score,
        "B_ep": int(b_ep),
        "B_al": int(b_al),
        **timing,
    }


def run_job(
    dataset,
    *,
    seed,
    data_root,
    out_dir,
    b_ep=B_EP,
    b_al=B_AL,
    n_jobs=1,
    feature_policy=FEATURE_POLICY_ALL,
    resume=True,
):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    paths = job_paths(out_dir, dataset, seed)
    if resume and validate_job(
        paths,
        dataset=dataset,
        seed=seed,
        b_ep=b_ep,
        b_al=b_al,
        feature_policy=feature_policy,
    ):
        return pd.read_csv(paths["rows"]), True

    try:
        X, y, features = load_dataset(dataset, data_root, feature_policy=feature_policy)
        pool_ids, test_ids, screen_train, screen_validation = split_rows(len(y), seed)
        train_pos = _positions(pool_ids, screen_train)
        validation_pos = _positions(pool_ids, screen_validation)
        X_pool, y_pool = X[pool_ids], y[pool_ids]
        X_test, y_test = X[test_ids], y[test_ids]

        center_candidates = build_center_candidates(n_jobs)
        center_screen = screen_center_candidates(
            center_candidates,
            X_pool[train_pos],
            y_pool[train_pos],
            X_pool[validation_pos],
            y_pool[validation_pos],
        )
        aleatoric_candidates = build_aleatoric_candidates(
            _substream_seed(seed, "aleatoric_screen"), n_jobs
        )
        manifest = make_manifest(
            dataset,
            X,
            y,
            features,
            pool_ids,
            test_ids,
            screen_train,
            screen_validation,
            center_candidates,
            center_screen,
            aleatoric_candidates,
            seed=seed,
            b_ep=b_ep,
            b_al=b_al,
            feature_policy=feature_policy,
        )
        bundle = fit_shared_epistemic_oob_bundle(
            X_pool,
            y_pool,
            X_test,
            center_estimator=clone(center_screen.selected_template),
            alpha=ALPHA,
            n_bootstraps=int(b_ep),
            seed=_substream_seed(seed, "epistemic_bootstrap"),
            fit_pool_row_ids=pool_ids,
            test_row_ids=test_ids,
            manifest=manifest,
            storage_mode="predictions_only_model_discarding",
        )
        augmented = np.column_stack([X_pool, bundle.center_train_oob])
        aleatoric_screen = screen_aleatoric_candidates(
            aleatoric_candidates,
            augmented[train_pos],
            bundle.shared_residual_train[train_pos],
            augmented[validation_pos],
            bundle.shared_residual_train[validation_pos],
        )
        aleatoric = fit_shared_aleatoric(
            aleatoric_screen,
            X_pool,
            X_test,
            bundle,
            b_al=b_al,
            seed=seed,
            n_jobs=n_jobs,
            ensure_oob_coverage=int(b_al) < 20,
            storage_mode="predictions_only_model_discarding",
        )
        policies = {
            MethodId.ADDITIVE_OOB: RegressionUQ(method="additive", alpha=ALPHA),
            MethodId.PCS_UQ_OOB: RegressionUQ(method="pcs", alpha=ALPHA, gamma_min=1.0),
            MethodId.PCS_UQ_PLUS_OOB: RegressionUQ(
                method="pcs-plus", alpha=ALPHA, gamma_min=1.0, beta_grid_size=21
            ),
            MethodId.CLEAR_OOB: aleatoric.producer,
            MethodId.CLEAR_PLUS_OOB: RegressionUQ(
                method="clear-plus",
                alpha=ALPHA,
                lambda_grid=LAMBDA_GRID,
                beta_grid_size=21,
            ),
            MethodId.CLEAR_ALEATORIC_OOB: RegressionUQ(
                method="clear-aleatoric", alpha=ALPHA
            ),
        }
        intervals = {}
        method_times = {}
        for method, policy in policies.items():
            started = time.perf_counter()
            policy.calibrate_oob_from_bundle(
                y_pool, bundle, aleatoric=aleatoric.pool if method in CLEAR_METHODS else None
            )
            calibration_seconds = time.perf_counter() - started
            started = time.perf_counter()
            intervals[method] = np.asarray(
                policy.predict_from_bundle(
                    bundle,
                    aleatoric=aleatoric.test if method in CLEAR_METHODS else None,
                ),
                dtype=float,
            )
            method_times[method] = {
                "calibration_seconds": calibration_seconds,
                "prediction_seconds": time.perf_counter() - started,
            }
        for plain, plus in (
            (MethodId.PCS_UQ_OOB, MethodId.PCS_UQ_PLUS_OOB),
            (MethodId.CLEAR_OOB, MethodId.CLEAR_PLUS_OOB),
        ):
            if policies[plus].beta == 0 and not np.array_equal(intervals[plain], intervals[plus]):
                raise AssertionError(f"{plus.value} beta=0 is not identical to {plain.value}")

        test_hash = manifest.test_row_hash
        metrics = [
            strict_paired_regression_metrics(
                y_test,
                intervals[method],
                test_row_ids=tuple(map(int, test_ids)),
                alpha=ALPHA,
                expected_test_row_hash=test_hash,
                protocol=PROTOCOL,
                method=method,
                dataset=dataset,
                seed=int(seed),
                manifest_hash=manifest.manifest_hash,
            )
            for method in METHODS
        ]
        validate_paired_metric_records(metrics, expected_methods=METHODS)
        rows = pd.DataFrame(
            [
                _metric_row(
                    metric,
                    policies[metric.method],
                    center_screen,
                    aleatoric_screen,
                    b_ep,
                    b_al,
                    method_times[metric.method],
                )
                for metric in metrics
            ]
        )
        parameters = {
            method.value: {
                "gamma": float(policy.gamma),
                "lambda": float(
                    1.0 if policy.optimal_lambda is None else policy.optimal_lambda
                ),
                "beta": float(policy.beta),
            }
            for method, policy in policies.items()
        }
        arrays = {
            "y_test": y_test,
            "test_row_ids": test_ids,
            "screen_train_row_ids": screen_train,
            "screen_validation_row_ids": screen_validation,
            "center_pool_oob": bundle.center_train_oob,
            "epistemic_lower_pool_oob": bundle.lower_train_oob,
            "epistemic_upper_pool_oob": bundle.upper_train_oob,
            "center_test": bundle.center_test,
            "epistemic_lower_test": bundle.lower_test,
            "epistemic_upper_test": bundle.upper_test,
            **{f"aleatoric_pool_{key}": value for key, value in aleatoric.pool.items()},
            **{f"aleatoric_test_{key}": value for key, value in aleatoric.test.items()},
            "epistemic_oob_counts": bundle.oob_counts,
            "aleatoric_oob_counts": aleatoric.producer.aleatoric_oob_counts_,
            "fit_pool_row_hash": np.asarray(manifest.fit_pool_row_hash),
            "score_row_hash": np.asarray(manifest.score_row_hash),
            "test_row_hash": np.asarray(test_hash),
            "manifest_hash": np.asarray(manifest.manifest_hash),
            "center_config_hash": np.asarray(manifest.center_config_hash),
            "preprocessor_config_hash": np.asarray(manifest.preprocessor_config_hash),
            **{f"interval_{method.value}": value for method, value in intervals.items()},
            **{
                f"param_{method}_{parameter}": np.asarray(value)
                for method, values in parameters.items()
                for parameter, value in values.items()
            },
        }
        paths["root"].mkdir(parents=True, exist_ok=True)
        _atomic_npz(paths["arrays"], arrays)
        _atomic_json(
            {
                "status": "ok",
                "dataset": dataset,
                "seed": int(seed),
                "alpha": ALPHA,
                "protocol": PROTOCOL.value,
                "B_ep": int(b_ep),
                "B_al": int(b_al),
                "feature_policy": feature_policy,
                "features": list(features),
                "counts": {"original": len(y), "fit_pool": len(pool_ids), "test": len(test_ids)},
                "claims": {"two_stage_oob": True, "strict_response_exclusion": False},
                "manifest_hash": manifest.manifest_hash,
                "manifest": manifest.canonical_data(),
                "center_screening": list(center_screen.records),
                "aleatoric_screening": list(aleatoric_screen.records),
                "selected_center": center_screen.selected_name,
                "selected_aleatoric": aleatoric_screen.selected_name,
                "policy_parameters": parameters,
            },
            paths["meta"],
        )
        _atomic_csv(rows, paths["rows"])
        paths["failure"].unlink(missing_ok=True)
        if not validate_job(paths, dataset=dataset, seed=seed, b_ep=b_ep, b_al=b_al,
                            feature_policy=feature_policy):
            raise RuntimeError("written compact artifacts failed reconstruction")
        return rows, False
    except Exception as exc:
        paths["root"].mkdir(parents=True, exist_ok=True)
        _atomic_json({"status": "fatal", "dataset": dataset, "seed": int(seed),
                      "error": f"{type(exc).__name__}: {exc}"}, paths["failure"])
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--b-ep", type=int, default=B_EP)
    parser.add_argument("--b-al", type=int, default=B_AL)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--feature-policy", choices=FEATURE_POLICIES, default=FEATURE_POLICY_ALL)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)
    if args.seed < 0 or min(args.b_ep, args.b_al, args.n_jobs) <= 0:
        parser.error("seed must be nonnegative and B_ep, B_al, n_jobs must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    rows, resumed = run_job(
        args.dataset,
        seed=args.seed,
        data_root=args.data_root,
        out_dir=args.out_dir,
        b_ep=args.b_ep,
        b_al=args.b_al,
        n_jobs=args.n_jobs,
        feature_policy=args.feature_policy,
        resume=not args.no_resume,
    )
    print(
        f"DONE dataset={args.dataset} seed={args.seed} rows={len(rows)} "
        f"status={'resumed' if resumed else 'computed'}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
