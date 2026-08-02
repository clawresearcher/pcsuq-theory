#!/usr/bin/env python3
"""Resumable aligned practical two-stage-OOB pilot on four regression datasets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback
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

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
SEED = 1729
B_EP = 1000
B_AL = 100
NON_TEST_CAP = 5000
FEATURE_POLICY_ALL = "all_x_csv_columns"
FEATURE_POLICY_LEGACY_COMPUTER_TOP5 = "legacy_computer_top5_ablation"
FEATURE_POLICIES = (
    FEATURE_POLICY_ALL,
    FEATURE_POLICY_LEGACY_COMPUTER_TOP5,
)
DATASETS = (
    "data_computer",
    "data_airfoil",
    "data_concrete",
    "data_energy_efficiency",
)
DATA_ROOT = Path("/root/repos/PCS_UQ/experiments/data/regression")
OUT_DIR = ROOT / "notes" / "unified-uq"
OUT_PREFIX = "pilot_aligned_two_stage_oob_b1000_v1"
METHODS = (
    MethodId.ADDITIVE_OOB,
    MethodId.PCS_UQ_OOB,
    MethodId.PCS_UQ_PLUS_OOB,
    MethodId.CLEAR_OOB,
    MethodId.CLEAR_PLUS_OOB,
    MethodId.CLEAR_ALEATORIC_OOB,
)
METHOD_DESCRIPTIONS = {
    MethodId.ADDITIVE_OOB: "Additive conformal (OOB)",
    MethodId.PCS_UQ_OOB: "PCS-UQ (OOB)",
    MethodId.PCS_UQ_PLUS_OOB: "PCS-UQ+ (OOB)",
    MethodId.CLEAR_OOB: "CLEAR (OOB)",
    MethodId.CLEAR_PLUS_OOB: "CLEAR+ (OOB)",
    MethodId.CLEAR_ALEATORIC_OOB: "Aleatoric-only CLEAR (OOB)",
}


@dataclass(frozen=True)
class ScreeningResult:
    selected_name: str
    selected_score: float
    selected_template: Any
    records: tuple[dict, ...]


@dataclass(frozen=True)
class OobRows:
    outer_non_test_row_ids: tuple[int, ...]
    outer_test_row_ids: tuple[int, ...]
    capped_non_test_row_ids: tuple[int, ...]
    fit_pool_row_ids: tuple[int, ...]
    screen_train_row_ids: tuple[int, ...]
    screen_validation_row_ids: tuple[int, ...]
    test_row_ids: tuple[int, ...]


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
    """Frozen PCS-UQ nine-family order using maintained sklearn penalized CV."""
    n_jobs = int(n_jobs)
    return {
        "XGBoost": XGBRegressor(random_state=42, n_jobs=n_jobs),
        "RandomForest": RandomForestRegressor(
            min_samples_leaf=5,
            max_features=0.33,
            n_estimators=100,
            random_state=42,
            n_jobs=n_jobs,
        ),
        "ExtraTrees": ExtraTreesRegressor(
            min_samples_leaf=5,
            max_features=0.33,
            n_estimators=100,
            random_state=42,
            n_jobs=n_jobs,
        ),
        "AdaBoost": AdaBoostRegressor(random_state=42),
        "OLS": LinearRegression(n_jobs=n_jobs),
        "Ridge": RidgeCV(),
        "Lasso": LassoCV(cv=3, n_jobs=n_jobs),
        "ElasticNet": ElasticNetCV(cv=3, n_jobs=n_jobs),
        "MLP": MLPRegressor(random_state=42, hidden_layer_sizes=(64,)),
    }


def screen_center_candidates(candidates, X_train, y_train, X_validation, y_validation):
    records = []
    best = None
    for order, (name, template) in enumerate(candidates.items()):
        started = time.perf_counter()
        try:
            fitted = clone(template).fit(X_train, y_train)
            prediction = np.asarray(fitted.predict(X_validation), dtype=float).ravel()
            if prediction.shape != np.asarray(y_validation).shape or np.any(
                ~np.isfinite(prediction)
            ):
                raise ValueError("validation predictions are nonfinite or wrong-shaped")
            score = float(r2_score(y_validation, prediction))
            if not math.isfinite(score):
                raise ValueError("validation R2 is nonfinite")
            record = {
                "candidate": name,
                "candidate_order": order,
                "metric": "screen_validation_r2",
                "score": score,
                "status": "ok",
                "error": None,
                "seconds": time.perf_counter() - started,
                "config": _model_config(template),
            }
            if best is None or score > best[0]:
                best = (score, name, template)
        except Exception as exc:  # every candidate failure is part of the audit
            record = {
                "candidate": name,
                "candidate_order": order,
                "metric": "screen_validation_r2",
                "score": None,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": time.perf_counter() - started,
                "config": _model_config(template),
            }
        records.append(record)
    if best is None:
        raise RuntimeError("All center candidates failed screening.")
    return ScreeningResult(best[1], best[0], clone(best[2]), tuple(records))


def build_aleatoric_candidates(seed, n_jobs=1):
    from pygam import ExpectileGAM
    from quantile_forest import RandomForestQuantileRegressor

    return {
        "QRF": RandomForestQuantileRegressor(
            n_estimators=100,
            default_quantiles=0.5,
            min_samples_leaf=10,
            n_jobs=int(n_jobs),
            random_state=int(seed),
        ),
        "QXGB": XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=0.5,
            n_estimators=100,
            tree_method="hist",
            min_child_weight=10,
            n_jobs=int(n_jobs),
            random_state=int(seed),
        ),
        "ExpectileGAM": ExpectileGAM(expectile=0.5, n_splines=10, lam=0.6),
    }


def screen_aleatoric_candidates(
    candidates,
    X_train_augmented,
    residual_train,
    X_validation_augmented,
    residual_validation,
):
    records = []
    best = None
    target = np.asarray(residual_validation, dtype=float).ravel()
    for order, (name, template) in enumerate(candidates.items()):
        started = time.perf_counter()
        try:
            fitted = clone(template).fit(X_train_augmented, residual_train)
            prediction = np.asarray(
                fitted.predict(X_validation_augmented), dtype=float
            ).ravel()
            if prediction.shape != target.shape or np.any(~np.isfinite(prediction)):
                raise ValueError("validation predictions are nonfinite or wrong-shaped")
            rmse = float(np.sqrt(mean_squared_error(target, prediction)))
            record = {
                "candidate": name,
                "candidate_order": order,
                "metric": "signed_oob_residual_rmse",
                "score": rmse,
                "status": "ok",
                "error": None,
                "seconds": time.perf_counter() - started,
                "config": _model_config(template),
            }
            if best is None or rmse < best[0]:
                best = (rmse, name, template)
        except Exception as exc:
            record = {
                "candidate": name,
                "candidate_order": order,
                "metric": "signed_oob_residual_rmse",
                "score": None,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": time.perf_counter() - started,
                "config": _model_config(template),
            }
        records.append(record)
    if best is None:
        raise RuntimeError("All aleatoric candidates failed screening.")
    return ScreeningResult(best[1], best[0], clone(best[2]), tuple(records))


def _aleatoric_kind(name):
    return {"QRF": "qrf", "QXGB": "qxgb", "ExpectileGAM": "gam"}[name]


def split_outer_cap_screen(*, n_rows, seed, non_test_cap):
    row_ids = np.arange(int(n_rows), dtype=np.int64)
    non_test, test = train_test_split(
        row_ids, test_size=0.2, random_state=int(seed), shuffle=True
    )
    if len(non_test) > int(non_test_cap):
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [int(seed), _substream_seed(seed, "non_test_cap")]
            )
        )
        pool = rng.choice(non_test, size=int(non_test_cap), replace=False)
    else:
        pool = non_test.copy()
    screen_train, screen_validation = train_test_split(
        pool, test_size=0.25, random_state=int(seed), shuffle=True
    )
    return OobRows(
        outer_non_test_row_ids=tuple(map(int, non_test)),
        outer_test_row_ids=tuple(map(int, test)),
        capped_non_test_row_ids=tuple(map(int, pool)),
        fit_pool_row_ids=tuple(map(int, pool)),
        screen_train_row_ids=tuple(map(int, screen_train)),
        screen_validation_row_ids=tuple(map(int, screen_validation)),
        test_row_ids=tuple(map(int, test)),
    )


def load_dataset(name, data_root=DATA_ROOT, *, feature_policy=FEATURE_POLICY_ALL):
    """Load one PCS CSV dataset under an explicit feature-scope policy.

    The default is the ordered full ``X.csv`` header for every dataset.  The
    historical computer top-five selection is retained only as a named
    ablation and is never inferred from the dataset name alone.
    """
    if feature_policy not in FEATURE_POLICIES:
        raise ValueError(
            f"Unknown feature_policy {feature_policy!r}; expected one of "
            f"{FEATURE_POLICIES}."
        )
    directory = Path(data_root) / name
    frame = pd.read_csv(directory / "X.csv")
    y = np.loadtxt(directory / "y.csv", dtype=float).ravel()
    if len(frame) != len(y):
        raise ValueError(f"{name}: X/y row mismatch")
    if (
        feature_policy == FEATURE_POLICY_LEGACY_COMPUTER_TOP5
        and name == "data_computer"
    ):
        importance = pd.read_csv(directory / "importances.csv")
        feature_column = "feature" if "feature" in importance else importance.columns[0]
        features = [str(value) for value in importance[feature_column].iloc[:5]]
        missing = [feature for feature in features if feature not in frame]
        if missing:
            raise ValueError(f"{name}: missing top-five features {missing}")
        frame = frame.loc[:, features]
    features = tuple(map(str, frame.columns))
    X = frame.to_numpy(dtype=float)
    if np.any(~np.isfinite(X)) or np.any(~np.isfinite(y)):
        raise ValueError(f"{name}: nonfinite source data are forbidden")
    return X, y, features


def _positions(pool_row_ids, selected_row_ids):
    lookup = {int(row_id): index for index, row_id in enumerate(pool_row_ids)}
    return np.asarray([lookup[int(row_id)] for row_id in selected_row_ids], dtype=np.int64)


def make_manifest(
    *,
    dataset,
    X,
    y,
    features,
    rows,
    center_screen,
    b_ep,
    b_al,
    cap,
    feature_policy=FEATURE_POLICY_ALL,
):
    if feature_policy not in FEATURE_POLICIES:
        raise ValueError(f"Unknown feature_policy {feature_policy!r}")
    center_config = {
        "candidate_order": list(build_center_candidates()),
        "selection": "temporary_screen_validation_r2_desc_top1_order_tie_v1",
        "selected_name": center_screen.selected_name,
        "selected_template": _model_config(center_screen.selected_template),
        "refit_rows": "full_capped_non_test_pool",
    }
    preprocessor = {
        "family": "identity",
        "feature_policy": feature_policy,
        "feature_names": list(features),
        "legacy_computer_top_five_order": (
            list(features)
            if feature_policy == FEATURE_POLICY_LEGACY_COMPUTER_TOP5
            and dataset == "data_computer"
            else None
        ),
        "n_jobs": 1,
    }
    aleatoric_policy = {
        "candidates": ["QRF", "QXGB", "ExpectileGAM"],
        "selection": "temporary_screen_signed_shared_oob_residual_rmse_asc_v1",
        "features": "append_shared_center_oob",
        "target": "y_pool_minus_shared_center_oob",
        "B_al": int(b_al),
        "two_stage_oob": True,
        "strict_response_exclusion": False,
    }
    return OobBenchmarkManifest(
        schema_version="oob_benchmark_manifest_v1",
        protocol=ProtocolId.ALIGNED_TWO_STAGE_OOB_CAPPED_PILOT_V1,
        result_family=ResultFamily.ALIGNED,
        dataset_name=dataset,
        dataset_content_hash=_array_hash(
            ("X", X), ("y", y), ("features", np.asarray(features, dtype="U"))
        ),
        original_row_order_hash=hash_row_ids(tuple(range(len(y)))),
        methods=METHODS,
        alpha=ALPHA,
        split_seed=SEED,
        fit_pool_row_ids=rows.fit_pool_row_ids,
        score_row_ids=rows.fit_pool_row_ids,
        test_row_ids=rows.test_row_ids,
        screen_train_row_ids=rows.screen_train_row_ids,
        screen_validation_row_ids=rows.screen_validation_row_ids,
        row_cap_policy=RowCapPolicy.DECLARED_CAP,
        row_cap=int(cap),
        center_config=center_config,
        center_config_hash=canonical_config_hash(center_config),
        preprocessor_config=preprocessor,
        preprocessor_config_hash=canonical_config_hash(preprocessor),
        preprocessor_fit_row_hash=hash_row_ids(rows.fit_pool_row_ids),
        b_ep=int(b_ep),
        b_al=int(b_al),
        center_aggregation_policy="median",
        bootstrap_aggregation_policy=ALIGNED_AGGREGATION_POLICY_ID,
        gamma_policy_id="exact_rank_pcs_floor_one_clear_unfloored_oob_v1",
        rank_policy_id=EXACT_RANK_POLICY_ID,
        rng_policy_id=ALIGNED_RNG_POLICY_ID,
        aleatoric_learner_policy_hash=canonical_config_hash(aleatoric_policy),
        metric_policy_id=METRIC_POLICY_ID,
        split_algorithm_version="outer80_cap_nontest5000_screen75_25_refit_pool_v1",
        code_version="oob_pilot_runner_v1",
        config_version="frozen_pi_oob_20260711_v1",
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
    seed=SEED,
    n_jobs=1,
    ensure_oob_coverage=False,
    storage_mode="retain_models",
):
    producer = RegressionUQ(
        method="clear",
        alpha=ALPHA,
        n_bootstraps=int(b_al),
        model="linear",
        aleatoric_model=_aleatoric_kind(screening.selected_name),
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
        X_test=(X_test if storage_mode == "predictions_only_model_discarding" else None),
    )
    pool = producer.aleatoric_components_from_bundle(
        X_pool, bundle, split="train_oob"
    )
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


def _atomic_csv(frame, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _atomic_json(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _atomic_npz(path, **arrays):
    temporary = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def dataset_paths(dataset, out_dir=OUT_DIR):
    stem = f"{OUT_PREFIX}_{dataset}"
    root = Path(out_dir)
    return {
        "rows": root / f"{stem}_rows.csv",
        "audit": root / f"{stem}_audit.json",
        "arrays": root / f"{stem}_arrays.npz",
        "fatal": root / f"{stem}_fatal.json",
    }


def _metric_row(metric, policy, timing, *, center_screen, aleatoric_screen, b_ep, b_al):
    method = metric.method
    is_additive = method is MethodId.ADDITIVE_OOB
    lambda_value = (
        policy.optimal_lambda
        if method in {
            MethodId.CLEAR_OOB,
            MethodId.CLEAR_PLUS_OOB,
            MethodId.CLEAR_ALEATORIC_OOB,
        }
        else None
    )
    beta_value = (
        policy.beta
        if method in {MethodId.PCS_UQ_PLUS_OOB, MethodId.CLEAR_PLUS_OOB}
        else None
    )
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
        "q": float(policy.gamma) if is_additive else None,
        "gamma": None if is_additive else float(policy.gamma),
        "lambda": lambda_value,
        "beta": beta_value,
        "selected_center": center_screen.selected_name,
        "selected_center_r2": center_screen.selected_score,
        "selected_aleatoric": aleatoric_screen.selected_name,
        "selected_aleatoric_rmse": aleatoric_screen.selected_score,
        "B_ep": int(b_ep),
        "B_al": int(b_al),
        **timing,
    }


def _run_dataset(dataset, *, b_ep, b_al, out_dir, feature_policy):
    started = time.perf_counter()
    X, y, features = load_dataset(dataset, feature_policy=feature_policy)
    rows = split_outer_cap_screen(n_rows=len(y), seed=SEED, non_test_cap=NON_TEST_CAP)
    pool_ids = np.asarray(rows.fit_pool_row_ids, dtype=np.int64)
    test_ids = np.asarray(rows.test_row_ids, dtype=np.int64)
    screen_train_pos = _positions(pool_ids, rows.screen_train_row_ids)
    screen_validation_pos = _positions(pool_ids, rows.screen_validation_row_ids)
    X_pool, y_pool = X[pool_ids], y[pool_ids]
    X_test, y_test = X[test_ids], y[test_ids]

    phase_times = {}
    start = time.perf_counter()
    center_screen = screen_center_candidates(
        build_center_candidates(),
        X_pool[screen_train_pos],
        y_pool[screen_train_pos],
        X_pool[screen_validation_pos],
        y_pool[screen_validation_pos],
    )
    phase_times["center_screen_seconds"] = time.perf_counter() - start
    manifest = make_manifest(
        dataset=dataset,
        X=X,
        y=y,
        features=features,
        rows=rows,
        center_screen=center_screen,
        b_ep=b_ep,
        b_al=b_al,
        cap=NON_TEST_CAP,
        feature_policy=feature_policy,
    )

    start = time.perf_counter()
    bundle = fit_shared_epistemic_oob_bundle(
        X_pool,
        y_pool,
        X_test,
        center_estimator=clone(center_screen.selected_template),
        alpha=ALPHA,
        n_bootstraps=int(b_ep),
        seed=_substream_seed(SEED, "epistemic_bootstrap"),
        manifest=manifest,
    )
    phase_times["shared_bundle_seconds"] = time.perf_counter() - start
    if len(bundle.fitted_center_models) != int(b_ep):
        raise AssertionError("The full-pool shared bundle did not fit exactly B_ep models.")

    augmented = np.column_stack([X_pool, bundle.center_train_oob])
    start = time.perf_counter()
    aleatoric_screen = screen_aleatoric_candidates(
        build_aleatoric_candidates(_substream_seed(SEED, "aleatoric_screen")),
        augmented[screen_train_pos],
        bundle.shared_residual_train[screen_train_pos],
        augmented[screen_validation_pos],
        bundle.shared_residual_train[screen_validation_pos],
    )
    phase_times["aleatoric_screen_seconds"] = time.perf_counter() - start
    start = time.perf_counter()
    shared_aleatoric = fit_shared_aleatoric(
        aleatoric_screen, X_pool, X_test, bundle, b_al=b_al
    )
    phase_times["aleatoric_fit_predict_seconds"] = time.perf_counter() - start
    if shared_aleatoric.fit_count != 3 * int(b_al):
        raise AssertionError("The shared aleatoric collection was not fit exactly once.")

    policies = {}
    intervals = {}
    method_times = {}

    def evaluate(method, policy):
        start_cal = time.perf_counter()
        policy.calibrate_oob_from_bundle(
            y_pool,
            bundle,
            aleatoric=(
                shared_aleatoric.pool if method in {
                    MethodId.CLEAR_OOB,
                    MethodId.CLEAR_PLUS_OOB,
                    MethodId.CLEAR_ALEATORIC_OOB,
                } else None
            ),
        )
        calibration_seconds = time.perf_counter() - start_cal
        start_pred = time.perf_counter()
        bounds = policy.predict_from_bundle(
            bundle,
            aleatoric=(
                shared_aleatoric.test if method in {
                    MethodId.CLEAR_OOB,
                    MethodId.CLEAR_PLUS_OOB,
                    MethodId.CLEAR_ALEATORIC_OOB,
                } else None
            ),
        )
        policies[method] = policy
        intervals[method] = np.asarray(bounds, dtype=float)
        method_times[method] = {
            "calibration_seconds": calibration_seconds,
            "prediction_seconds": time.perf_counter() - start_pred,
        }

    evaluate(MethodId.ADDITIVE_OOB, RegressionUQ(method="additive", alpha=ALPHA))
    evaluate(
        MethodId.PCS_UQ_OOB,
        RegressionUQ(method="pcs", alpha=ALPHA, gamma_min=1.0),
    )
    evaluate(
        MethodId.PCS_UQ_PLUS_OOB,
        RegressionUQ(
            method="pcs-plus", alpha=ALPHA, gamma_min=1.0, beta_grid_size=21
        ),
    )
    evaluate(MethodId.CLEAR_OOB, shared_aleatoric.producer)
    evaluate(
        MethodId.CLEAR_PLUS_OOB,
        RegressionUQ(
            method="clear-plus",
            alpha=ALPHA,
            lambda_grid=LAMBDA_GRID,
            beta_grid_size=21,
        ),
    )
    evaluate(
        MethodId.CLEAR_ALEATORIC_OOB,
        RegressionUQ(method="clear-aleatoric", alpha=ALPHA),
    )

    # Literal identity is checked at the normalized external-component storage.
    clear_methods = (
        MethodId.CLEAR_OOB,
        MethodId.CLEAR_PLUS_OOB,
        MethodId.CLEAR_ALEATORIC_OOB,
    )
    for method, policy in policies.items():
        if policy.shared_component_bundle_ is not bundle:
            raise AssertionError(f"{method.value} did not retain the literal shared bundle")
    for method in (MethodId.PCS_UQ_OOB, MethodId.PCS_UQ_PLUS_OOB):
        if policies[method].external_components_calib_["epistemic"]["median"] is not bundle.center_train_oob:
            raise AssertionError(f"{method.value} did not consume the literal OOB center")
    for method in clear_methods:
        policy = policies[method]
        for key in ("lower", "median", "upper"):
            if policy.external_components_calib_["aleatoric"][key] is not shared_aleatoric.pool[key]:
                raise AssertionError(f"{method.value} did not consume the literal pool aleatoric {key}")
            if policy.external_components_predict_["aleatoric"][key] is not shared_aleatoric.test[key]:
                raise AssertionError(f"{method.value} did not consume the literal test aleatoric {key}")
        if policy.external_components_calib_["epistemic"]["median"] is not bundle.center_train_oob:
            raise AssertionError(f"{method.value} did not consume the literal shared center")

    identities = {"pcs_plus_beta_zero": None, "clear_plus_beta_zero": None}
    if policies[MethodId.PCS_UQ_PLUS_OOB].beta == 0.0:
        identities["pcs_plus_beta_zero"] = bool(
            np.array_equal(
                intervals[MethodId.PCS_UQ_OOB], intervals[MethodId.PCS_UQ_PLUS_OOB]
            )
        )
        if not identities["pcs_plus_beta_zero"]:
            raise AssertionError("PCS+ selected beta=0 without bitwise PCS identity.")
    if policies[MethodId.CLEAR_PLUS_OOB].beta == 0.0:
        identities["clear_plus_beta_zero"] = bool(
            np.array_equal(
                intervals[MethodId.CLEAR_OOB], intervals[MethodId.CLEAR_PLUS_OOB]
            )
        )
        if not identities["clear_plus_beta_zero"]:
            raise AssertionError("CLEAR+ selected beta=0 without bitwise CLEAR identity.")

    metric_records = []
    metric_rows = []
    for method in METHODS:
        metric = strict_paired_regression_metrics(
            y_test,
            intervals[method],
            test_row_ids=rows.test_row_ids,
            alpha=ALPHA,
            expected_test_row_hash=manifest.test_row_hash,
            protocol=manifest.protocol,
            method=method,
            dataset=dataset,
            seed=SEED,
            manifest_hash=manifest.manifest_hash,
        )
        metric_records.append(metric)
        metric_rows.append(
            _metric_row(
                metric,
                policies[method],
                method_times[method],
                center_screen=center_screen,
                aleatoric_screen=aleatoric_screen,
                b_ep=b_ep,
                b_al=b_al,
            )
        )
    validate_paired_metric_records(metric_records, expected_methods=METHODS)

    paths = dataset_paths(dataset, out_dir)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    producer = shared_aleatoric.producer
    _atomic_npz(
        paths["arrays"],
        fit_pool_row_ids=pool_ids,
        score_row_ids=pool_ids,
        screen_train_row_ids=np.asarray(rows.screen_train_row_ids),
        screen_validation_row_ids=np.asarray(rows.screen_validation_row_ids),
        test_row_ids=test_ids,
        y_test=y_test,
        epistemic_bootstrap_indices=bundle.bootstrap_indices,
        epistemic_oob_mask=bundle.oob_mask,
        epistemic_oob_counts=bundle.oob_counts,
        epistemic_estimator_seeds=bundle.estimator_seeds,
        epistemic_raw_pool_all=bundle.raw_train_all,
        epistemic_raw_pool_oob_masked=bundle.raw_train_oob_masked,
        epistemic_raw_test=bundle.raw_test,
        center_pool_oob=bundle.center_train_oob,
        epistemic_lower_pool_oob=bundle.lower_train_oob,
        epistemic_upper_pool_oob=bundle.upper_train_oob,
        center_test=bundle.center_test,
        epistemic_lower_test=bundle.lower_test,
        epistemic_upper_test=bundle.upper_test,
        shared_signed_oob_residual=bundle.shared_residual_train,
        aleatoric_bootstrap_indices=np.asarray(producer.aleatoric_bootstrap_indices_),
        aleatoric_oob_mask=producer.aleatoric_oob_mask_,
        aleatoric_oob_counts=producer.aleatoric_oob_counts_,
        aleatoric_estimator_seeds=np.asarray(producer.aleatoric_estimator_seeds_),
        **{
            f"aleatoric_raw_pool_oob_{key}": value
            for key, value in producer.aleatoric_raw_pool_oob_masked_.items()
        },
        **{
            f"aleatoric_raw_test_{key}": value
            for key, value in producer.aleatoric_raw_test_.items()
        },
        **{f"aleatoric_pool_{key}": value for key, value in shared_aleatoric.pool.items()},
        **{f"aleatoric_test_{key}": value for key, value in shared_aleatoric.test.items()},
        **{f"interval_{method.value}": intervals[method] for method in METHODS},
    )
    audit = {
        "status": "ok",
        "dataset": dataset,
        "seed": SEED,
        "alpha": ALPHA,
        "feature_policy": feature_policy,
        "features": list(features),
        "legacy_computer_top_five_feature_order": (
            list(features)
            if feature_policy == FEATURE_POLICY_LEGACY_COMPUTER_TOP5
            and dataset == "data_computer"
            else None
        ),
        "counts": {
            "original": len(y),
            "outer_non_test": len(rows.outer_non_test_row_ids),
            "fit_pool": len(pool_ids),
            "score": len(pool_ids),
            "screen_train": len(screen_train_pos),
            "screen_validation": len(screen_validation_pos),
            "test_expected": len(test_ids),
            "test_evaluated": len(test_ids),
        },
        "manifest": manifest.canonical_data(),
        "manifest_hash": manifest.manifest_hash,
        "claims": {
            "two_stage_oob": True,
            "strict_response_exclusion": False,
            "finite_sample_conformal_theory_claim": False,
            "screening_is_selection_only": True,
        },
        "screening_row_hashes": {
            "train": hash_row_ids(rows.screen_train_row_ids),
            "validation": hash_row_ids(rows.screen_validation_row_ids),
        },
        "center_screening": list(center_screen.records),
        "selected_center": center_screen.selected_name,
        "selected_center_r2": center_screen.selected_score,
        "aleatoric_screening": list(aleatoric_screen.records),
        "selected_aleatoric": aleatoric_screen.selected_name,
        "selected_aleatoric_rmse": aleatoric_screen.selected_score,
        "component_hashes": {
            **bundle.component_hashes,
            "bundle_config": bundle.config_hash,
            "aleatoric": shared_aleatoric.component_hash,
        },
        "bootstrap_audit": {
            "arrays_path": str(paths["arrays"]),
            "epistemic_indices_hash": _array_hash(("indices", bundle.bootstrap_indices)),
            "epistemic_mask_hash": _array_hash(("mask", bundle.oob_mask)),
            "epistemic_seeds_hash": _array_hash(("seeds", bundle.estimator_seeds)),
            "epistemic_estimator_seeds": bundle.estimator_seeds.tolist(),
            "epistemic_oob_count_min": int(bundle.oob_counts.min()),
            "epistemic_oob_count_median": float(np.median(bundle.oob_counts)),
            "epistemic_oob_count_max": int(bundle.oob_counts.max()),
            "aleatoric_indices_hash": _array_hash(
                ("indices", np.asarray(producer.aleatoric_bootstrap_indices_))
            ),
            "aleatoric_mask_hash": _array_hash(("mask", producer.aleatoric_oob_mask_)),
            "aleatoric_seeds_hash": _array_hash(
                ("seeds", np.asarray(producer.aleatoric_estimator_seeds_))
            ),
            "aleatoric_estimator_seeds": list(
                map(int, producer.aleatoric_estimator_seeds_)
            ),
            "aleatoric_oob_count_min": int(producer.aleatoric_oob_counts_.min()),
            "aleatoric_oob_count_median": float(np.median(producer.aleatoric_oob_counts_)),
            "aleatoric_oob_count_max": int(producer.aleatoric_oob_counts_.max()),
            "center_fit_count": len(bundle.fitted_center_models),
            "aleatoric_fit_count": shared_aleatoric.fit_count,
        },
        "policy_parameters": {
            row["method"]: {
                "q": row["q"],
                "gamma": row["gamma"],
                "lambda": row["lambda"],
                "beta": row["beta"],
            }
            for row in metric_rows
        },
        "literal_identity_assertions": {
            "center_arrays_shared_all_six": True,
            "aleatoric_objects_shared_clear_three": True,
            **identities,
        },
        "phase_times": phase_times,
        "total_seconds": time.perf_counter() - started,
    }
    _atomic_csv(pd.DataFrame(metric_rows), paths["rows"])
    _atomic_json(audit, paths["audit"])
    if paths["fatal"].exists():
        paths["fatal"].unlink()
    return metric_rows, audit


def run_dataset(
    dataset,
    *,
    b_ep=B_EP,
    b_al=B_AL,
    out_dir=OUT_DIR,
    feature_policy=FEATURE_POLICY_ALL,
    resume=True,
):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}")
    paths = dataset_paths(dataset, out_dir)
    if resume and all(paths[key].exists() for key in ("rows", "audit", "arrays")):
        audit = json.loads(paths["audit"].read_text())
        if (
            audit.get("status") == "ok"
            and audit.get("alpha") == ALPHA
            and audit.get("seed") == SEED
            and audit.get("feature_policy") == feature_policy
            and int(audit["manifest"]["B_ep"]) == int(b_ep)
            and int(audit["manifest"]["B_al"]) == int(b_al)
            and audit.get("claims", {}).get("two_stage_oob") is True
            and audit.get("claims", {}).get("strict_response_exclusion") is False
        ):
            return pd.read_csv(paths["rows"]).to_dict("records"), audit
    try:
        return _run_dataset(
            dataset,
            b_ep=b_ep,
            b_al=b_al,
            out_dir=out_dir,
            feature_policy=feature_policy,
        )
    except Exception as exc:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        _atomic_json(
            {
                "status": "fatal",
                "dataset": dataset,
                "seed": SEED,
                "alpha": ALPHA,
                "B_ep": int(b_ep),
                "B_al": int(b_al),
                "feature_policy": feature_policy,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "timestamp_unix": time.time(),
            },
            paths["fatal"],
        )
        raise


def aggregate_completed(*, out_dir=OUT_DIR):
    frames = []
    audits = []
    for dataset in DATASETS:
        paths = dataset_paths(dataset, out_dir)
        if not paths["rows"].exists() or not paths["audit"].exists():
            raise FileNotFoundError(f"Missing completed OOB artifacts for {dataset}")
        frames.append(pd.read_csv(paths["rows"]))
        audits.append(json.loads(paths["audit"].read_text()))
    combined = pd.concat(frames, ignore_index=True)
    _atomic_csv(combined, Path(out_dir) / f"{OUT_PREFIX}_rows.csv")
    _atomic_json(audits, Path(out_dir) / f"{OUT_PREFIX}_summary.json")
    return combined


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--b-ep", type=int, default=B_EP)
    parser.add_argument("--b-al", type=int, default=B_AL)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument(
        "--feature-policy", choices=FEATURE_POLICIES, default=FEATURE_POLICY_ALL
    )
    args = parser.parse_args(argv)
    if sum([bool(args.dataset), args.all, args.aggregate_only]) != 1:
        parser.error("choose exactly one of --dataset, --all, or --aggregate-only")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.aggregate_only:
        aggregate_completed(out_dir=args.out_dir)
        return 0
    datasets = DATASETS if args.all else (args.dataset,)
    failures = []
    for dataset in datasets:
        print(f"[{dataset}] start", flush=True)
        try:
            rows, audit = run_dataset(
                dataset,
                b_ep=args.b_ep,
                b_al=args.b_al,
                out_dir=args.out_dir,
                feature_policy=args.feature_policy,
                resume=not args.no_resume,
            )
            print(
                f"[{dataset}] ok rows={len(rows)} seconds={audit.get('total_seconds', 'resumed')}",
                flush=True,
            )
        except Exception as exc:
            failures.append(dataset)
            print(f"[{dataset}] FATAL {type(exc).__name__}: {exc}", flush=True)
    if failures:
        print(f"fatal datasets: {failures}", flush=True)
        return 1
    if args.all:
        aggregate_completed(out_dir=args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
