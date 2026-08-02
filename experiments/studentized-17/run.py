#!/usr/bin/env python3
# ruff: noqa: E402
"""Development runner for fixed and approximate-OOB studentized conformal."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from quantile_forest import RandomForestQuantileRegressor
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from component_bundle import fit_shared_epistemic_oob_bundle  # noqa: E402
from unified_uq import RegressionUQ  # noqa: E402


ALPHA = 0.1
CONFIG_VERSION = "studentized_17_development_v3_uncapped"
FIXED_PROTOCOL = "fixed_uncapped_development"
OOB_PROTOCOL = "two_stage_approximately_oob"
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


class ResumeIdentityError(RuntimeError):
    """A complete artifact exists, but not for the requested protocol identity."""


class UnattainableCalibrationError(RuntimeError):
    """The finite-sample rank or selected studentized score is unattainable."""

    def __init__(self, result: "ExactRankResult"):
        self.result = result
        super().__init__(
            f"unattainable conformal calibration: reason={result.reason}, "
            f"n={result.count}, rank={result.rank}, q={result.q}"
        )


@dataclass(frozen=True)
class Candidate:
    label: str
    track: str
    center_model: str | None
    scale_model: str
    target: str
    floor_policy: str
    inner_train_fraction: float | None = None
    scale_selection: str = "fixed"
    residual_source: str = "in_sample"

    def __post_init__(self) -> None:
        if self.residual_source not in {"in_sample", "oof5"}:
            raise ValueError(f"unknown fixed residual source: {self.residual_source}")
        if self.scale_model in {"qrf_q90", "qxgb_q90"} and self.target != "abs":
            raise ValueError("q90 scale learners require the untransformed abs target")


@dataclass(frozen=True)
class ExactRankResult:
    count: int
    rank: int
    q: float
    attainable: bool
    reason: str | None


@dataclass(frozen=True)
class TargetTransform:
    name: str
    delta: float
    scale_reference: float


@dataclass(frozen=True)
class BootstrapPlan:
    requested_fits: int
    effective_fits: int
    maximum_fits: int
    indices: np.ndarray
    estimator_seeds: np.ndarray
    oob_mask: np.ndarray
    oob_counts: np.ndarray


@dataclass(frozen=True)
class ScaleBundle:
    bootstrap_plan: BootstrapPlan
    transformed_pool_predictions: np.ndarray
    original_scale_pool_predictions: np.ndarray
    original_scale_test_predictions: np.ndarray
    raw_scale_pool: np.ndarray
    raw_scale_test: np.ndarray
    component_hash: str
    fit_seconds: float
    predict_seconds: float


@dataclass(frozen=True)
class OofResidualTarget:
    center_predictions: np.ndarray
    residuals: np.ndarray
    fold_assignment: np.ndarray
    construction_seconds: float


FIXED_CANDIDATES = {
    item.label: item
    for item in (
        Candidate(
            "source_rf_rf_abs_50",
            "fixed",
            "source_rf",
            "source_rf",
            "abs",
            "source_no_relative_floor",
            0.50,
        ),
        Candidate(
            "xgb_rf_abs_50",
            "fixed",
            "source_xgb",
            "source_rf",
            "abs",
            "median_fraction_0.05",
            0.50,
        ),
        Candidate(
            "xgb_xgb_abs_50",
            "fixed",
            "source_xgb",
            "source_xgb",
            "abs",
            "median_fraction_0.05",
            0.50,
        ),
        Candidate(
            "xgb_et_abs_50",
            "fixed",
            "source_xgb",
            "source_et",
            "abs",
            "median_fraction_0.05",
            0.50,
        ),
        Candidate(
            "xgb_rf_squared_50",
            "fixed",
            "source_xgb",
            "source_rf",
            "squared",
            "median_fraction_0.05",
            0.50,
        ),
        Candidate(
            "xgb_rf_logabs_50",
            "fixed",
            "source_xgb",
            "source_rf",
            "logabs",
            "median_fraction_0.05",
            0.50,
        ),
        Candidate(
            "xgb_rf_abs_75",
            "fixed",
            "source_xgb",
            "source_rf",
            "abs",
            "median_fraction_0.05",
            0.75,
        ),
        Candidate(
            "source_rf_rf_abs_75",
            "fixed",
            "source_rf",
            "source_rf",
            "abs",
            "source_no_relative_floor",
            0.75,
        ),
        Candidate(
            "xgb_rf_abs_oof5_75",
            "fixed",
            "source_xgb",
            "source_rf",
            "abs",
            "median_fraction_0.05",
            0.75,
            residual_source="oof5",
        ),
        Candidate(
            "xgb_qrf_q90_oof5_75",
            "fixed",
            "source_xgb",
            "qrf_q90",
            "abs",
            "median_fraction_0.05",
            0.75,
            residual_source="oof5",
        ),
        Candidate(
            "xgb_qxgb_q90_oof5_75",
            "fixed",
            "source_xgb",
            "qxgb_q90",
            "abs",
            "median_fraction_0.05",
            0.75,
            residual_source="oof5",
        ),
    )
}
OOB_CANDIDATES = {
    item.label: item
    for item in (
        Candidate(
            "oob_screened_abs",
            "oob",
            None,
            "screened",
            "abs",
            "median_fraction_0.05",
            scale_selection="screened",
        ),
        Candidate(
            "oob_selected_center_clone_abs",
            "oob",
            None,
            "selected_center_clone",
            "abs",
            "median_fraction_0.05",
            scale_selection="selected_center_clone",
        ),
        Candidate(
            "oob_screened_squared",
            "oob",
            None,
            "screened",
            "squared",
            "median_fraction_0.05",
            scale_selection="screened",
        ),
        Candidate(
            "oob_screened_logabs",
            "oob",
            None,
            "screened",
            "logabs",
            "median_fraction_0.05",
            scale_selection="screened",
        ),
    )
}
CANDIDATE_REGISTRY = {**FIXED_CANDIDATES, **OOB_CANDIDATES}


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return "NaN"
        return "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def canonical_hash(value: Any) -> str:
    payload = json.dumps(
        _jsonable(value), sort_keys=True, separators=(",", ":")
    ).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def array_hash(*named_arrays: tuple[str, Any]) -> str:
    digest = hashlib.sha256()
    for name, values in named_arrays:
        array = np.ascontiguousarray(np.asarray(values))
        digest.update(str(name).encode())
        digest.update(b"\0")
        digest.update(array.dtype.str.encode())
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return "sha256:" + digest.hexdigest()


def row_hash(row_ids: np.ndarray) -> str:
    return array_hash(("row_ids", np.asarray(row_ids, dtype=np.int64)))


def model_config(model: Any) -> dict[str, Any]:
    return {
        "class": f"{type(model).__module__}.{type(model).__qualname__}",
        "params": _jsonable(model.get_params(deep=True)),
    }


def _substream_seed(seed: int, role: str) -> int:
    role_code = int.from_bytes(hashlib.sha256(role.encode()).digest()[:4], "little")
    child = np.random.SeedSequence([int(seed), role_code]).generate_state(1)[0]
    return int(child % (2**31 - 1))


def build_model(name: str) -> Any:
    common = {
        "min_samples_leaf": 5,
        "max_features": 0.33,
        "n_estimators": 100,
        "random_state": 42,
        "n_jobs": 1,
    }
    if name == "source_rf":
        return RandomForestRegressor(**common)
    if name == "source_et":
        return ExtraTreesRegressor(**common)
    if name == "source_xgb":
        return XGBRegressor(random_state=42, n_jobs=1)
    if name == "qrf_q90":
        return RandomForestQuantileRegressor(
            n_estimators=100,
            default_quantiles=0.9,
            min_samples_leaf=5,
            max_features=0.33,
            random_state=42,
            n_jobs=1,
        )
    if name == "qxgb_q90":
        return XGBRegressor(
            objective="reg:quantileerror",
            quantile_alpha=0.9,
            random_state=42,
            n_jobs=1,
        )
    raise ValueError(f"unknown model name: {name}")


def build_center_screening_candidates() -> dict[str, Any]:
    """Match the current aligned runner's nine single-thread center families."""
    return {
        "XGBoost": build_model("source_xgb"),
        "RandomForest": build_model("source_rf"),
        "ExtraTrees": build_model("source_et"),
        "AdaBoost": __import__(
            "sklearn.ensemble", fromlist=["AdaBoostRegressor"]
        ).AdaBoostRegressor(random_state=42),
        "OLS": LinearRegression(n_jobs=1),
        "Ridge": RidgeCV(),
        "Lasso": LassoCV(cv=3, n_jobs=1),
        "ElasticNet": ElasticNetCV(cv=3, n_jobs=1),
        "MLP": MLPRegressor(random_state=42, hidden_layer_sizes=(64,)),
    }


def load_dataset(name: str, data_root: Path) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset: {name}")
    directory = Path(data_root) / name
    frame = pd.read_csv(directory / "X.csv")
    y = np.loadtxt(directory / "y.csv", dtype=float).ravel()
    X = frame.to_numpy(dtype=float)
    if len(X) != len(y):
        raise ValueError(f"{name}: X/y row mismatch")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(f"{name}: nonfinite source data")
    return X, y, tuple(map(str, frame.columns))


def fixed_split_rows(
    n_rows: int, seed: int, inner_train_fraction: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pool_ids, test_ids = train_test_split(
        np.arange(int(n_rows), dtype=np.int64),
        train_size=0.8,
        random_state=int(seed),
        shuffle=True,
    )
    pool_ids = np.asarray(pool_ids, dtype=np.int64)
    train_ids, calibration_ids = train_test_split(
        pool_ids,
        train_size=float(inner_train_fraction),
        random_state=int(seed),
        shuffle=True,
    )
    return pool_ids, np.asarray(test_ids), np.asarray(train_ids), np.asarray(calibration_ids)


def oob_split_rows(
    n_rows: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pool_ids, test_ids = train_test_split(
        np.arange(int(n_rows), dtype=np.int64),
        test_size=0.2,
        random_state=int(seed),
        shuffle=True,
    )
    screen_train_ids, screen_validation_ids = train_test_split(
        pool_ids,
        test_size=0.25,
        random_state=int(seed),
        shuffle=True,
    )
    return (
        np.asarray(pool_ids),
        np.asarray(test_ids),
        np.asarray(screen_train_ids),
        np.asarray(screen_validation_ids),
    )


def positions(pool_ids: np.ndarray, selected_ids: np.ndarray) -> np.ndarray:
    lookup = {int(row): index for index, row in enumerate(pool_ids)}
    return np.asarray([lookup[int(row)] for row in selected_ids], dtype=np.int64)


def fit_oof5_residual_target(
    X_train: np.ndarray,
    y_train: np.ndarray,
    center_template: Any,
    seed: int,
) -> OofResidualTarget:
    """Cross-fit one center prediction per supplied inner-training row."""
    X_values = np.asarray(X_train, dtype=float)
    y_values = np.asarray(y_train, dtype=float).ravel()
    if len(X_values) != len(y_values):
        raise ValueError("OOF center X/y row mismatch")
    predictions = np.full(len(y_values), np.nan)
    fold_assignment = np.full(len(y_values), -1, dtype=np.int64)
    write_count = np.zeros(len(y_values), dtype=np.int64)
    started = time.perf_counter()
    splitter = KFold(n_splits=5, shuffle=True, random_state=int(seed))
    for fold, (fit_positions, heldout_positions) in enumerate(splitter.split(X_values)):
        model = clone(center_template).fit(
            X_values[fit_positions], y_values[fit_positions]
        )
        predictions[heldout_positions] = np.asarray(
            model.predict(X_values[heldout_positions]), dtype=float
        ).ravel()
        fold_assignment[heldout_positions] = fold
        write_count[heldout_positions] += 1
    seconds = time.perf_counter() - started
    if (
        np.any(write_count != 1)
        or np.any(fold_assignment < 0)
        or not np.isfinite(predictions).all()
    ):
        raise AssertionError("OOF5 did not produce exactly one finite prediction per row")
    return OofResidualTarget(
        center_predictions=predictions,
        residuals=np.abs(y_values - predictions),
        fold_assignment=fold_assignment,
        construction_seconds=seconds,
    )


def exact_rank(scores: np.ndarray, alpha: float = ALPHA) -> ExactRankResult:
    values = np.asarray(scores, dtype=float).ravel()
    if not len(values) or np.isnan(values).any() or np.isneginf(values).any():
        raise ValueError("scores must be nonempty and contain no NaN or -inf")
    rank_decimal = (
        Decimal(len(values) + 1) * (Decimal(1) - Decimal(str(alpha)))
    )
    rank = int(rank_decimal.to_integral_value(rounding="ROUND_CEILING"))
    if rank == len(values) + 1:
        return ExactRankResult(len(values), rank, math.inf, False, "rank_n_plus_one")
    q = float(np.sort(values)[rank - 1])
    if not math.isfinite(q):
        return ExactRankResult(len(values), rank, q, False, "selected_score_infinite")
    return ExactRankResult(len(values), rank, q, True, None)


def studentized_scores(
    y: np.ndarray, center: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    residual = np.abs(np.asarray(y, dtype=float) - np.asarray(center, dtype=float))
    scale_values = np.asarray(scale, dtype=float)
    if residual.shape != scale_values.shape or np.any(scale_values < 0):
        raise ValueError("residual and nonnegative scale arrays must have matching shapes")
    scores = np.zeros_like(residual)
    positive_scale = scale_values > 0
    scores[positive_scale] = residual[positive_scale] / scale_values[positive_scale]
    scores[(~positive_scale) & (residual > 0)] = math.inf
    return scores


def calibrate_and_predict(
    method: str,
    y_score: np.ndarray,
    center_score: np.ndarray,
    center_test: np.ndarray,
    *,
    scale_score: np.ndarray | None = None,
    scale_test: np.ndarray | None = None,
    alpha: float = ALPHA,
) -> tuple[RegressionUQ, np.ndarray, ExactRankResult]:
    if method not in {"additive", "studentized"}:
        raise ValueError("method must be additive or studentized")
    scores = (
        np.abs(np.asarray(y_score) - np.asarray(center_score))
        if method == "additive"
        else studentized_scores(y_score, center_score, scale_score)
    )
    manual = exact_rank(scores, alpha)
    policy = RegressionUQ(method=method, alpha=str(alpha))
    try:
        policy.calibrate_from_center(y_score, center_score, scale=scale_score)
    except RuntimeError as exc:
        if not manual.attainable:
            raise UnattainableCalibrationError(manual) from exc
        raise
    if not manual.attainable or not math.isfinite(float(policy.gamma)):
        raise UnattainableCalibrationError(manual)
    if float(policy.gamma) != manual.q:
        raise AssertionError("RegressionUQ disagrees with the independent direct rank")
    intervals = policy.predict_from_center(center_test, scale=scale_test)
    return policy, np.asarray(intervals, dtype=float), manual


def prepare_scale_target(
    residual: np.ndarray, target: str, response: np.ndarray
) -> tuple[np.ndarray, TargetTransform]:
    absolute = np.abs(np.asarray(residual, dtype=float).ravel())
    response_values = np.asarray(response, dtype=float).ravel()
    if target == "abs":
        return absolute, TargetTransform(target, 0.0, 0.0)
    if target == "squared":
        return absolute**2, TargetTransform(target, 0.0, 0.0)
    if target != "logabs":
        raise ValueError(f"unknown target transform: {target}")
    positive = absolute[absolute > 0]
    response_range = float(np.ptp(response_values))
    reference = float(np.median(positive)) if len(positive) else response_range
    if not math.isfinite(reference) or reference <= 0:
        reference = float(np.finfo(float).tiny)
    delta = 1e-6 * reference
    return (
        np.log(absolute + delta),
        TargetTransform(target, delta, reference),
    )


def inverse_scale_prediction(
    prediction: np.ndarray, transform: TargetTransform
) -> np.ndarray:
    values = np.asarray(prediction, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("scale learner returned nonfinite predictions")
    if transform.name == "abs":
        original = values
    elif transform.name == "squared":
        original = np.sqrt(np.maximum(values, 0.0))
    elif transform.name == "logabs":
        original = np.exp(values) - transform.delta
    else:
        raise ValueError(f"unknown target transform: {transform.name}")
    return np.maximum(original, 0.0)


def apply_scale_floor(
    raw_scale: np.ndarray,
    training_residual: np.ndarray,
    training_response: np.ndarray,
    policy: str,
) -> tuple[np.ndarray, float]:
    raw = np.asarray(raw_scale, dtype=float)
    if np.any(raw < 0) or not np.isfinite(raw).all():
        raise ValueError("raw scales must be finite and nonnegative before flooring")
    if policy == "source_no_relative_floor":
        floor = 0.0
    elif policy == "median_fraction_0.05":
        positive = np.abs(np.asarray(training_residual, dtype=float))
        positive = positive[positive > 0]
        median_term = 0.0 if not len(positive) else 0.05 * float(np.median(positive))
        range_term = 1e-12 * float(np.ptp(np.asarray(training_response, dtype=float)))
        floor = max(range_term, median_term)
    else:
        raise ValueError(f"unknown floor policy: {policy}")
    return np.maximum(raw, floor), float(floor)


def coverage_completed_bootstrap_plan(
    n_rows: int,
    requested_fits: int,
    seed: int,
    *,
    maximum_extra_fits: int = 200,
) -> BootstrapPlan:
    n_rows = int(n_rows)
    requested_fits = int(requested_fits)
    maximum_fits = requested_fits + int(maximum_extra_fits)
    if n_rows < 2 or requested_fits <= 0 or maximum_extra_fits < 0:
        raise ValueError("coverage completion needs n_rows>=2 and positive fit counts")
    root = np.random.SeedSequence(int(seed))
    index_stream, estimator_stream = root.spawn(2)
    index_rng = np.random.default_rng(index_stream)
    estimator_rng = np.random.default_rng(estimator_stream)
    indices: list[np.ndarray] = []
    seeds: list[int] = []
    counts = np.zeros(n_rows, dtype=np.int64)
    while len(indices) < requested_fits or np.any(counts == 0):
        if len(indices) >= maximum_fits:
            missing = np.flatnonzero(counts == 0)
            raise RuntimeError(
                f"OOB coverage completion exceeded {maximum_fits} fits; "
                f"missing rows={missing[:20].tolist()}"
            )
        draw = index_rng.integers(0, n_rows, size=n_rows, dtype=np.int64)
        omitted = np.ones(n_rows, dtype=bool)
        omitted[np.unique(draw)] = False
        counts += omitted
        indices.append(draw)
        seeds.append(int(estimator_rng.integers(0, 2**31 - 1)))
    index_array = np.asarray(indices, dtype=np.int64)
    oob_mask = np.ones((len(index_array), n_rows), dtype=bool)
    for fit_index, draw in enumerate(index_array):
        oob_mask[fit_index, np.unique(draw)] = False
    checked_counts = oob_mask.sum(axis=0).astype(np.int64)
    if not np.array_equal(counts, checked_counts) or np.any(checked_counts == 0):
        raise AssertionError("invalid completed bootstrap plan")
    return BootstrapPlan(
        requested_fits=requested_fits,
        effective_fits=len(index_array),
        maximum_fits=maximum_fits,
        indices=index_array,
        estimator_seeds=np.asarray(seeds, dtype=np.int64),
        oob_mask=oob_mask,
        oob_counts=checked_counts,
    )


def aggregate_oob_median(predictions: np.ndarray, oob_mask: np.ndarray) -> np.ndarray:
    values = np.asarray(predictions, dtype=float)
    mask = np.asarray(oob_mask, dtype=bool)
    if values.shape != mask.shape:
        raise ValueError("predictions and OOB mask must have matching shapes")
    output = np.empty(values.shape[1], dtype=float)
    for row in range(values.shape[1]):
        eligible = values[mask[:, row], row]
        if not len(eligible):
            raise ValueError(f"row {row} has no OOB scale prediction")
        output[row] = np.median(eligible)
    return output


def fit_bagged_scale_bundle(
    X_pool: np.ndarray,
    transformed_target: np.ndarray,
    X_test: np.ndarray,
    template: Any,
    transform: TargetTransform,
    plan: BootstrapPlan,
) -> ScaleBundle:
    X_pool = np.asarray(X_pool, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    target = np.asarray(transformed_target, dtype=float).ravel()
    if len(X_pool) != len(target) or plan.indices.shape[1] != len(X_pool):
        raise ValueError("scale bundle pool/target/bootstrap row mismatch")
    transformed_pool = np.empty((plan.effective_fits, len(X_pool)), dtype=float)
    original_test = np.empty((plan.effective_fits, len(X_test)), dtype=float)
    fit_seconds = 0.0
    predict_seconds = 0.0
    for fit_index, (indices, estimator_seed) in enumerate(
        zip(plan.indices, plan.estimator_seeds)
    ):
        model = clone(template)
        params = model.get_params(deep=False)
        if "random_state" in params:
            model.set_params(random_state=int(estimator_seed))
        started = time.perf_counter()
        model.fit(X_pool[indices], target[indices])
        fit_seconds += time.perf_counter() - started
        started = time.perf_counter()
        pool_prediction = np.asarray(model.predict(X_pool), dtype=float).ravel()
        test_prediction = np.asarray(model.predict(X_test), dtype=float).ravel()
        predict_seconds += time.perf_counter() - started
        if pool_prediction.shape != (len(X_pool),) or test_prediction.shape != (
            len(X_test),
        ):
            raise ValueError("scale learner returned wrong-shaped predictions")
        transformed_pool[fit_index] = pool_prediction
        original_test[fit_index] = inverse_scale_prediction(test_prediction, transform)
    original_pool = inverse_scale_prediction(transformed_pool, transform)
    raw_pool = aggregate_oob_median(original_pool, plan.oob_mask)
    raw_test = np.median(original_test, axis=0)
    component_hash = array_hash(
        ("bootstrap_indices", plan.indices),
        ("estimator_seeds", plan.estimator_seeds),
        ("oob_mask", plan.oob_mask),
        ("raw_scale_pool", raw_pool),
        ("raw_scale_test", raw_test),
    )
    return ScaleBundle(
        bootstrap_plan=plan,
        transformed_pool_predictions=transformed_pool,
        original_scale_pool_predictions=original_pool,
        original_scale_test_predictions=original_test,
        raw_scale_pool=raw_pool,
        raw_scale_test=raw_test,
        component_hash=component_hash,
        fit_seconds=fit_seconds,
        predict_seconds=predict_seconds,
    )


def screen_center_candidates(
    candidates: Mapping[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
) -> tuple[str, Any, list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    best: tuple[float, str, Any] | None = None
    for order, (name, template) in enumerate(candidates.items()):
        started = time.perf_counter()
        try:
            model = clone(template).fit(X_train, y_train)
            prediction = np.asarray(model.predict(X_validation), dtype=float).ravel()
            score = float(r2_score(y_validation, prediction))
            if not math.isfinite(score):
                raise ValueError("nonfinite validation R2")
            record = {
                "candidate": name,
                "candidate_order": order,
                "metric": "screen_validation_r2",
                "score": score,
                "status": "ok",
                "error": None,
                "seconds": time.perf_counter() - started,
                "config": model_config(template),
            }
            if best is None or score > best[0]:
                best = (score, name, template)
        except Exception as exc:  # candidate failures are protocol evidence
            record = {
                "candidate": name,
                "candidate_order": order,
                "metric": "screen_validation_r2",
                "score": None,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": time.perf_counter() - started,
                "config": model_config(template),
            }
        records.append(record)
    if best is None:
        raise RuntimeError("all center screening candidates failed")
    return best[1], clone(best[2]), records


def build_scale_screening_candidates(selected_center: Any) -> dict[str, Any]:
    return {
        "selected_center_clone": clone(selected_center),
        "RandomForest": build_model("source_rf"),
        "ExtraTrees": build_model("source_et"),
        "XGBoost": build_model("source_xgb"),
    }


def screen_scale_candidates(
    candidates: Mapping[str, Any],
    X_train: np.ndarray,
    transformed_train: np.ndarray,
    X_validation: np.ndarray,
    validation_absolute_residual: np.ndarray,
    transform: TargetTransform,
) -> tuple[str, Any, list[dict[str, Any]]]:
    """Select by held-out MAE in the original absolute-residual units."""
    records: list[dict[str, Any]] = []
    best: tuple[float, str, Any] | None = None
    for order, (name, template) in enumerate(candidates.items()):
        started = time.perf_counter()
        try:
            model = clone(template).fit(X_train, transformed_train)
            transformed_prediction = np.asarray(
                model.predict(X_validation), dtype=float
            ).ravel()
            prediction = inverse_scale_prediction(transformed_prediction, transform)
            score = float(mean_absolute_error(validation_absolute_residual, prediction))
            if not math.isfinite(score):
                raise ValueError("nonfinite validation MAE")
            record = {
                "candidate": name,
                "candidate_order": order,
                "metric": "absolute_oob_residual_mae",
                "score": score,
                "status": "ok",
                "error": None,
                "seconds": time.perf_counter() - started,
                "config": model_config(template),
            }
            if best is None or score < best[0]:
                best = (score, name, template)
        except Exception as exc:  # candidate failures are protocol evidence
            record = {
                "candidate": name,
                "candidate_order": order,
                "metric": "absolute_oob_residual_mae",
                "score": None,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "seconds": time.perf_counter() - started,
                "config": model_config(template),
            }
        records.append(record)
    if best is None:
        raise RuntimeError("all scale screening candidates failed")
    return best[1], clone(best[2]), records


def regression_metrics(
    y: np.ndarray, intervals: np.ndarray, alpha: float = ALPHA
) -> dict[str, float]:
    y = np.asarray(y, dtype=float).ravel()
    bounds = np.asarray(intervals, dtype=float)
    if bounds.shape != (len(y), 2) or not np.isfinite(bounds).all():
        raise ValueError("metric intervals must be finite n-by-2 bounds")
    lower, upper = bounds[:, 0], bounds[:, 1]
    width = upper - lower
    if np.any(width < 0):
        raise ValueError("interval lower bound exceeds upper bound")
    lower_residual = y - lower
    upper_residual = y - upper
    lower_loss = np.where(
        lower_residual >= 0,
        (alpha / 2) * lower_residual,
        (alpha / 2 - 1) * lower_residual,
    )
    upper_loss = np.where(
        upper_residual >= 0,
        (1 - alpha / 2) * upper_residual,
        (-alpha / 2) * upper_residual,
    )
    halved_pinball = float(np.mean(lower_loss + upper_loss) / 2)
    response_range = float(np.ptp(y))
    mean_width = float(np.mean(width))
    median_width = float(np.median(width))
    return {
        "coverage": float(np.mean((lower <= y) & (y <= upper))),
        "mean_width": mean_width,
        "median_width": median_width,
        "mean_width_scaled": mean_width / response_range if response_range else math.nan,
        "median_width_scaled": median_width / response_range if response_range else math.nan,
        "halved_two_sided_pinball": halved_pinball,
        "interval_score": (4 / alpha) * halved_pinball,
        "response_range": response_range,
    }


def _scale_diagnostics(
    raw_score: np.ndarray,
    processed_score: np.ndarray,
    raw_test: np.ndarray,
    processed_test: np.ndarray,
    floor: float,
) -> dict[str, float | int]:
    combined_raw = np.concatenate([raw_score, raw_test])
    combined_processed = np.concatenate([processed_score, processed_test])
    return {
        "scale_min": float(np.min(combined_processed)),
        "scale_median": float(np.median(combined_processed)),
        "scale_max": float(np.max(combined_processed)),
        "scale_floor": float(floor),
        "scale_raw_zero_count": int(np.sum(combined_raw == 0)),
        "scale_processed_zero_count": int(np.sum(combined_processed == 0)),
    }


def _method_row(
    *,
    dataset: str,
    seed: int,
    track: str,
    protocol: str,
    candidate: Candidate,
    method: str,
    q: float,
    metrics: dict[str, float],
    scale_diagnostics: dict[str, float | int],
    selected_center: str,
    selected_scale: str,
    row_hashes: Mapping[str, str],
    counts: Mapping[str, int],
    center_component_hash: str,
    scale_component_hash: str,
    center_fit_seconds: float,
    scale_fit_seconds: float,
    calibrate_predict_seconds: float,
    predict_seconds: float,
    requested_b_ep: int | None,
    effective_b_ep: int | None,
    requested_b_scale: int | None,
    effective_b_scale: int | None,
) -> dict[str, Any]:
    charged_scale_seconds = scale_fit_seconds if method == "studentized" else 0.0
    return {
        "development_role": "candidate_development_not_final_benchmark",
        "track": track,
        "protocol": protocol,
        "strict_response_exclusion": False if track == "oob" else None,
        "dataset": dataset,
        "seed": int(seed),
        "candidate": candidate.label,
        "method": method,
        "alpha": ALPHA,
        "target": candidate.target,
        "residual_source": (
            candidate.residual_source if track == "fixed" else "shared_oob_center"
        ),
        "floor_policy": candidate.floor_policy,
        "inner_train_fraction": candidate.inner_train_fraction,
        "selected_center": selected_center,
        "selected_scale": selected_scale,
        "q": float(q),
        **metrics,
        **scale_diagnostics,
        "scale_used": method == "studentized",
        **row_hashes,
        **counts,
        "center_component_hash": center_component_hash,
        "scale_component_hash": scale_component_hash,
        "center_fit_seconds": float(center_fit_seconds),
        "scale_fit_seconds": float(charged_scale_seconds),
        "calibrate_predict_seconds": float(calibrate_predict_seconds),
        "fit_seconds": float(center_fit_seconds + charged_scale_seconds),
        "predict_seconds": float(predict_seconds),
        "B_ep_requested": requested_b_ep,
        "B_ep_effective": effective_b_ep,
        "B_scale_requested": requested_b_scale,
        "B_scale_effective": effective_b_scale,
    }


def _candidate_identity(candidate: Candidate) -> dict[str, Any]:
    identity = asdict(candidate)
    if candidate.center_model:
        identity["center_config"] = model_config(build_model(candidate.center_model))
    if candidate.track == "fixed":
        identity["scale_config"] = model_config(build_model(candidate.scale_model))
    return identity


def job_identity(
    *,
    track: str,
    dataset: str,
    seed: int,
    candidates: list[Candidate],
    b_ep: int,
    b_scale: int,
    dataset_hash: str,
) -> dict[str, Any]:
    protocol_config: dict[str, Any]
    if track == "fixed":
        protocol_config = {
            "split": "sklearn_outer_train_0.8_uncapped_then_same_seed_inner_v1",
            "center_cache_key": "exact_model_config_and_training_row_hash",
            "oof5": {
                "splitter": "KFold(n_splits=5,shuffle=True,random_state=seed)",
                "cache_key": "center_config_training_row_hash_seed_fold_config",
                "scope": "inner_training_rows_only",
            },
            "runtime_attribution": "standalone_row_estimates_whole_job_authoritative",
        }
    else:
        protocol_config = {
            "split": "sklearn_outer_test_0.2_uncapped_same_seed_screen_75_25_v1",
            "center_screening": [
                {"name": name, "config": model_config(template)}
                for name, template in build_center_screening_candidates().items()
            ],
            "scale_screening": [
                {"name": "selected_center_clone", "config": "selected center exact config"},
                {"name": "RandomForest", "config": model_config(build_model("source_rf"))},
                {"name": "ExtraTrees", "config": model_config(build_model("source_et"))},
                {"name": "XGBoost", "config": model_config(build_model("source_xgb"))},
            ],
            "screen_metrics": {
                "center": "r2_desc_candidate_order_tie",
                "scale": "original_abs_oob_residual_mae_asc_candidate_order_tie",
            },
            "aggregation": "row_oob_median_pool_all_fit_median_test",
            "coverage_completion": {"maximum_extra_fits": 200},
        }
    return {
        "config_version": CONFIG_VERSION,
        "development_role": "candidate_development_not_final_benchmark",
        "track": track,
        "protocol": FIXED_PROTOCOL if track == "fixed" else OOB_PROTOCOL,
        "dataset": dataset,
        "seed": int(seed),
        "alpha": str(ALPHA),
        "row_cap": None,
        "B_ep": int(b_ep) if track == "oob" else None,
        "B_scale": int(b_scale) if track == "oob" else None,
        "candidate_registry": [_candidate_identity(item) for item in candidates],
        "protocol_config": protocol_config,
        "dataset_hash": dataset_hash,
        "single_thread_estimators": True,
    }


def job_paths(out_dir: Path, track: str, dataset: str, seed: int) -> dict[str, Path]:
    root = Path(out_dir) / track / dataset / f"seed_{int(seed)}"
    return {
        "root": root,
        "rows": root / "rows.csv",
        "arrays": root / "components.npz",
        "audit": root / "audit.json",
        "failure": root / "failure.json",
    }


def _atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(".tmp.csv")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _atomic_npz(path: Path, arrays: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def assert_resume_compatible(meta: Mapping[str, Any], expected_hash: str) -> None:
    actual = meta.get("job_identity_hash")
    if actual != expected_hash:
        raise ResumeIdentityError(
            f"existing artifact identity {actual!r} does not match requested "
            f"identity {expected_hash!r}"
        )


def validate_complete_job(
    paths: Mapping[str, Path], expected_identity_hash: str, expected_rows: int
) -> bool:
    if not paths["audit"].exists():
        return False
    meta = json.loads(paths["audit"].read_text())
    if meta.get("status") == "ok":
        assert_resume_compatible(meta, expected_identity_hash)
    if not all(paths[name].is_file() for name in ("rows", "arrays", "audit")):
        return False
    rows = pd.read_csv(paths["rows"])
    if len(rows) != expected_rows or rows["job_identity_hash"].nunique() != 1:
        return False
    if rows["job_identity_hash"].iloc[0] != expected_identity_hash:
        raise ResumeIdentityError("row artifact has a different job identity")
    with np.load(paths["arrays"], allow_pickle=False) as arrays:
        if str(arrays["job_identity_hash"].item()) != expected_identity_hash:
            raise ResumeIdentityError("component artifact has a different job identity")
    return True


def _append_identity(rows: pd.DataFrame, identity_hash: str) -> pd.DataFrame:
    rows = rows.copy()
    rows["job_identity_hash"] = identity_hash
    return rows


def run_fixed_candidates(
    X: np.ndarray,
    y: np.ndarray,
    *,
    dataset: str,
    seed: int,
    candidates: list[Candidate],
) -> tuple[pd.DataFrame, dict[str, np.ndarray], list[dict[str, Any]]]:
    center_cache: dict[tuple[str, str], tuple[Any, float]] = {}
    oof_cache: dict[tuple[str, str, int, str], OofResidualTarget] = {}
    rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {}
    audits: list[dict[str, Any]] = []
    test_hashes: set[str] = set()
    for candidate in candidates:
        pool_ids, test_ids, train_ids, calibration_ids = fixed_split_rows(
            len(y), seed, candidate.inner_train_fraction
        )
        test_hashes.add(row_hash(test_ids))
        center_template = build_model(candidate.center_model)
        center_key = (
            canonical_hash(model_config(center_template)),
            row_hash(train_ids),
        )
        if center_key not in center_cache:
            started = time.perf_counter()
            center_model = clone(center_template).fit(X[train_ids], y[train_ids])
            center_cache[center_key] = (
                center_model,
                time.perf_counter() - started,
            )
        center_model, center_fit_seconds = center_cache[center_key]
        center_train = np.asarray(center_model.predict(X[train_ids]), dtype=float).ravel()
        center_calib = np.asarray(
            center_model.predict(X[calibration_ids]), dtype=float
        ).ravel()
        center_test = np.asarray(center_model.predict(X[test_ids]), dtype=float).ravel()
        oof_audit: dict[str, Any] | None = None
        residual_center_predictions = center_train
        residual_construction_seconds = 0.0
        if candidate.residual_source == "oof5":
            fold_config = {
                "class": "sklearn.model_selection.KFold",
                "n_splits": 5,
                "shuffle": True,
                "random_state": int(seed),
            }
            oof_key = (*center_key, int(seed), canonical_hash(fold_config))
            if oof_key not in oof_cache:
                oof_cache[oof_key] = fit_oof5_residual_target(
                    X[train_ids], y[train_ids], center_template, seed
                )
            oof_target = oof_cache[oof_key]
            residual_center_predictions = oof_target.center_predictions
            training_residual = oof_target.residuals
            residual_construction_seconds = oof_target.construction_seconds
            oof_audit = {
                "cache_key": list(oof_key),
                "fold_config": fold_config,
                "fold_assignment_hash": array_hash(
                    ("oof_fold_assignment", oof_target.fold_assignment)
                ),
                "center_predictions_hash": array_hash(
                    ("oof_center_predictions", oof_target.center_predictions)
                ),
                "residual_target_hash": array_hash(
                    ("oof_residual_target", oof_target.residuals)
                ),
                "construction_seconds": oof_target.construction_seconds,
            }
        else:
            training_residual = np.abs(y[train_ids] - center_train)
        transformed_target, transform = prepare_scale_target(
            training_residual, candidate.target, y[train_ids]
        )
        scale_template = build_model(candidate.scale_model)
        started = time.perf_counter()
        scale_model = clone(scale_template).fit(X[train_ids], transformed_target)
        scale_model_fit_seconds = time.perf_counter() - started
        scale_fit_seconds = residual_construction_seconds + scale_model_fit_seconds
        started = time.perf_counter()
        raw_scale_calib = inverse_scale_prediction(
            scale_model.predict(X[calibration_ids]), transform
        )
        raw_scale_test = inverse_scale_prediction(scale_model.predict(X[test_ids]), transform)
        scale_predict_seconds = time.perf_counter() - started
        scale_calib, floor = apply_scale_floor(
            raw_scale_calib,
            training_residual,
            y[train_ids],
            candidate.floor_policy,
        )
        scale_test, test_floor = apply_scale_floor(
            raw_scale_test,
            training_residual,
            y[train_ids],
            candidate.floor_policy,
        )
        if floor != test_floor:
            raise AssertionError("score/test floor mismatch")
        center_component_hash = array_hash(
            ("train_ids", train_ids),
            ("center_train", center_train),
            ("center_calib", center_calib),
            ("center_test", center_test),
        )
        scale_component_hash = array_hash(
            ("residual_source", np.asarray(candidate.residual_source)),
            ("residual_target", training_residual),
            ("transformed_target", transformed_target),
            ("raw_scale_calib", raw_scale_calib),
            ("raw_scale_test", raw_scale_test),
            ("scale_calib", scale_calib),
            ("scale_test", scale_test),
        )
        diagnostics = _scale_diagnostics(
            raw_scale_calib, scale_calib, raw_scale_test, scale_test, floor
        )
        row_hashes = {
            "pool_row_hash": row_hash(pool_ids),
            "train_row_hash": row_hash(train_ids),
            "score_row_hash": row_hash(calibration_ids),
            "test_row_hash": row_hash(test_ids),
        }
        counts = {
            "n_total": len(y),
            "n_pool": len(pool_ids),
            "n_train": len(train_ids),
            "n_score": len(calibration_ids),
            "n_test": len(test_ids),
        }
        candidate_arrays: dict[str, np.ndarray] = {
            "pool_row_ids": pool_ids,
            "train_row_ids": train_ids,
            "score_row_ids": calibration_ids,
            "test_row_ids": test_ids,
            "y_test": y[test_ids],
            "center_score": center_calib,
            "center_test": center_test,
            "residual_source": np.asarray(candidate.residual_source),
            "residual_center_predictions": residual_center_predictions,
            "residual_target": training_residual,
            "transformed_scale_target": transformed_target,
            "raw_scale_score": raw_scale_calib,
            "raw_scale_test": raw_scale_test,
            "processed_scale_score": scale_calib,
            "processed_scale_test": scale_test,
        }
        if candidate.residual_source == "oof5":
            candidate_arrays.update(
                {
                    "oof_fold_assignment": oof_target.fold_assignment,
                    "oof_fold_assignment_hash": np.asarray(
                        oof_audit["fold_assignment_hash"]
                    ),
                    "oof_center_predictions": oof_target.center_predictions,
                    "oof_center_predictions_hash": np.asarray(
                        oof_audit["center_predictions_hash"]
                    ),
                    "oof_residual_target": oof_target.residuals,
                }
            )
        method_timings: dict[str, float] = {}
        for method in ("additive", "studentized"):
            started = time.perf_counter()
            policy, intervals, manual = calibrate_and_predict(
                method,
                y[calibration_ids],
                center_calib,
                center_test,
                scale_score=scale_calib if method == "studentized" else None,
                scale_test=scale_test if method == "studentized" else None,
            )
            method_timings[method] = time.perf_counter() - started
            candidate_arrays[f"interval_{method}"] = intervals
            rows.append(
                _method_row(
                    dataset=dataset,
                    seed=seed,
                    track="fixed",
                    protocol=FIXED_PROTOCOL,
                    candidate=candidate,
                    method=method,
                    q=float(policy.gamma),
                    metrics=regression_metrics(y[test_ids], intervals),
                    scale_diagnostics=diagnostics,
                    selected_center=candidate.center_model,
                    selected_scale=candidate.scale_model,
                    row_hashes=row_hashes,
                    counts=counts,
                    center_component_hash=center_component_hash,
                    scale_component_hash=scale_component_hash,
                    center_fit_seconds=center_fit_seconds,
                    scale_fit_seconds=scale_fit_seconds,
                    calibrate_predict_seconds=method_timings[method],
                    predict_seconds=(
                        method_timings[method]
                        + (scale_predict_seconds if method == "studentized" else 0.0)
                    ),
                    requested_b_ep=None,
                    effective_b_ep=None,
                    requested_b_scale=None,
                    effective_b_scale=None,
                )
            )
            if manual.rank != int(policy.calibration_rank_):
                raise AssertionError("manual/engine rank mismatch")
        if not np.allclose(
            candidate_arrays["interval_additive"].mean(axis=1), center_test
        ) or not np.allclose(
            candidate_arrays["interval_studentized"].mean(axis=1), center_test
        ):
            raise AssertionError("paired methods do not share their exact center")
        prefix = candidate.label
        arrays.update({f"{prefix}__{key}": value for key, value in candidate_arrays.items()})
        audits.append(
            {
                "candidate": candidate.label,
                "candidate_config": asdict(candidate),
                "center_config": model_config(center_template),
                "scale_config": model_config(scale_template),
                "target_transform": asdict(transform),
                "residual_source": candidate.residual_source,
                "residual_target_hash": array_hash(
                    ("residual_target", training_residual)
                ),
                "oof5": oof_audit,
                "floor": floor,
                "center_cache_key": list(center_key),
                "center_component_hash": center_component_hash,
                "scale_component_hash": scale_component_hash,
                "row_hashes": row_hashes,
                "counts": counts,
                "runtime_attribution": {
                    "center_fit_seconds": center_fit_seconds,
                    "residual_construction_seconds": residual_construction_seconds,
                    "scale_model_fit_seconds": scale_model_fit_seconds,
                },
            }
        )
    if len(test_hashes) != 1:
        raise AssertionError("fixed candidates changed the preserved outer test rows")
    return pd.DataFrame(rows), arrays, audits


def run_oob_candidates(
    X: np.ndarray,
    y: np.ndarray,
    *,
    dataset: str,
    seed: int,
    candidates: list[Candidate],
    b_ep: int,
    b_scale: int,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    pool_ids, test_ids, screen_train_ids, screen_validation_ids = oob_split_rows(
        len(y), seed
    )
    train_pos = positions(pool_ids, screen_train_ids)
    validation_pos = positions(pool_ids, screen_validation_ids)
    X_pool, y_pool = X[pool_ids], y[pool_ids]
    X_test, y_test = X[test_ids], y[test_ids]
    center_candidates = build_center_screening_candidates()
    selected_center_name, selected_center_template, center_records = screen_center_candidates(
        center_candidates,
        X_pool[train_pos],
        y_pool[train_pos],
        X_pool[validation_pos],
        y_pool[validation_pos],
    )
    center_plan = coverage_completed_bootstrap_plan(
        len(pool_ids),
        b_ep,
        _substream_seed(seed, "studentized_center_bootstrap"),
    )
    center_started = time.perf_counter()
    center_bundle = fit_shared_epistemic_oob_bundle(
        X_pool,
        y_pool,
        X_test,
        center_estimator=clone(selected_center_template),
        alpha=str(ALPHA),
        n_bootstraps=center_plan.effective_fits,
        seed=_substream_seed(seed, "studentized_center_bundle"),
        bootstrap_indices=center_plan.indices,
        estimator_seeds=center_plan.estimator_seeds,
        fit_pool_row_ids=pool_ids,
        test_row_ids=test_ids,
        storage_mode="predictions_only_model_discarding",
    )
    center_seconds = time.perf_counter() - center_started
    absolute_residual = np.abs(center_bundle.shared_residual_train)
    scale_candidates = build_scale_screening_candidates(selected_center_template)
    screening_cache: dict[str, tuple[str, Any, list[dict[str, Any]], np.ndarray, TargetTransform]] = {}
    scale_bundle_cache: dict[tuple[str, str], ScaleBundle] = {}
    rows: list[dict[str, Any]] = []
    arrays: dict[str, np.ndarray] = {
        "pool_row_ids": pool_ids,
        "test_row_ids": test_ids,
        "screen_train_row_ids": screen_train_ids,
        "screen_validation_row_ids": screen_validation_ids,
        "y_test": y_test,
        "center_pool_oob": center_bundle.center_train_oob,
        "center_test": center_bundle.center_test,
        "center_bootstrap_indices": center_plan.indices,
        "center_estimator_seeds": center_plan.estimator_seeds,
        "center_oob_counts": center_plan.oob_counts,
    }
    candidate_audits: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate.target not in screening_cache:
            transformed_target, transform = prepare_scale_target(
                absolute_residual, candidate.target, y_pool
            )
            selected_scale_name, selected_scale_template, scale_records = (
                screen_scale_candidates(
                    scale_candidates,
                    X_pool[train_pos],
                    transformed_target[train_pos],
                    X_pool[validation_pos],
                    absolute_residual[validation_pos],
                    transform,
                )
            )
            screening_cache[candidate.target] = (
                selected_scale_name,
                selected_scale_template,
                scale_records,
                transformed_target,
                transform,
            )
        (
            screened_name,
            screened_template,
            scale_records,
            transformed_target,
            transform,
        ) = screening_cache[candidate.target]
        if candidate.scale_selection == "screened":
            selected_scale_name = screened_name
            selected_scale_template = screened_template
        elif candidate.scale_selection == "selected_center_clone":
            selected_scale_name = "selected_center_clone"
            selected_scale_template = scale_candidates[selected_scale_name]
        else:
            raise ValueError(f"unknown OOB scale selection: {candidate.scale_selection}")
        scale_config_hash = canonical_hash(model_config(selected_scale_template))
        scale_cache_key = (candidate.target, scale_config_hash)
        if scale_cache_key not in scale_bundle_cache:
            scale_plan = coverage_completed_bootstrap_plan(
                len(pool_ids),
                b_scale,
                _substream_seed(
                    seed, f"studentized_scale_bootstrap::{candidate.target}::{scale_config_hash}"
                ),
            )
            scale_bundle_cache[scale_cache_key] = fit_bagged_scale_bundle(
                X_pool,
                transformed_target,
                X_test,
                selected_scale_template,
                transform,
                scale_plan,
            )
        scale_bundle = scale_bundle_cache[scale_cache_key]
        processed_scale_pool, floor = apply_scale_floor(
            scale_bundle.raw_scale_pool,
            absolute_residual,
            y_pool,
            candidate.floor_policy,
        )
        processed_scale_test, test_floor = apply_scale_floor(
            scale_bundle.raw_scale_test,
            absolute_residual,
            y_pool,
            candidate.floor_policy,
        )
        if floor != test_floor:
            raise AssertionError("pool/test floor mismatch")
        diagnostics = _scale_diagnostics(
            scale_bundle.raw_scale_pool,
            processed_scale_pool,
            scale_bundle.raw_scale_test,
            processed_scale_test,
            floor,
        )
        candidate_scale_component_hash = array_hash(
            ("bagged_scale_component_hash", np.asarray(scale_bundle.component_hash)),
            ("transformed_scale_target", transformed_target),
            ("processed_scale_pool", processed_scale_pool),
            ("processed_scale_test", processed_scale_test),
            ("scale_floor", np.asarray(floor)),
        )
        center_component_hash = center_bundle.component_hashes["center"]
        row_hashes = {
            "pool_row_hash": row_hash(pool_ids),
            "train_row_hash": row_hash(pool_ids),
            "score_row_hash": row_hash(pool_ids),
            "test_row_hash": row_hash(test_ids),
        }
        counts = {
            "n_total": len(y),
            "n_pool": len(pool_ids),
            "n_train": len(pool_ids),
            "n_score": len(pool_ids),
            "n_test": len(test_ids),
        }
        candidate_arrays: dict[str, np.ndarray] = {
            "transformed_scale_target": transformed_target,
            "raw_scale_pool": scale_bundle.raw_scale_pool,
            "raw_scale_test": scale_bundle.raw_scale_test,
            "processed_scale_pool": processed_scale_pool,
            "processed_scale_test": processed_scale_test,
            "scale_bootstrap_indices": scale_bundle.bootstrap_plan.indices,
            "scale_estimator_seeds": scale_bundle.bootstrap_plan.estimator_seeds,
            "scale_oob_counts": scale_bundle.bootstrap_plan.oob_counts,
        }
        for method in ("additive", "studentized"):
            started = time.perf_counter()
            policy, intervals, manual = calibrate_and_predict(
                method,
                y_pool,
                center_bundle.center_train_oob,
                center_bundle.center_test,
                scale_score=(
                    processed_scale_pool if method == "studentized" else None
                ),
                scale_test=(
                    processed_scale_test if method == "studentized" else None
                ),
            )
            method_seconds = time.perf_counter() - started
            candidate_arrays[f"interval_{method}"] = intervals
            rows.append(
                _method_row(
                    dataset=dataset,
                    seed=seed,
                    track="oob",
                    protocol=OOB_PROTOCOL,
                    candidate=candidate,
                    method=method,
                    q=float(policy.gamma),
                    metrics=regression_metrics(y_test, intervals),
                    scale_diagnostics=diagnostics,
                    selected_center=selected_center_name,
                    selected_scale=selected_scale_name,
                    row_hashes=row_hashes,
                    counts=counts,
                    center_component_hash=center_component_hash,
                    scale_component_hash=candidate_scale_component_hash,
                    center_fit_seconds=center_seconds,
                    scale_fit_seconds=scale_bundle.fit_seconds,
                    calibrate_predict_seconds=method_seconds,
                    predict_seconds=(
                        method_seconds
                        + (
                            scale_bundle.predict_seconds
                            if method == "studentized"
                            else 0.0
                        )
                    ),
                    requested_b_ep=center_plan.requested_fits,
                    effective_b_ep=center_plan.effective_fits,
                    requested_b_scale=scale_bundle.bootstrap_plan.requested_fits,
                    effective_b_scale=scale_bundle.bootstrap_plan.effective_fits,
                )
            )
            if manual.rank != int(policy.calibration_rank_):
                raise AssertionError("manual/engine rank mismatch")
        if not np.allclose(
            candidate_arrays["interval_additive"].mean(axis=1),
            center_bundle.center_test,
        ) or not np.allclose(
            candidate_arrays["interval_studentized"].mean(axis=1),
            center_bundle.center_test,
        ):
            raise AssertionError("OOB paired methods do not share their exact center")
        prefix = candidate.label
        arrays.update({f"{prefix}__{key}": value for key, value in candidate_arrays.items()})
        candidate_audits.append(
            {
                "candidate": candidate.label,
                "candidate_config": asdict(candidate),
                "selected_scale": selected_scale_name,
                "selected_scale_config": model_config(selected_scale_template),
                "scale_screening": scale_records,
                "target_transform": asdict(transform),
                "floor": floor,
                "bagged_scale_component_hash": scale_bundle.component_hash,
                "scale_component_hash": candidate_scale_component_hash,
                "runtime_attribution": {
                    "shared_center_bundle_seconds": center_seconds,
                    "shared_scale_bundle_fit_seconds": scale_bundle.fit_seconds,
                    "shared_scale_bundle_predict_seconds": scale_bundle.predict_seconds,
                },
                "scale_bootstrap": {
                    "requested_fits": scale_bundle.bootstrap_plan.requested_fits,
                    "effective_fits": scale_bundle.bootstrap_plan.effective_fits,
                    "maximum_fits": scale_bundle.bootstrap_plan.maximum_fits,
                    "minimum_oob_count": int(
                        scale_bundle.bootstrap_plan.oob_counts.min()
                    ),
                },
            }
        )
    audit = {
        "claims": {
            "protocol": OOB_PROTOCOL,
            "two_stage_oob": True,
            "strict_response_exclusion": False,
            "strict_leave_one_response_out_claim": False,
        },
        "selected_center": selected_center_name,
        "selected_center_config": model_config(selected_center_template),
        "center_screening": center_records,
        "center_component_hashes": center_bundle.component_hashes,
        "center_bootstrap": {
            "requested_fits": center_plan.requested_fits,
            "effective_fits": center_plan.effective_fits,
            "maximum_fits": center_plan.maximum_fits,
            "minimum_oob_count": int(center_plan.oob_counts.min()),
        },
        "candidates": candidate_audits,
    }
    return pd.DataFrame(rows), arrays, audit


def run_job(
    dataset: str,
    *,
    seed: int,
    data_root: Path,
    out_dir: Path,
    track: str,
    candidate_labels: list[str],
    b_ep: int,
    b_scale: int,
    resume: bool = True,
) -> tuple[pd.DataFrame, bool, float]:
    started = time.perf_counter()
    candidates = [CANDIDATE_REGISTRY[label] for label in candidate_labels]
    if any(candidate.track != track for candidate in candidates):
        raise ValueError("candidate/track mismatch")
    X, y, features = load_dataset(dataset, data_root)
    dataset_hash = array_hash(
        ("X", X), ("y", y), ("features", np.asarray(features, dtype="U"))
    )
    identity = job_identity(
        track=track,
        dataset=dataset,
        seed=seed,
        candidates=candidates,
        b_ep=b_ep,
        b_scale=b_scale,
        dataset_hash=dataset_hash,
    )
    identity_hash = canonical_hash(identity)
    paths = job_paths(out_dir, track, dataset, seed)
    if resume and validate_complete_job(paths, identity_hash, 2 * len(candidates)):
        return pd.read_csv(paths["rows"]), True, time.perf_counter() - started
    paths["root"].mkdir(parents=True, exist_ok=True)
    try:
        if track == "fixed":
            rows, arrays, protocol_audit = run_fixed_candidates(
                X, y, dataset=dataset, seed=seed, candidates=candidates
            )
        elif track == "oob":
            rows, arrays, protocol_audit = run_oob_candidates(
                X,
                y,
                dataset=dataset,
                seed=seed,
                candidates=candidates,
                b_ep=b_ep,
                b_scale=b_scale,
            )
        else:
            raise ValueError(f"unknown track: {track}")
        rows = _append_identity(rows, identity_hash)
        arrays["job_identity_hash"] = np.asarray(identity_hash)
        arrays["dataset_hash"] = np.asarray(dataset_hash)
        elapsed = time.perf_counter() - started
        audit = {
            "status": "ok",
            "job_identity_hash": identity_hash,
            "job_identity": identity,
            "dataset": dataset,
            "seed": int(seed),
            "features": list(features),
            "elapsed_seconds": elapsed,
            "row_shape": list(rows.shape),
            "protocol_audit": protocol_audit,
        }
        _atomic_npz(paths["arrays"], arrays)
        _atomic_csv(rows, paths["rows"])
        _atomic_json(audit, paths["audit"])
        paths["failure"].unlink(missing_ok=True)
        if not validate_complete_job(paths, identity_hash, 2 * len(candidates)):
            raise RuntimeError("written artifacts failed completeness validation")
        return rows, False, elapsed
    except Exception as exc:
        _atomic_json(
            {
                "status": "fatal",
                "dataset": dataset,
                "seed": int(seed),
                "track": track,
                "job_identity_hash": identity_hash,
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
            paths["failure"],
        )
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("fixed", "oob"), required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--candidates", nargs="+")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=repo_root.parent / "PCS_UQ/experiments/data/regression",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("/tmp/studentized17-development")
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--B-ep", "--b-ep", dest="b_ep", type=int, default=100)
    parser.add_argument("--B-scale", "--b-scale", dest="b_scale", type=int, default=100)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)
    available = FIXED_CANDIDATES if args.track == "fixed" else OOB_CANDIDATES
    if args.candidates is None:
        args.candidates = list(available) if args.track == "fixed" else ["oob_screened_abs"]
    unknown = sorted(set(args.candidates) - set(available))
    if unknown:
        parser.error(f"candidates invalid for {args.track}: {unknown}")
    if len(set(args.candidates)) != len(args.candidates):
        parser.error("candidate labels must be unique")
    if min(args.seeds) < 0 or min(args.workers, args.b_ep, args.b_scale) <= 0:
        parser.error("seeds must be nonnegative; workers and B values must be positive")
    output = args.output_dir.resolve()
    if output == repo_root or repo_root in output.parents:
        parser.error("development output must stay outside the repository (use /tmp)")
    return args


def _worker(task: tuple[Any, ...]) -> tuple[str, int, int, bool, float]:
    (
        dataset,
        seed,
        data_root,
        out_dir,
        track,
        candidates,
        b_ep,
        b_scale,
        resume,
    ) = task
    rows, resumed, elapsed = run_job(
        dataset,
        seed=seed,
        data_root=data_root,
        out_dir=out_dir,
        track=track,
        candidate_labels=candidates,
        b_ep=b_ep,
        b_scale=b_scale,
        resume=resume,
    )
    return dataset, seed, len(rows), resumed, elapsed


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tasks = [
        (
            dataset,
            seed,
            args.data_root,
            args.output_dir,
            args.track,
            list(args.candidates),
            args.b_ep,
            args.b_scale,
            not args.no_resume,
        )
        for dataset in args.datasets
        for seed in args.seeds
    ]
    if args.workers == 1:
        results = [_worker(task) for task in tasks]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(_worker, task) for task in tasks]
            for future in as_completed(futures):
                results.append(future.result())
    for dataset, seed, row_count, resumed, elapsed in sorted(results):
        print(
            f"DONE track={args.track} dataset={dataset} seed={seed} "
            f"rows={row_count} elapsed={elapsed:.3f}s "
            f"status={'resumed' if resumed else 'computed'}",
            flush=True,
        )
    print(f"COMPLETE jobs={len(results)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
