"""In-memory fitted center and epistemic components for aligned regression UQ.

This module intentionally contains no persistence or learner selection.  It
fits clones of one caller-selected center estimator on one literal bootstrap
collection and exposes the raw and reduced arrays needed by every aligned
interval policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import hashlib
import json
from typing import Any

import numpy as np
from sklearn.base import clone


def _canonical_alpha(alpha) -> str:
    try:
        value = alpha if isinstance(alpha, Decimal) else Decimal(str(alpha))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("alpha must be a decimal value strictly between 0 and 1.") from exc
    if not value.is_finite() or not Decimal(0) < value < Decimal(1):
        raise ValueError("alpha must be strictly between 0 and 1.")
    return str(value)


def _numeric_matrix(values, name):
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional numeric array.")
    if np.any(~np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numeric values; NaN is invalid.")
    return arr


def _numeric_vector(values, name):
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional numeric array.")
    if np.any(~np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numeric values; NaN is invalid.")
    return arr


def _array_digest(*named_arrays):
    digest = hashlib.sha256()
    for name, values in named_arrays:
        arr = np.asarray(values)
        contiguous = np.ascontiguousarray(arr)
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(contiguous.dtype.str.encode("ascii"))
        digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
        digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


def _jsonable(value: Any):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return {
            "dtype": value.dtype.str,
            "shape": list(value.shape),
            "sha256": _array_digest(("array", value)),
        }
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _readonly(values):
    arr = np.asarray(values)
    arr.setflags(write=False)
    return arr


def _predict_strict(model, X, label, model_index):
    prediction = np.asarray(model.predict(X), dtype=float)
    if prediction.ndim == 2 and prediction.shape[1] == 1:
        prediction = prediction[:, 0]
    if prediction.ndim != 1 or len(prediction) != len(X):
        raise ValueError(
            f"Center model {model_index} {label} prediction must be one-dimensional "
            f"with {len(X)} rows; got shape {prediction.shape}."
        )
    bad = np.flatnonzero(~np.isfinite(prediction))
    if bad.size:
        preview = ", ".join(map(str, bad[:10]))
        raise ValueError(
            f"Center model {model_index} produced nonfinite {label} predictions "
            f"at row indices [{preview}]; core predictions may not be filtered."
        )
    return prediction


def _aggregate_all(predictions, lower_q, upper_q):
    center = np.median(predictions, axis=0)
    lower = np.quantile(predictions, lower_q, axis=0, method="higher")
    upper = np.quantile(predictions, upper_q, axis=0, method="higher")
    return center, np.minimum(lower, center), np.maximum(upper, center)


def _aggregate_oob(predictions, oob_counts, lower_q, upper_q):
    n_rows = predictions.shape[1]
    center = np.empty(n_rows, dtype=float)
    lower = np.empty(n_rows, dtype=float)
    upper = np.empty(n_rows, dtype=float)
    for row in range(n_rows):
        eligible = predictions[:, row][np.isfinite(predictions[:, row])]
        if len(eligible) != oob_counts[row]:
            raise AssertionError("OOB count reduction does not match the stored mask.")
        center[row] = np.median(eligible)
        lower[row] = np.quantile(eligible, lower_q, method="higher")
        upper[row] = np.quantile(eligible, upper_q, method="higher")
    return center, np.minimum(lower, center), np.maximum(upper, center)


@dataclass(frozen=True)
class SharedEpistemicBundle:
    """One literal fitted center ensemble and its auditable reductions."""

    alpha: str
    n_bootstraps: int
    seed: int
    center_fit_count: int
    storage_mode: str
    fitted_center_models: tuple
    bootstrap_indices: np.ndarray
    oob_mask: np.ndarray
    oob_counts: np.ndarray
    estimator_seeds: np.ndarray
    raw_train_all: np.ndarray
    raw_train_oob_masked: np.ndarray
    raw_calibration: np.ndarray
    raw_test: np.ndarray
    center_train_oob: np.ndarray
    lower_train_oob: np.ndarray
    upper_train_oob: np.ndarray
    epistemic_left_train_oob: np.ndarray
    epistemic_right_train_oob: np.ndarray
    center_calibration: np.ndarray
    lower_calibration: np.ndarray
    upper_calibration: np.ndarray
    epistemic_left_calibration: np.ndarray
    epistemic_right_calibration: np.ndarray
    center_test: np.ndarray
    lower_test: np.ndarray
    upper_test: np.ndarray
    epistemic_left_test: np.ndarray
    epistemic_right_test: np.ndarray
    shared_residual_train: np.ndarray
    input_hashes: dict
    component_hashes: dict
    config_hash: str
    train_row_ids: np.ndarray | None
    calibration_row_ids: np.ndarray | None
    test_row_ids: np.ndarray | None
    row_id_hashes: dict
    center_aggregation_policy: str
    bootstrap_aggregation_policy: str
    manifest_hash: str | None
    center_config_hash: str | None
    preprocessor_config_hash: str | None
    benchmark_manifest: Any | None
    protocol_mode: str
    fit_pool_row_ids: np.ndarray | None

    def _split_arrays(self, split):
        aliases = {
            "train": "train_oob",
            "training": "train_oob",
            "oob": "train_oob",
            "train_oob": "train_oob",
            "fit_pool": "train_oob",
            "fit_pool_oob": "train_oob",
            "calib": "calibration",
            "calibration": "calibration",
            "test": "test",
        }
        try:
            suffix = aliases[str(split).lower()]
        except KeyError as exc:
            raise ValueError(
                "split must be one of train_oob, calibration, or test."
            ) from exc
        values = (
            getattr(self, f"center_{suffix}"),
            getattr(self, f"lower_{suffix}"),
            getattr(self, f"upper_{suffix}"),
        )
        if values[0] is None:
            raise ValueError(
                "This OOB bundle has no calibration rows; use train_oob/fit_pool_oob."
            )
        return values

    def epistemic_components(self, split):
        """Return median/lower/upper arrays without copying their storage."""
        center, lower, upper = self._split_arrays(split)
        return {"median": center, "lower": lower, "upper": upper}

    def center_for(self, split):
        return self._split_arrays(split)[0]

    def assert_rows(self, split, X):
        """Assert exact shape, order, dtype-normalized values for an input split."""
        aliases = {
            "train": "X_train",
            "training": "X_train",
            "train_oob": "X_train",
            "fit_pool": "X_train",
            "fit_pool_oob": "X_train",
            "calib": "X_calibration",
            "calibration": "X_calibration",
            "test": "X_test",
        }
        try:
            key = aliases[str(split).lower()]
        except KeyError as exc:
            raise ValueError("split must identify train, calibration, or test rows.") from exc
        if key == "X_calibration" and self.protocol_mode == "oob":
            raise ValueError("This OOB bundle has no calibration rows.")
        arr = _numeric_matrix(X, key)
        actual = _array_digest((key, arr))
        if actual != self.input_hashes[key]:
            raise ValueError(
                f"{split} rows do not match the shared component bundle in shape, "
                "values, or row order."
            )
        return arr


def fit_shared_epistemic_bundle(
    X_train,
    y_train,
    X_calib,
    X_test,
    *,
    center_estimator,
    alpha,
    n_bootstraps,
    seed,
    bootstrap_indices=None,
    estimator_seeds=None,
    train_row_ids=None,
    calibration_row_ids=None,
    test_row_ids=None,
    manifest=None,
    storage_mode="retain_models",
):
    """Fit one caller-selected center estimator on one literal bootstrap set.

    Optional row identifiers are retained and hashed.  A supplied validated
    benchmark manifest contributes row IDs when omitted and is checked before
    any center model is fitted.  This is an in-memory attachment only.
    """
    X_train = _numeric_matrix(X_train, "X_train")
    y_train = _numeric_vector(y_train, "y_train")
    protocol_mode = "oob" if X_calib is None else "split"
    X_calib = None if X_calib is None else _numeric_matrix(X_calib, "X_calib")
    X_test = _numeric_matrix(X_test, "X_test")
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have matching rows.")
    if not len(X_train):
        raise ValueError("X_train and y_train must contain at least one row.")
    if (
        (X_calib is not None and X_calib.shape[1] != X_train.shape[1])
        or X_test.shape[1] != X_train.shape[1]
    ):
        raise ValueError(
            "Training, calibration, and test arrays must have matching feature columns."
        )
    n_bootstraps = int(n_bootstraps)
    if n_bootstraps <= 0:
        raise ValueError("n_bootstraps must be positive.")
    if seed is None:
        raise ValueError("seed must be an explicit integer for the shared bundle.")
    seed = int(seed)
    alpha_string = _canonical_alpha(alpha)
    valid_storage_modes = {
        "retain_models",
        "predictions_only_model_discarding",
    }
    if storage_mode not in valid_storage_modes:
        raise ValueError(
            f"storage_mode must be one of {sorted(valid_storage_modes)}; "
            f"got {storage_mode!r}."
        )

    center_aggregation_policy = "median"
    bootstrap_aggregation_policy = "median_numpy_higher_oob_train_all_eval_v1"
    if manifest is not None:
        common_manifest_api = (
            "validate_fit_request",
            "validate_bundle",
            "test_row_ids",
            "manifest_hash",
            "center_config_hash",
            "preprocessor_config_hash",
        )
        required_manifest_api = common_manifest_api + (
            ("fit_pool_row_ids",) if protocol_mode == "oob" else (
                "train_row_ids",
                "calibration_row_ids",
            )
        )
        missing = [name for name in required_manifest_api if not hasattr(manifest, name)]
        if missing:
            raise ValueError(
                "manifest is not a validated BenchmarkManifest; missing "
                f"{missing}."
            )
        if protocol_mode == "oob":
            train_row_ids = (
                manifest.fit_pool_row_ids if train_row_ids is None else train_row_ids
            )
            if calibration_row_ids is not None:
                raise ValueError("OOB bundles cannot retain calibration row IDs.")
        else:
            train_row_ids = (
                manifest.train_row_ids if train_row_ids is None else train_row_ids
            )
            calibration_row_ids = (
                manifest.calibration_row_ids
                if calibration_row_ids is None
                else calibration_row_ids
            )
        test_row_ids = manifest.test_row_ids if test_row_ids is None else test_row_ids

    retained_row_ids = {}
    for name, values, expected_length in (
        ("train_row_ids", train_row_ids, len(X_train)),
        ("calibration_row_ids", calibration_row_ids, 0 if X_calib is None else len(X_calib)),
        ("test_row_ids", test_row_ids, len(X_test)),
    ):
        if values is not None:
            arr = np.asarray(values, dtype=object)
            if arr.ndim != 1 or len(arr) != expected_length:
                raise ValueError(f"{name} must contain exactly {expected_length} values.")
            retained_row_ids[name] = arr.copy()

    if manifest is not None:
        request = {
            "alpha": alpha_string,
            "n_bootstraps": n_bootstraps,
            "test_row_ids": retained_row_ids.get("test_row_ids"),
            "center_aggregation_policy": center_aggregation_policy,
            "bootstrap_aggregation_policy": bootstrap_aggregation_policy,
        }
        if protocol_mode == "oob":
            request["fit_pool_row_ids"] = retained_row_ids.get("train_row_ids")
        else:
            request["train_row_ids"] = retained_row_ids.get("train_row_ids")
            request["calibration_row_ids"] = retained_row_ids.get(
                "calibration_row_ids"
            )
        manifest.validate_fit_request(**request)

    root = np.random.SeedSequence(seed)
    index_stream, estimator_stream = root.spawn(2)
    if bootstrap_indices is None:
        index_rng = np.random.default_rng(index_stream)
        bootstrap_indices = index_rng.integers(
            0, len(X_train), size=(n_bootstraps, len(X_train)), dtype=np.int64
        )
    else:
        bootstrap_indices = np.asarray(bootstrap_indices)
        if bootstrap_indices.ndim != 2 or bootstrap_indices.shape != (
            n_bootstraps,
            len(X_train),
        ):
            raise ValueError(
                "bootstrap_indices must have shape "
                f"({n_bootstraps}, {len(X_train)}); got {bootstrap_indices.shape}."
            )
        if not np.issubdtype(bootstrap_indices.dtype, np.integer):
            raise ValueError("bootstrap_indices must contain integer row indices.")
        bootstrap_indices = bootstrap_indices.copy()
    if np.any(bootstrap_indices < 0) or np.any(bootstrap_indices >= len(X_train)):
        raise ValueError("bootstrap_indices contain out-of-range training row indices.")

    if estimator_seeds is None:
        estimator_rng = np.random.default_rng(estimator_stream)
        estimator_seeds = estimator_rng.integers(
            0, 2**31 - 1, size=n_bootstraps, dtype=np.int64
        )
    else:
        estimator_seeds = np.asarray(estimator_seeds)
        if estimator_seeds.ndim != 1 or len(estimator_seeds) != n_bootstraps:
            raise ValueError(
                f"estimator_seeds must contain exactly {n_bootstraps} values."
            )
        if not np.issubdtype(estimator_seeds.dtype, np.integer):
            raise ValueError("estimator_seeds must contain integers.")
        estimator_seeds = estimator_seeds.copy()

    oob_mask = np.ones((n_bootstraps, len(X_train)), dtype=bool)
    for b, indices in enumerate(bootstrap_indices):
        oob_mask[b, np.unique(indices)] = False
    oob_counts = oob_mask.sum(axis=0).astype(np.int64)
    missing = np.flatnonzero(oob_counts == 0)
    if missing.size:
        preview = ", ".join(map(str, missing[:20]))
        raise RuntimeError(
            f"Shared epistemic OOB coverage failed: {missing.size} row(s) have "
            f"zero eligible OOB predictions (row indices: {preview}; counts: "
            f"{oob_counts[missing[:20]].tolist()}). Increase n_bootstraps, change "
            "the seed, or supply bootstrap indices with positive row coverage."
        )

    models = []
    center_fit_count = 0
    raw_train = np.empty((n_bootstraps, len(X_train)), dtype=float)
    raw_calib = (
        None
        if X_calib is None
        else np.empty((n_bootstraps, len(X_calib)), dtype=float)
    )
    raw_test = np.empty((n_bootstraps, len(X_test)), dtype=float)
    for b, (indices, estimator_seed) in enumerate(
        zip(bootstrap_indices, estimator_seeds)
    ):
        model = clone(center_estimator)
        params = model.get_params(deep=False)
        if "random_state" in params:
            model.set_params(random_state=int(estimator_seed))
        model.fit(X_train[indices], y_train[indices])
        center_fit_count += 1
        raw_train[b] = _predict_strict(model, X_train, "training", b)
        if X_calib is not None:
            raw_calib[b] = _predict_strict(model, X_calib, "calibration", b)
        raw_test[b] = _predict_strict(model, X_test, "test", b)
        if storage_mode == "retain_models":
            models.append(model)
        else:
            del model

    if center_fit_count != n_bootstraps:
        raise AssertionError("shared center fit count does not equal n_bootstraps")

    raw_train_oob = np.where(oob_mask, raw_train, np.nan)
    lower_q = float(Decimal(alpha_string) / Decimal(2))
    upper_q = float(Decimal(1) - Decimal(alpha_string) / Decimal(2))
    train_center, train_lower, train_upper = _aggregate_oob(
        raw_train_oob, oob_counts, lower_q, upper_q
    )
    if raw_calib is None:
        calib_center = calib_lower = calib_upper = None
    else:
        calib_center, calib_lower, calib_upper = _aggregate_all(
            raw_calib, lower_q, upper_q
        )
    test_center, test_lower, test_upper = _aggregate_all(raw_test, lower_q, upper_q)
    shared_residual = y_train - train_center

    input_arrays = {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
    }
    if X_calib is not None:
        input_arrays["X_calibration"] = X_calib
    input_hashes = {
        name: _array_digest((name, values)) for name, values in input_arrays.items()
    }
    if retained_row_ids:
        from benchmark_protocol import hash_row_ids

        input_hashes.update(
            {
                name: hash_row_ids(values)
                for name, values in retained_row_ids.items()
            }
        )

    center_named = [("center_train_oob", train_center)]
    if calib_center is not None:
        center_named.append(("center_calibration", calib_center))
    center_named.append(("center_test", test_center))
    center_hash = _array_digest(*center_named)
    epistemic_named = [
        ("bootstrap_indices", bootstrap_indices),
        ("oob_mask", oob_mask),
        ("oob_counts", oob_counts),
        ("estimator_seeds", estimator_seeds),
        ("raw_train_all", raw_train),
        ("raw_train_oob_masked", raw_train_oob),
        ("raw_test", raw_test),
        ("center_train_oob", train_center),
        ("lower_train_oob", train_lower),
        ("upper_train_oob", train_upper),
        ("center_test", test_center),
        ("lower_test", test_lower),
        ("upper_test", test_upper),
    ]
    if raw_calib is not None:
        epistemic_named.extend(
            [
                ("raw_calibration", raw_calib),
                ("center_calibration", calib_center),
                ("lower_calibration", calib_lower),
                ("upper_calibration", calib_upper),
            ]
        )
    epistemic_hash = _array_digest(*epistemic_named)
    residual_hash = _array_digest(("shared_residual_train", shared_residual))
    estimator_type = (
        f"{center_estimator.__class__.__module__}."
        f"{center_estimator.__class__.__qualname__}"
    )
    config = {
        "alpha": alpha_string,
        "n_bootstraps": n_bootstraps,
        "seed": seed,
        "center_estimator_type": estimator_type,
        "center_estimator_params": _jsonable(center_estimator.get_params(deep=True)),
        "bootstrap_indices_sha256": _array_digest(
            ("bootstrap_indices", bootstrap_indices)
        ),
        "estimator_seeds_sha256": _array_digest(("estimator_seeds", estimator_seeds)),
        "aggregation": {
            "center": "median",
            "ensemble_quantiles": "numpy_higher",
            "lower_q": lower_q,
            "upper_q": upper_q,
            "train_eligibility": "oob_only",
            "calibration_test_eligibility": "all_models",
        },
    }
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    arrays = {
        "bootstrap_indices": bootstrap_indices,
        "oob_mask": oob_mask,
        "oob_counts": oob_counts,
        "estimator_seeds": estimator_seeds,
        "raw_train_all": raw_train,
        "raw_train_oob_masked": raw_train_oob,
        "raw_calibration": raw_calib,
        "raw_test": raw_test,
        "center_train_oob": train_center,
        "lower_train_oob": train_lower,
        "upper_train_oob": train_upper,
        "epistemic_left_train_oob": train_center - train_lower,
        "epistemic_right_train_oob": train_upper - train_center,
        "center_calibration": calib_center,
        "lower_calibration": calib_lower,
        "upper_calibration": calib_upper,
        "epistemic_left_calibration": (
            None if calib_center is None else calib_center - calib_lower
        ),
        "epistemic_right_calibration": (
            None if calib_center is None else calib_upper - calib_center
        ),
        "center_test": test_center,
        "lower_test": test_lower,
        "upper_test": test_upper,
        "epistemic_left_test": test_center - test_lower,
        "epistemic_right_test": test_upper - test_center,
        "shared_residual_train": shared_residual,
    }
    arrays = {
        name: None if values is None else _readonly(values)
        for name, values in arrays.items()
    }
    retained_row_ids = {
        name: _readonly(values) for name, values in retained_row_ids.items()
    }
    if retained_row_ids:
        from benchmark_protocol import hash_row_ids

        row_id_hashes = {
            name.removesuffix("_row_ids"): hash_row_ids(values)
            for name, values in retained_row_ids.items()
        }
        if protocol_mode == "oob":
            row_id_hashes["fit_pool"] = row_id_hashes["train"]
            row_id_hashes["score"] = row_id_hashes["train"]
    else:
        row_id_hashes = {}
    bundle = SharedEpistemicBundle(
        alpha=alpha_string,
        n_bootstraps=n_bootstraps,
        seed=seed,
        center_fit_count=center_fit_count,
        storage_mode=storage_mode,
        fitted_center_models=tuple(models),
        input_hashes=dict(input_hashes),
        component_hashes={
            "center": center_hash,
            "epistemic": epistemic_hash,
            "shared_residual_train": residual_hash,
        },
        config_hash=config_hash,
        train_row_ids=retained_row_ids.get("train_row_ids"),
        calibration_row_ids=retained_row_ids.get("calibration_row_ids"),
        test_row_ids=retained_row_ids.get("test_row_ids"),
        row_id_hashes=row_id_hashes,
        center_aggregation_policy=center_aggregation_policy,
        bootstrap_aggregation_policy=bootstrap_aggregation_policy,
        manifest_hash=None if manifest is None else manifest.manifest_hash,
        center_config_hash=None if manifest is None else manifest.center_config_hash,
        preprocessor_config_hash=(
            None if manifest is None else manifest.preprocessor_config_hash
        ),
        benchmark_manifest=manifest,
        protocol_mode=protocol_mode,
        fit_pool_row_ids=(
            retained_row_ids.get("train_row_ids")
            if protocol_mode == "oob"
            else None
        ),
        **arrays,
    )
    if manifest is not None:
        manifest.validate_bundle(bundle)
    return bundle


def fit_shared_epistemic_oob_bundle(
    X_pool,
    y_pool,
    X_test,
    *,
    center_estimator,
    alpha,
    n_bootstraps,
    seed,
    bootstrap_indices=None,
    estimator_seeds=None,
    fit_pool_row_ids=None,
    test_row_ids=None,
    manifest=None,
    storage_mode="retain_models",
):
    """Fit one literal full-pool ensemble with no synthetic calibration split."""
    return fit_shared_epistemic_bundle(
        X_pool,
        y_pool,
        None,
        X_test,
        center_estimator=center_estimator,
        alpha=alpha,
        n_bootstraps=n_bootstraps,
        seed=seed,
        bootstrap_indices=bootstrap_indices,
        estimator_seeds=estimator_seeds,
        train_row_ids=fit_pool_row_ids,
        calibration_row_ids=None,
        test_row_ids=test_row_ids,
        manifest=manifest,
        storage_mode=storage_mode,
    )


__all__ = [
    "SharedEpistemicBundle",
    "fit_shared_epistemic_bundle",
    "fit_shared_epistemic_oob_bundle",
]
