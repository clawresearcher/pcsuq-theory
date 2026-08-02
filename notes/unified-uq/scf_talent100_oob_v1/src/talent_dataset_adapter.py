"""Validated TALENT regression loading with the frozen PCS/TALENT preprocessing.

The adapter preserves TALENT's official train/validation/test partitions.  It
discovers categorical levels from the concatenated feature partitions and
uses no labels during one-hot encoding.  Loading keeps coerced numeric NaNs in
place; :func:`transform_talent_regression_dataset` then fits numeric means on
the row role declared by the benchmark protocol.  Categorical missing values
become TALENT's literal ``___null___`` level, and targets are never imputed.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
import pandas as pd


PARTITIONS = ("train", "val", "test")
PREPROCESSING_POLICY_ID = "pcs_global_ohe_plus_talent_nan_v1"
CATEGORICAL_MISSING_SENTINEL = "___null___"


class TalentDatasetError(ValueError):
    """Raised when a TALENT directory violates the frozen regression contract."""


@dataclass(frozen=True)
class TalentPartition:
    """One official partition, or the ordered train+validation non-test pool."""

    name: str
    numeric: np.ndarray | None
    categorical: np.ndarray | None
    y: np.ndarray
    X: np.ndarray | None
    row_ids: tuple[str, ...]
    full_row_slice: tuple[int, int]

    @property
    def n_rows(self) -> int:
        return len(self.y)


@dataclass(frozen=True)
class TalentDataset:
    """Validated TALENT regression data and preprocessing provenance."""

    name: str
    directory: Path
    info: Mapping[str, Any]
    train: TalentPartition
    val: TalentPartition
    test: TalentPartition
    non_test: TalentPartition
    raw_numeric_feature_names: tuple[str, ...]
    raw_categorical_feature_names: tuple[str, ...]
    encoded_feature_names: tuple[str, ...]
    feature_name_provenance: Mapping[str, str]
    category_levels: Mapping[str, tuple[Mapping[str, Any], ...]]
    category_cardinalities: Mapping[str, int]
    category_config_hash: str
    source_dtypes: Mapping[str, str]
    partition_slices: Mapping[str, tuple[int, int]]
    raw_feature_dense_bytes_estimate: int
    encoded_float64_dense_bytes_estimate: int
    preprocessing_provenance: Mapping[str, Any]
    encoded_materialized: bool

    @property
    def n_raw_numeric_features(self) -> int:
        return len(self.raw_numeric_feature_names)

    @property
    def n_raw_categorical_features(self) -> int:
        return len(self.raw_categorical_feature_names)

    @property
    def n_raw_features(self) -> int:
        return self.n_raw_numeric_features + self.n_raw_categorical_features

    @property
    def n_encoded_features(self) -> int:
        return len(self.encoded_feature_names)

    @property
    def n_rows(self) -> int:
        return self.train.n_rows + self.val.n_rows + self.test.n_rows


def _readonly(array: np.ndarray | None) -> np.ndarray | None:
    if array is None:
        return None
    result = np.asarray(array)
    result.setflags(write=False)
    return result


def _load_info(directory: Path) -> dict[str, Any]:
    path = directory / "info.json"
    try:
        value = json.loads(path.read_text())
    except FileNotFoundError as exc:
        raise TalentDatasetError(f"{directory.name}: missing info.json") from exc
    except json.JSONDecodeError as exc:
        raise TalentDatasetError(f"{directory.name}: invalid info.json: {exc}") from exc
    if not isinstance(value, dict):
        raise TalentDatasetError(f"{directory.name}: info.json must contain an object")
    return value


def _metadata_count(info: Mapping[str, Any], key: str, dataset: str) -> int:
    value = info.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise TalentDatasetError(
            f"{dataset}: info.json {key} must be a nonnegative integer"
        )
    return int(value)


def _partition_size(info: Mapping[str, Any], partition: str, dataset: str) -> int:
    return _metadata_count(info, f"{partition}_size", dataset)


def _canonicalize_feature_array(
    values: np.ndarray,
    *,
    kind: str,
    partition: str,
    expected_features: int,
    dataset: str,
) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 1:
        if expected_features != 1:
            raise TalentDatasetError(
                f"{dataset}: {kind}_{partition}.npy is one-dimensional but metadata "
                f"declares {expected_features} {kind} features"
            )
        array = array.reshape(-1, 1)
    if array.ndim != 2:
        raise TalentDatasetError(
            f"{dataset}: {kind}_{partition}.npy must be one- or two-dimensional; "
            f"got shape {array.shape}"
        )
    if array.shape[1] != expected_features:
        raise TalentDatasetError(
            f"{dataset}: {kind}_{partition}.npy has {array.shape[1]} columns but "
            f"metadata declares {expected_features}"
        )
    return array


def _load_feature_partitions(
    directory: Path,
    *,
    prefix: str,
    expected_features: int,
    dataset: str,
) -> tuple[dict[str, np.ndarray] | None, dict[str, str]]:
    paths = {part: directory / f"{prefix}_{part}.npy" for part in PARTITIONS}
    present = {part: path.is_file() for part, path in paths.items()}
    if expected_features > 0 and not all(present.values()):
        missing = [path.name for part, path in paths.items() if not present[part]]
        raise TalentDatasetError(
            f"{dataset}: missing declared {prefix} arrays {missing}"
        )
    if expected_features == 0 and not any(present.values()):
        return None, {}
    if not all(present.values()):
        missing = [path.name for part, path in paths.items() if not present[part]]
        raise TalentDatasetError(
            f"{dataset}: partial zero-width {prefix} array set; missing {missing}"
        )

    arrays = {}
    dtypes = {}
    for part, path in paths.items():
        try:
            # The official published archive contains trusted object payloads
            # in both categorical and nominally numeric arrays.
            raw = np.load(path, allow_pickle=True)
        except Exception as exc:
            raise TalentDatasetError(
                f"{dataset}: cannot load {path.name}: {type(exc).__name__}: {exc}"
            ) from exc
        dtypes[path.name] = str(raw.dtype)
        arrays[part] = _canonicalize_feature_array(
            raw,
            kind=prefix,
            partition=part,
            expected_features=expected_features,
            dataset=dataset,
        )
    if expected_features == 0:
        return None, dtypes
    return arrays, dtypes


def _canonicalize_target(values: np.ndarray, *, partition: str, dataset: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    elif array.ndim != 1:
        raise TalentDatasetError(
            f"{dataset}: y_{partition}.npy must have shape (n,) or (n, 1); "
            f"multi-target/vector shape {array.shape} is forbidden"
        )
    result, _ = _coerce_float_array(
        array, label=f"y_{partition}.npy", dataset=dataset
    )
    bad = np.flatnonzero(~np.isfinite(result))
    if bad.size:
        raise TalentDatasetError(
            f"{dataset}: y_{partition}.npy contains {bad.size} nonfinite labels"
        )
    return result


def _load_target_partitions(
    directory: Path, dataset: str
) -> tuple[dict[str, np.ndarray], dict[str, str], dict[str, tuple[int, ...]]]:
    arrays = {}
    dtypes = {}
    shapes = {}
    for part in PARTITIONS:
        path = directory / f"y_{part}.npy"
        try:
            # The trusted official archive contains two numeric-but-object
            # targets.  They are loaded and then scalar-coerced below.
            raw = np.load(path, allow_pickle=True)
        except FileNotFoundError as exc:
            raise TalentDatasetError(f"{dataset}: missing {path.name}") from exc
        except Exception as exc:
            raise TalentDatasetError(
                f"{dataset}: cannot load {path.name}: {type(exc).__name__}: {exc}"
            ) from exc
        dtypes[path.name] = str(raw.dtype)
        shapes[part] = tuple(map(int, raw.shape))
        arrays[part] = _canonicalize_target(raw, partition=part, dataset=dataset)
    return arrays, dtypes, shapes


def _categorical_value_is_missing(value: Any) -> bool:
    # Literal published TALENT classical policy after ``astype(str)``.
    return str(value) in {"nan", "NaN", "", "None"}


def categorical_missing_count(values: np.ndarray | None) -> int:
    """Count values recognized by TALENT's published categorical-NaN policy."""
    if values is None:
        return 0
    return sum(_categorical_value_is_missing(value) for value in values.ravel())


def _coerce_float_array(
    values: np.ndarray, *, label: str, dataset: str
) -> tuple[np.ndarray, int]:
    """Coerce a numeric feature/target array and report object values coerced."""
    array = np.asarray(values)
    coerced_count = int(array.size) if array.dtype.kind == "O" else 0
    if array.dtype.kind != "O":
        try:
            return np.asarray(array, dtype=np.float64), coerced_count
        except (TypeError, ValueError) as exc:
            raise TalentDatasetError(f"{dataset}: {label} is not numeric") from exc

    result = np.empty(array.shape, dtype=np.float64)
    for index in np.ndindex(array.shape):
        value = array[index]
        try:
            result[index] = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise TalentDatasetError(
                f"{dataset}: {label} contains genuinely nonnumeric value "
                f"{value!r} at index {index}"
            ) from exc
    return result, coerced_count


def _column_count_record(counts: np.ndarray, names: tuple[str, ...]) -> dict[str, Any]:
    return {
        "total": int(np.sum(counts)),
        "per_column": {
            name: int(count) for name, count in zip(names, np.asarray(counts).tolist())
        },
    }


def _mapping_keys(value: Any, expected: int) -> tuple[str, ...] | None:
    if not isinstance(value, Mapping) or len(value) != expected:
        return None
    keys = tuple(str(key) for key in value)
    if any(not key.strip() for key in keys) or len(set(keys)) != len(keys):
        return None
    return keys


def _feature_names(
    info: Mapping[str, Any], n_num: int, n_cat: int
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, str]]:
    nested = info.get("feature_intro")
    candidates = {
        "numeric": [
            ("num_feature_intro", info.get("num_feature_intro")),
            (
                "feature_intro.num",
                nested.get("num") if isinstance(nested, Mapping) else None,
            ),
        ],
        "categorical": [
            ("cat_feature_intro", info.get("cat_feature_intro")),
            (
                "feature_intro.cat",
                nested.get("cat") if isinstance(nested, Mapping) else None,
            ),
        ],
    }

    result = {}
    provenance = {}
    for kind, count, prefix in (
        ("numeric", n_num, "num"),
        ("categorical", n_cat, "cat"),
    ):
        if count == 0:
            result[kind] = ()
            provenance[kind] = "metadata_zero_features"
            continue
        names = None
        source = None
        for label, candidate in candidates[kind]:
            names = _mapping_keys(candidate, count)
            if names is not None:
                source = f"metadata:{label}.keys"
                break
        if names is None:
            names = tuple(f"{prefix}_{index:04d}" for index in range(count))
            source = "deterministic_synthetic_fallback"
        result[kind] = names
        provenance[kind] = source

    combined = result["numeric"] + result["categorical"]
    if len(set(combined)) != len(combined):
        result["numeric"] = tuple(f"num_{index:04d}" for index in range(n_num))
        result["categorical"] = tuple(
            f"cat_{index:04d}" for index in range(n_cat)
        )
        provenance = {
            "numeric": "deterministic_synthetic_fallback_cross_kind_collision",
            "categorical": "deterministic_synthetic_fallback_cross_kind_collision",
        }
    return result["numeric"], result["categorical"], provenance


def _typed_category(value: Any) -> Mapping[str, Any]:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (str, bool, int, float)):
        rendered = value
    else:
        rendered = repr(value)
    return MappingProxyType(
        {"type": f"{type(value).__module__}.{type(value).__qualname__}", "value": rendered}
    )


def _category_contract(
    categorical_all: np.ndarray | None, names: tuple[str, ...], dataset: str
) -> tuple[
    dict[str, tuple[Mapping[str, Any], ...]],
    dict[str, int],
    tuple[str, ...],
]:
    if categorical_all is None:
        return {}, {}, ()
    levels = {}
    cardinalities = {}
    dummy_names = []
    for column, name in enumerate(names):
        values = categorical_all[:, column]
        try:
            categories = tuple(pd.Categorical(values).categories.tolist())
        except Exception as exc:
            raise TalentDatasetError(
                f"{dataset}: categorical feature {name!r} has unusable levels: {exc}"
            ) from exc
        if not categories:
            raise TalentDatasetError(
                f"{dataset}: categorical feature {name!r} has no usable levels"
            )
        levels[name] = tuple(_typed_category(value) for value in categories)
        cardinalities[name] = len(categories)
        dummy_names.extend(f"{name}_{value}" for value in categories[1:])
    return levels, cardinalities, tuple(dummy_names)


def _canonical_hash(value: Any) -> str:
    def thaw(item):
        if isinstance(item, Mapping):
            return {str(key): thaw(val) for key, val in item.items()}
        if isinstance(item, tuple):
            return [thaw(val) for val in item]
        return item

    payload = json.dumps(
        thaw(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _row_ids_hash(values: tuple[str, ...]) -> str:
    # Local import avoids making source loading depend on the benchmark module
    # at import time while preserving the repository-wide typed row hash.
    from benchmark_protocol import hash_row_ids

    return hash_row_ids(values)


def _concat(arrays: Mapping[str, np.ndarray] | None) -> np.ndarray | None:
    if arrays is None:
        return None
    return np.concatenate([arrays[part] for part in PARTITIONS], axis=0)


def load_talent_regression_dataset(
    directory: str | Path,
    *,
    materialize_encoded: bool = True,
    max_encoded_bytes: int | None = None,
) -> TalentDataset:
    """Load one TALENT regression directory under the frozen PCS contract.

    ``materialize_encoded=False`` performs complete source validation and
    computes the exact encoded schema/size without selecting an imputation fit
    role.  This is the intended inventory and repeated-split loading path.

    ``materialize_encoded=True`` is retained as an official-split convenience:
    it applies the role-aware transformer with official-train rows as the mean
    fit scope.  Main repeated-split jobs must load with ``False`` and transform
    only after constructing their seed-specific outer 80% role.
    """
    directory = Path(directory).resolve()
    dataset = directory.name
    info = _load_info(directory)
    if info.get("task_type") != "regression":
        raise TalentDatasetError(
            f"{dataset}: task_type must be exactly 'regression'; got "
            f"{info.get('task_type')!r}"
        )
    n_num = _metadata_count(info, "n_num_features", dataset)
    n_cat = _metadata_count(info, "n_cat_features", dataset)
    if n_num + n_cat == 0:
        raise TalentDatasetError(f"{dataset}: metadata declares zero total features")

    numeric, numeric_dtypes = _load_feature_partitions(
        directory,
        prefix="N",
        expected_features=n_num,
        dataset=dataset,
    )
    categorical, categorical_dtypes = _load_feature_partitions(
        directory,
        prefix="C",
        expected_features=n_cat,
        dataset=dataset,
    )
    targets, target_dtypes, _ = _load_target_partitions(directory, dataset)
    source_dtypes = {**numeric_dtypes, **categorical_dtypes, **target_dtypes}

    for part in PARTITIONS:
        expected_rows = _partition_size(info, part, dataset)
        actual = {"y": len(targets[part])}
        if numeric is not None:
            actual["N"] = len(numeric[part])
        if categorical is not None:
            actual["C"] = len(categorical[part])
        if any(rows != expected_rows for rows in actual.values()):
            raise TalentDatasetError(
                f"{dataset}: {part} row mismatch; metadata={expected_rows}, arrays={actual}"
            )

    numeric_names, categorical_names, name_provenance = _feature_names(
        info, n_num, n_cat
    )
    numeric_coercion = {}
    target_coercion = {
        part: {
            "source_dtype": target_dtypes[f"y_{part}.npy"],
            "coerced_value_count": (
                int(targets[part].size)
                if target_dtypes[f"y_{part}.npy"] == "object"
                else 0
            ),
        }
        for part in PARTITIONS
    }
    numeric_missing = {"raw_counts": {}}
    if numeric is not None:
        for part, values in numeric.items():
            converted, coerced_count = _coerce_float_array(
                values, label=f"N_{part}.npy", dataset=dataset
            )
            infinite = np.argwhere(np.isinf(converted))
            if infinite.size:
                raise TalentDatasetError(
                    f"{dataset}: N_{part}.npy contains {len(infinite)} infinite values"
                )
            numeric[part] = converted
            numeric_coercion[part] = {
                "source_dtype": numeric_dtypes[f"N_{part}.npy"],
                "coerced_value_count": coerced_count,
                "per_column_coerced_counts": {
                    name: (len(converted) if coerced_count else 0)
                    for name in numeric_names
                },
            }

        for part in PARTITIONS:
            mask = np.isnan(numeric[part])
            counts = np.sum(mask, axis=0).astype(np.int64)
            numeric_missing["raw_counts"][part] = _column_count_record(
                counts, numeric_names
            )

    categorical_missing = {"raw_counts": {}, "replaced_counts": {}}
    if categorical is not None:
        for part, values in categorical.items():
            # Convert to Python string objects before sentinel assignment so
            # NumPy fixed-width Unicode cannot truncate ``___null___``.
            converted = np.asarray(values).astype(str).astype(object)
            mask = np.isin(converted, ["nan", "NaN", "", "None", None])
            counts = np.sum(mask, axis=0).astype(np.int64)
            categorical_missing["raw_counts"][part] = _column_count_record(
                counts, categorical_names
            )
            categorical_missing["replaced_counts"][part] = _column_count_record(
                counts, categorical_names
            )
            converted[mask] = CATEGORICAL_MISSING_SENTINEL
            categorical[part] = converted

    numeric_all = _concat(numeric)
    categorical_all = _concat(categorical)
    category_levels, cardinalities, dummy_names = _category_contract(
        categorical_all, categorical_names, dataset
    )
    encoded_names = numeric_names + dummy_names
    if not encoded_names:
        raise TalentDatasetError(
            f"{dataset}: PCS drop-first encoding produced zero encoded features; "
            "all declared categorical columns are constant"
        )
    if len(set(encoded_names)) != len(encoded_names):
        raise TalentDatasetError(
            f"{dataset}: PCS dummy naming creates duplicate encoded feature names"
        )

    row_counts = {part: len(targets[part]) for part in PARTITIONS}
    total_rows = sum(row_counts.values())
    raw_bytes = total_rows * (n_num + n_cat) * np.dtype(np.float64).itemsize
    encoded_bytes = total_rows * len(encoded_names) * np.dtype(np.float64).itemsize
    if max_encoded_bytes is not None:
        if isinstance(max_encoded_bytes, bool) or int(max_encoded_bytes) < 0:
            raise ValueError("max_encoded_bytes must be a nonnegative integer or None")
        if encoded_bytes > int(max_encoded_bytes):
            raise TalentDatasetError(
                f"{dataset}: estimated encoded float64 matrix requires {encoded_bytes} "
                f"bytes, exceeding max_encoded_bytes={int(max_encoded_bytes)}"
            )

    encoded_all = None

    offsets = {}
    start = 0
    for part in PARTITIONS:
        stop = start + row_counts[part]
        offsets[part] = (start, stop)
        start = stop

    def partition(part: str) -> TalentPartition:
        begin, end = offsets[part]
        row_ids = tuple(f"{dataset}:{part}:{index}" for index in range(row_counts[part]))
        return TalentPartition(
            name=part,
            numeric=None if numeric is None else _readonly(numeric[part]),
            categorical=None if categorical is None else _readonly(categorical[part]),
            y=_readonly(targets[part]),
            X=None if encoded_all is None else _readonly(encoded_all[begin:end]),
            row_ids=row_ids,
            full_row_slice=(begin, end),
        )

    train = partition("train")
    val = partition("val")
    test = partition("test")
    non_test_stop = offsets["val"][1]
    non_test = TalentPartition(
        name="non_test_train_plus_val",
        numeric=(
            None
            if numeric_all is None
            else _readonly(numeric_all[:non_test_stop])
        ),
        categorical=(
            None
            if categorical_all is None
            else _readonly(categorical_all[:non_test_stop])
        ),
        y=_readonly(np.concatenate([targets["train"], targets["val"]])),
        X=None if encoded_all is None else _readonly(encoded_all[:non_test_stop]),
        row_ids=train.row_ids + val.row_ids,
        full_row_slice=(0, non_test_stop),
    )

    category_config = {
        "levels": category_levels,
        "drop_first": True,
        "dummy_dtype": "int",
    }
    preprocessing = MappingProxyType(
        {
            "policy_id": PREPROCESSING_POLICY_ID,
            "operation": "pd.get_dummies(X, columns=cat_feat, drop_first=True, dtype=int)",
            "feature_partition_order": list(PARTITIONS),
            "category_level_discovery": "global_train_val_test_features",
            "transductive_category_level_discovery": True,
            "uses_test_features": True,
            "uses_test_labels": False,
            "target_derived_preprocessing": False,
            "numeric_object_coercion": numeric_coercion,
            "target_object_coercion": target_coercion,
            "numeric_nan_policy": "role_fitted_mean_then_zero_all_nan_fallback",
            "numeric_imputation": numeric_missing,
            "numeric_imputation_role_selected": False,
            "categorical_nan_policy": "new",
            "categorical_missing_tokens_after_string_cast": [
                "nan", "NaN", "", "None"
            ],
            "categorical_missing_sentinel": CATEGORICAL_MISSING_SENTINEL,
            "categorical_imputation": categorical_missing,
            "targets_imputed": False,
            "targets_must_be_scalar_finite_after_coercion": True,
            "feature_selection": "none_all_declared_features",
            "row_cap": None,
            "encoded_dense_dtype": "float64",
            "encoded_materialized": bool(materialize_encoded),
        }
    )
    result = TalentDataset(
        name=dataset,
        directory=directory,
        info=MappingProxyType(dict(info)),
        train=train,
        val=val,
        test=test,
        non_test=non_test,
        raw_numeric_feature_names=numeric_names,
        raw_categorical_feature_names=categorical_names,
        encoded_feature_names=encoded_names,
        feature_name_provenance=MappingProxyType(name_provenance),
        category_levels=MappingProxyType(category_levels),
        category_cardinalities=MappingProxyType(cardinalities),
        category_config_hash=_canonical_hash(category_config),
        source_dtypes=MappingProxyType(source_dtypes),
        partition_slices=MappingProxyType(offsets),
        raw_feature_dense_bytes_estimate=raw_bytes,
        encoded_float64_dense_bytes_estimate=encoded_bytes,
        preprocessing_provenance=preprocessing,
        encoded_materialized=False,
    )
    if not materialize_encoded:
        return result
    return transform_talent_regression_dataset(
        result,
        numeric_imputation_fit_row_ids=result.train.row_ids,
        imputation_scope="official_train_sensitivity",
        materialize_encoded=True,
    )


def transform_talent_regression_dataset(
    data: TalentDataset,
    *,
    numeric_imputation_fit_row_ids: tuple[str, ...] | list[str],
    imputation_scope: str,
    materialize_encoded: bool = True,
) -> TalentDataset:
    """Apply the frozen role-aware numeric imputation and global PCS OHE.

    Category discovery remains global over official train/validation/test
    features.  Only numeric means are role-fitted.  The ordered fit row IDs are
    persisted and hashed so two seeds with different outer roles cannot share
    a preprocessing identity accidentally.
    """
    if data.encoded_materialized or data.preprocessing_provenance.get(
        "numeric_imputation_role_selected"
    ):
        raise ValueError("role-aware TALENT transformation requires untransformed data")
    if not isinstance(imputation_scope, str) or not imputation_scope:
        raise ValueError("imputation_scope must be a nonempty protocol role label")

    all_row_ids = data.train.row_ids + data.val.row_ids + data.test.row_ids
    fit_row_ids = tuple(map(str, numeric_imputation_fit_row_ids))
    if not fit_row_ids or len(set(fit_row_ids)) != len(fit_row_ids):
        raise ValueError("numeric imputation fit row IDs must be nonempty and unique")
    position_by_id = {row_id: index for index, row_id in enumerate(all_row_ids)}
    try:
        fit_positions = np.asarray(
            [position_by_id[row_id] for row_id in fit_row_ids], dtype=np.int64
        )
    except KeyError as exc:
        raise ValueError(
            f"numeric imputation fit row is outside the dataset: {exc.args[0]!r}"
        ) from exc

    numeric_all_raw = (
        None
        if data.train.numeric is None
        else np.concatenate(
            [data.train.numeric, data.val.numeric, data.test.numeric], axis=0
        )
    )
    categorical_all = (
        None
        if data.train.categorical is None
        else np.concatenate(
            [data.train.categorical, data.val.categorical, data.test.categorical],
            axis=0,
        )
    )
    numeric_all = None
    fit_means = np.empty(0, dtype=np.float64)
    all_nan = np.empty(0, dtype=bool)
    imputed_counts = {}
    if numeric_all_raw is not None:
        numeric_all = np.asarray(numeric_all_raw, dtype=np.float64).copy()
        fit_values = numeric_all[fit_positions]
        valid_counts = np.sum(~np.isnan(fit_values), axis=0)
        sums = np.nansum(fit_values, axis=0)
        fit_means = np.divide(
            sums,
            valid_counts,
            out=np.full(data.n_raw_numeric_features, np.nan, dtype=np.float64),
            where=valid_counts > 0,
        )
        all_nan = valid_counts == 0
        # Exact TALENT classical fallback after a mean-fitted column is all NaN.
        fit_means = np.nan_to_num(fit_means)
        mask = np.isnan(numeric_all)
        if np.any(mask):
            rows, columns = np.where(mask)
            numeric_all[rows, columns] = fit_means[columns]
        if not np.isfinite(numeric_all).all():
            raise TalentDatasetError(
                f"{data.name}: numeric features are nonfinite after role-fitted mean imputation"
            )
        for part in PARTITIONS:
            begin, end = data.partition_slices[part]
            counts = np.sum(mask[begin:end], axis=0).astype(np.int64)
            imputed_counts[part] = _column_count_record(
                counts, data.raw_numeric_feature_names
            )

    encoded_all = None
    if materialize_encoded:
        columns = {}
        if numeric_all is not None:
            columns.update(
                {
                    name: numeric_all[:, index]
                    for index, name in enumerate(data.raw_numeric_feature_names)
                }
            )
        if categorical_all is not None:
            columns.update(
                {
                    name: categorical_all[:, index]
                    for index, name in enumerate(data.raw_categorical_feature_names)
                }
            )
        raw_frame = pd.DataFrame(
            columns,
            columns=data.raw_numeric_feature_names
            + data.raw_categorical_feature_names,
        )
        encoded_frame = pd.get_dummies(
            raw_frame,
            columns=list(data.raw_categorical_feature_names),
            drop_first=True,
            dtype=int,
        )
        actual_names = tuple(map(str, encoded_frame.columns))
        if actual_names != data.encoded_feature_names:
            raise TalentDatasetError(
                f"{data.name}: encoded schema changed during role transform: "
                f"estimated={data.encoded_feature_names}, actual={actual_names}"
            )
        encoded_all = encoded_frame.to_numpy(dtype=np.float64, copy=True)
        if not np.isfinite(encoded_all).all():
            raise TalentDatasetError(
                f"{data.name}: encoded matrix contains nonfinite values"
            )

    def transformed_partition(partition: TalentPartition) -> TalentPartition:
        begin, end = partition.full_row_slice
        return replace(
            partition,
            numeric=(
                None if numeric_all is None else _readonly(numeric_all[begin:end])
            ),
            X=None if encoded_all is None else _readonly(encoded_all[begin:end]),
        )

    train = transformed_partition(data.train)
    val = transformed_partition(data.val)
    test = transformed_partition(data.test)
    non_test_stop = data.val.full_row_slice[1]
    non_test = replace(
        data.non_test,
        numeric=(
            None if numeric_all is None else _readonly(numeric_all[:non_test_stop])
        ),
        X=None if encoded_all is None else _readonly(encoded_all[:non_test_stop]),
    )
    numeric_imputation = {
        "fit_scope": imputation_scope,
        "fit_row_count": len(fit_row_ids),
        "fit_row_hash": _row_ids_hash(fit_row_ids),
        "fit_means": {
            name: float(value)
            for name, value in zip(data.raw_numeric_feature_names, fit_means)
        },
        "all_nan_fit_columns": [
            name
            for name, missing in zip(data.raw_numeric_feature_names, all_nan)
            if missing
        ],
        "raw_counts": data.preprocessing_provenance["numeric_imputation"][
            "raw_counts"
        ],
        "imputed_counts": imputed_counts,
    }
    provenance = dict(data.preprocessing_provenance)
    provenance.update(
        {
            "numeric_imputation_role_selected": True,
            "numeric_imputation_fit_scope": imputation_scope,
            "numeric_imputation": numeric_imputation,
            "encoded_materialized": bool(materialize_encoded),
        }
    )
    provenance["role_transform_hash"] = _canonical_hash(
        {
            "policy_id": PREPROCESSING_POLICY_ID,
            "fit_scope": imputation_scope,
            "fit_row_hash": numeric_imputation["fit_row_hash"],
            "fit_means": numeric_imputation["fit_means"],
            "all_nan_fit_columns": numeric_imputation["all_nan_fit_columns"],
            "encoded_feature_names": data.encoded_feature_names,
            "category_config_hash": data.category_config_hash,
        }
    )
    return replace(
        data,
        train=train,
        val=val,
        test=test,
        non_test=non_test,
        preprocessing_provenance=MappingProxyType(provenance),
        encoded_materialized=bool(materialize_encoded),
    )


__all__ = [
    "CATEGORICAL_MISSING_SENTINEL",
    "PARTITIONS",
    "PREPROCESSING_POLICY_ID",
    "TalentDataset",
    "TalentDatasetError",
    "TalentPartition",
    "categorical_missing_count",
    "load_talent_regression_dataset",
    "transform_talent_regression_dataset",
]
