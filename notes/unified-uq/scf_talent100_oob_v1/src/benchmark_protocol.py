"""Typed in-memory benchmark manifests and strict paired regression metrics.

This module defines protocol identity and evaluation contracts only.  It does
not load data, select learners, run benchmarks, serialize fitted artifacts, or
implement a cache.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum
import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Any, Iterable, Mapping

import numpy as np
from sklearn.model_selection import train_test_split


EXACT_RANK_POLICY_ID = "direct_integer_conformal_order_v1"
METRIC_POLICY_ID = "paired_regression_metrics_v1"
ALIGNED_RNG_POLICY_ID = "numpy_seedsequence_named_substreams_v1"
ALIGNED_AGGREGATION_POLICY_ID = "median_numpy_higher_oob_train_all_eval_v1"
MANIFEST_SCHEMA_VERSION = "benchmark_manifest_v1"

_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_IDENTIFIER_RE = re.compile(r"^[a-z][a-z0-9_.-]*$")


class ProtocolId(str, Enum):
    """Declared end-to-end benchmark tracks; unknown values are invalid."""

    ALIGNED_SPLIT_V1 = "aligned_split_v1"
    ALIGNED_SPLIT_CAPPED_PILOT_V2 = "aligned_split_capped_pilot_v2"
    ALIGNED_TWO_STAGE_OOB_CAPPED_PILOT_V1 = (
        "aligned_two_stage_oob_capped_pilot_v1"
    )
    ALIGNED_TWO_STAGE_OOB_V1 = "aligned_two_stage_oob_v1"
    ALIGNED_TALENT_OFFICIAL_TEST_TWO_STAGE_OOB_V1 = (
        "aligned_talent_official_test_two_stage_oob_v1"
    )
    ALIGNED_TALENT_PCS_REPEATED_SPLIT_TWO_STAGE_OOB_V1 = (
        "aligned_talent_pcs_repeated_split_two_stage_oob_v1"
    )
    ALIGNED_TALENT_OFFICIAL_SPLIT_SENSITIVITY_TWO_STAGE_OOB_V1 = (
        "aligned_talent_official_split_sensitivity_two_stage_oob_v1"
    )
    ALIGNED_SPLIT_DISJOINT_TUNE_SENSITIVITY_V1 = (
        "aligned_split_disjoint_tune_sensitivity_v1"
    )
    NATIVE_DATA_EFFICIENT_V1 = "native_data_efficient_v1"
    CLEAR_APPROX_OOB_SENSITIVITY_V1 = "clear_approx_oob_sensitivity_v1"
    PAPER_PCS_SOURCE_V1 = "paper_pcs_source_v1"
    PAPER_CLEAR_STANDARD_V1 = "paper_clear_standard_v1"
    PAPER_CLEAR_CONFORMALIZED_V1 = "paper_clear_conformalized_v1"
    PAPER_COMPONENT_PLUS_EXTENSION_V1 = "paper_component_plus_extension_v1"
    PAPER_BASELINE_REFERENCE_V2 = "paper_baseline_reference_v2"


class MethodId(str, Enum):
    """Closed method labels across aligned and paper-reference tracks."""

    PCS_UQ = "pcs_uq"
    PCS_UQ_PLUS = "pcs_uq_plus"
    CLEAR = "clear"
    CLEAR_PLUS = "clear_plus"
    ADDITIVE_SPLIT_CONFORMAL = "additive_split_conformal"
    STUDENTIZED_CONFORMAL = "studentized_conformal"
    ADDITIVE_SHARED_CENTER = "additive_shared_center"
    STUDENTIZED_SHARED_CENTER = "studentized_shared_center"
    ADDITIVE_SINGLE_CENTER = "additive_single_center"
    STUDENTIZED_SINGLE_CENTER = "studentized_single_center"
    ADDITIVE_PAPER_REFERENCE = "additive_paper_learner_reference"
    STUDENTIZED_PAPER_REFERENCE = "studentized_paper_learner_reference"
    ADDITIVE_OOB = "additive_oob"
    PCS_UQ_OOB = "pcs_uq_oob"
    PCS_UQ_PLUS_OOB = "pcs_uq_plus_oob"
    CLEAR_OOB = "clear_oob"
    CLEAR_PLUS_OOB = "clear_plus_oob"
    CLEAR_ALEATORIC_OOB = "clear_aleatoric_oob"
    ADDITIVE_SPLIT_EMPIRICAL_SHARED_SCREEN = (
        "additive_split_empirical_shared_screen"
    )


class ResultFamily(str, Enum):
    ALIGNED = "aligned"
    NATIVE = "native"
    PAPER = "paper"


class RowCapPolicy(str, Enum):
    UNCAPPED = "uncapped"
    DECLARED_CAP = "declared_cap"


class NormalizedMetricStatus(str, Enum):
    DEFINED = "defined"
    UNDEFINED_ZERO_RESPONSE_RANGE = "undefined_zero_response_range"


class PolicyResultStatus(str, Enum):
    FINITE_PERFORMANCE = "finite_performance"
    UNATTAINABLE_LOW_ALPHA = "unattainable_low_alpha"


class WidthRatioStatus(str, Enum):
    DEFINED = "defined"
    UNDEFINED_ZERO_PCS_WIDTH = "undefined_zero_pcs_width"


_ALIGNED_PROTOCOLS = {
    ProtocolId.ALIGNED_SPLIT_V1,
    ProtocolId.ALIGNED_SPLIT_CAPPED_PILOT_V2,
    ProtocolId.ALIGNED_SPLIT_DISJOINT_TUNE_SENSITIVITY_V1,
    ProtocolId.ALIGNED_TWO_STAGE_OOB_CAPPED_PILOT_V1,
    ProtocolId.ALIGNED_TWO_STAGE_OOB_V1,
    ProtocolId.ALIGNED_TALENT_OFFICIAL_TEST_TWO_STAGE_OOB_V1,
    ProtocolId.ALIGNED_TALENT_PCS_REPEATED_SPLIT_TWO_STAGE_OOB_V1,
    ProtocolId.ALIGNED_TALENT_OFFICIAL_SPLIT_SENSITIVITY_TWO_STAGE_OOB_V1,
}
_PAPER_PROTOCOLS = {
    ProtocolId.PAPER_PCS_SOURCE_V1,
    ProtocolId.PAPER_CLEAR_STANDARD_V1,
    ProtocolId.PAPER_CLEAR_CONFORMALIZED_V1,
    ProtocolId.PAPER_COMPONENT_PLUS_EXTENSION_V1,
    ProtocolId.PAPER_BASELINE_REFERENCE_V2,
}
_CLEAR_METHODS = {
    MethodId.CLEAR,
    MethodId.CLEAR_PLUS,
    MethodId.CLEAR_OOB,
    MethodId.CLEAR_PLUS_OOB,
    MethodId.CLEAR_ALEATORIC_OOB,
}

TALENT_METHODS = (
    MethodId.ADDITIVE_OOB,
    MethodId.PCS_UQ_OOB,
    MethodId.PCS_UQ_PLUS_OOB,
    MethodId.CLEAR_OOB,
    MethodId.CLEAR_PLUS_OOB,
    MethodId.CLEAR_ALEATORIC_OOB,
    MethodId.ADDITIVE_SPLIT_EMPIRICAL_SHARED_SCREEN,
)
TALENT_SEEDS = tuple(range(777, 787))

TALENT_RNG_ROLES = (
    "screen_split",
    "epistemic_bootstrap",
    "aleatoric_screen",
    "aleatoric_bootstrap",
)


def named_rng_substream_seed(seed: int, role: str) -> int:
    """Return the frozen SeedSequence-derived integer for one named role."""
    seed = _nonnegative_int(seed, "seed")
    if role not in TALENT_RNG_ROLES:
        raise ValueError(f"Unknown TALENT RNG role {role!r}.")
    if role == "screen_split":
        # Preserve the established seeded 75/25 screening split exactly.
        return seed
    role_code = int.from_bytes(hashlib.sha256(role.encode()).digest()[:4], "little")
    child = np.random.SeedSequence([seed, role_code]).generate_state(1)[0]
    return int(child % (2**31 - 1))


def talent_rng_substreams(seed: int) -> dict[str, int]:
    """Materialize every named RNG substream required by the TALENT protocol."""
    return {role: named_rng_substream_seed(seed, role) for role in TALENT_RNG_ROLES}


def talent_screen_split_positions(n_rows: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Canonical ordered 75/25 screen/additive role constructor."""
    n_rows = _positive_int(n_rows, "n_rows")
    seed = _nonnegative_int(seed, "seed")
    positions = np.arange(n_rows, dtype=np.int64)
    train, validation = train_test_split(
        positions,
        test_size=0.25,
        random_state=talent_rng_substreams(seed)["screen_split"],
        shuffle=True,
    )
    return np.asarray(train, dtype=np.int64), np.asarray(validation, dtype=np.int64)


def talent_main_outer_split_positions(
    n_rows: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Exact PCS repeated-split outer 80/20 role constructor.

    This intentionally calls sklearn with the literal PI-frozen arguments and
    does not use a derived RNG substream.
    """
    n_rows = _positive_int(n_rows, "n_rows")
    seed = _nonnegative_int(seed, "seed")
    positions = np.arange(n_rows, dtype=np.int64)
    fit_pool, test = train_test_split(
        positions,
        test_size=0.2,
        random_state=seed,
        shuffle=True,
    )
    return np.asarray(fit_pool, dtype=np.int64), np.asarray(test, dtype=np.int64)


def _enum_value(enum_type, value, label):
    try:
        return value if isinstance(value, enum_type) else enum_type(value)
    except (TypeError, ValueError) as exc:
        allowed = ", ".join(item.value for item in enum_type)
        raise ValueError(f"Unknown {label} {value!r}; expected one of: {allowed}.") from exc


def _canonical_alpha(alpha, *, label="alpha") -> str:
    if not isinstance(alpha, str):
        raise TypeError(f"{label} must be a canonical decimal string, not {type(alpha).__name__}.")
    try:
        value = Decimal(alpha)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{label} must be a canonical decimal strictly between 0 and 1.") from exc
    if not value.is_finite() or not Decimal(0) < value < Decimal(1):
        raise ValueError(f"{label} must be a canonical decimal strictly between 0 and 1.")
    canonical = format(value, "f").rstrip("0").rstrip(".")
    if canonical.startswith("."):
        canonical = "0" + canonical
    if alpha != canonical:
        raise ValueError(
            f"{label} must use canonical decimal spelling {canonical!r}; got {alpha!r}."
        )
    return canonical


def _validate_sha256(value, label, *, optional=False):
    if value is None and optional:
        return None
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must have canonical format 'sha256:' plus 64 lowercase hex digits.")
    return value


def _validate_identifier(value, label):
    if not isinstance(value, str) or _IDENTIFIER_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a nonempty canonical lowercase policy identifier.")
    return value


def _canonical_json_value(value, path="config"):
    if isinstance(value, Mapping):
        result = {}
        bad_keys = [key for key in value if not isinstance(key, str)]
        if bad_keys:
            raise TypeError(f"{path} mapping keys must be strings; got {bad_keys[0]!r}.")
        for key in sorted(value):
            result[key] = _canonical_json_value(value[key], f"{path}.{key}")
        return result
    if isinstance(value, (list, tuple)):
        return [
            _canonical_json_value(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, np.ndarray):
        raise TypeError(f"{path} may not contain arrays or fitted objects.")
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} floating values must be finite.")
        return value
    raise TypeError(
        f"{path} must contain only JSON scalar/list/mapping values, not {type(value).__name__}."
    )


def _freeze_json(value):
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze_json(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value


def _thaw_json(value):
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_json_bytes(value) -> bytes:
    canonical = _canonical_json_value(value)
    return json.dumps(
        canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def canonical_config_hash(config: Mapping[str, Any]) -> str:
    """Hash a JSON-only policy configuration independent of mapping order."""
    return "sha256:" + hashlib.sha256(_canonical_json_bytes(config)).hexdigest()


def _normalize_row_ids(values, label, *, required=True):
    if values is None:
        if required:
            raise ValueError(f"{label} is required and must be one-dimensional and nonempty.")
        return None
    arr = np.asarray(values, dtype=object)
    if arr.ndim != 1:
        raise ValueError(f"{label} must be one-dimensional; got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{label} must be nonempty.")
    normalized = []
    tokens = []
    for index, value in enumerate(arr.tolist()):
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            raise TypeError(
                f"{label}[{index}] must be an integer or string row identifier; got {value!r}."
            )
        normalized.append(value)
        tokens.append((type(value).__name__, value))
    if len(set(tokens)) != len(tokens):
        raise ValueError(f"{label} must contain unique row IDs; duplicate IDs were found.")
    return tuple(normalized)


def hash_row_ids(row_ids) -> str:
    """Hash typed row IDs in their exact order."""
    normalized = _normalize_row_ids(row_ids, "row_ids")
    typed = [
        {"type": "int" if isinstance(value, int) else "str", "value": value}
        for value in normalized
    ]
    return "sha256:" + hashlib.sha256(_canonical_json_bytes(typed)).hexdigest()


def _row_token_set(values):
    return {(type(value).__name__, value) for value in values}


def _positive_int(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{label} must be an explicit positive integer.")
    value = int(value)
    if value <= 0:
        raise ValueError(f"{label} must be a positive integer.")
    return value


def _nonnegative_int(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{label} must be an explicit nonnegative integer.")
    value = int(value)
    if value < 0:
        raise ValueError(f"{label} must be a nonnegative integer.")
    return value


@dataclass(frozen=True)
class ResultKey:
    """Collision-resistant logical result identity across protocol tracks."""

    protocol: ProtocolId
    dataset: str
    seed: int
    method: MethodId

    def __post_init__(self):
        object.__setattr__(self, "protocol", _enum_value(ProtocolId, self.protocol, "protocol"))
        object.__setattr__(self, "method", _enum_value(MethodId, self.method, "method"))
        if not isinstance(self.dataset, str) or not self.dataset.strip():
            raise ValueError("dataset must be a nonempty string.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise TypeError("seed must be an explicit integer.")
        object.__setattr__(self, "seed", int(self.seed))


@dataclass(frozen=True)
class BenchmarkManifest:
    """Validated, immutable in-memory identity for one benchmark job.

    Configurations are restricted to JSON values and frozen recursively.  No
    fitted estimator or numeric artifact array belongs in this manifest.
    """

    schema_version: str
    protocol: ProtocolId
    result_family: ResultFamily
    dataset_name: str
    dataset_content_hash: str
    original_row_order_hash: str
    methods: tuple[MethodId, ...]
    alpha: str
    split_seed: int
    train_row_ids: tuple
    calibration_row_ids: tuple
    test_row_ids: tuple
    tune_row_ids: tuple | None
    row_cap_policy: RowCapPolicy
    row_cap: int | None
    center_config: Mapping[str, Any]
    center_config_hash: str
    preprocessor_config: Mapping[str, Any]
    preprocessor_config_hash: str
    preprocessor_fit_row_hash: str
    b_ep: int
    b_al: int | None
    center_aggregation_policy: str
    bootstrap_aggregation_policy: str
    gamma_policy_id: str
    rank_policy_id: str
    rng_policy_id: str
    aleatoric_learner_policy_hash: str | None
    studentized_learner_policy_hash: str | None
    metric_policy_id: str
    split_algorithm_version: str
    code_version: str
    config_version: str
    claim_aligned: bool = False
    claim_exact_paper: bool = False
    manifest_hash: str = field(init=False)

    def __post_init__(self):
        if self.schema_version != MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"schema_version must be {MANIFEST_SCHEMA_VERSION!r}; got {self.schema_version!r}."
            )
        protocol = _enum_value(ProtocolId, self.protocol, "protocol")
        family = _enum_value(ResultFamily, self.result_family, "result family")
        cap_policy = _enum_value(RowCapPolicy, self.row_cap_policy, "row-cap policy")
        object.__setattr__(self, "protocol", protocol)
        object.__setattr__(self, "result_family", family)
        object.__setattr__(self, "row_cap_policy", cap_policy)

        if not isinstance(self.dataset_name, str) or not self.dataset_name.strip():
            raise ValueError("dataset_name must be a nonempty string.")
        _validate_sha256(self.dataset_content_hash, "dataset_content_hash")
        _validate_sha256(self.original_row_order_hash, "original_row_order_hash")
        alpha = _canonical_alpha(self.alpha)
        object.__setattr__(self, "alpha", alpha)
        split_seed = _nonnegative_int(self.split_seed, "split_seed")
        object.__setattr__(self, "split_seed", split_seed)

        try:
            methods = tuple(_enum_value(MethodId, method, "method") for method in self.methods)
        except TypeError as exc:
            raise TypeError("methods must be an iterable of declared method labels.") from exc
        if not methods:
            raise ValueError("methods must contain at least one declared method.")
        if len(set(methods)) != len(methods):
            raise ValueError("methods contains a duplicate method label.")
        object.__setattr__(self, "methods", methods)

        train = _normalize_row_ids(self.train_row_ids, "train_row_ids")
        calibration = _normalize_row_ids(
            self.calibration_row_ids, "calibration_row_ids"
        )
        test = _normalize_row_ids(self.test_row_ids, "test_row_ids")
        tune_required = (
            protocol is ProtocolId.ALIGNED_SPLIT_DISJOINT_TUNE_SENSITIVITY_V1
        )
        tune = _normalize_row_ids(
            self.tune_row_ids, "tune_row_ids", required=tune_required
        )
        if protocol is ProtocolId.ALIGNED_SPLIT_V1 and tune is not None:
            raise ValueError("Primary aligned_split_v1 rejects tune rows; use the disjoint sensitivity protocol.")
        object.__setattr__(self, "train_row_ids", train)
        object.__setattr__(self, "calibration_row_ids", calibration)
        object.__setattr__(self, "test_row_ids", test)
        object.__setattr__(self, "tune_row_ids", tune)

        splits = {"train": train, "calibration": calibration, "test": test}
        if tune is not None:
            splits["tune"] = tune
        names = list(splits)
        for index, left_name in enumerate(names):
            for right_name in names[index + 1 :]:
                overlap = _row_token_set(splits[left_name]) & _row_token_set(splits[right_name])
                if overlap:
                    preview = [value for _, value in sorted(overlap, key=repr)[:10]]
                    raise ValueError(
                        f"Split row IDs must be pairwise disjoint; {left_name} and "
                        f"{right_name} overlap at {preview}."
                    )

        if cap_policy is RowCapPolicy.UNCAPPED:
            if self.row_cap is not None:
                raise ValueError("An uncapped row-cap policy must have row_cap=None.")
        else:
            object.__setattr__(self, "row_cap", _positive_int(self.row_cap, "row_cap"))
        if (
            protocol in _ALIGNED_PROTOCOLS
            and protocol is not ProtocolId.ALIGNED_SPLIT_CAPPED_PILOT_V2
            and cap_policy is not RowCapPolicy.UNCAPPED
        ):
            raise ValueError("Primary aligned protocols must be explicitly uncapped; hidden or declared caps are forbidden.")
        if (
            protocol is ProtocolId.ALIGNED_SPLIT_CAPPED_PILOT_V2
            and cap_policy is not RowCapPolicy.DECLARED_CAP
        ):
            raise ValueError(
                "The capped aligned pilot protocol requires an explicit declared cap."
            )

        center = _canonical_json_value(self.center_config, "center_config")
        preprocessor = _canonical_json_value(
            self.preprocessor_config, "preprocessor_config"
        )
        if canonical_config_hash(center) != self.center_config_hash:
            raise ValueError("center_config_hash does not match canonical center_config data.")
        if canonical_config_hash(preprocessor) != self.preprocessor_config_hash:
            raise ValueError(
                "preprocessor_config_hash does not match canonical preprocessor_config data."
            )
        object.__setattr__(self, "center_config", _freeze_json(center))
        object.__setattr__(self, "preprocessor_config", _freeze_json(preprocessor))
        _validate_sha256(self.center_config_hash, "center_config_hash")
        _validate_sha256(self.preprocessor_config_hash, "preprocessor_config_hash")
        _validate_sha256(self.preprocessor_fit_row_hash, "preprocessor_fit_row_hash")
        expected_fit_hash = hash_row_ids(train)
        if self.preprocessor_fit_row_hash != expected_fit_hash:
            raise ValueError(
                "preprocessor_fit_row_hash must identify train rows only, in exact train order."
            )

        object.__setattr__(self, "b_ep", _positive_int(self.b_ep, "B_ep"))
        if self.b_al is not None:
            object.__setattr__(self, "b_al", _positive_int(self.b_al, "B_al"))
        if _CLEAR_METHODS & set(methods):
            if self.b_al is None:
                raise ValueError("B_al is required when CLEAR or CLEAR+ is declared.")
            _validate_sha256(
                self.aleatoric_learner_policy_hash,
                "aleatoric_learner_policy_hash",
            )
        else:
            _validate_sha256(
                self.aleatoric_learner_policy_hash,
                "aleatoric_learner_policy_hash",
                optional=True,
            )
        if MethodId.STUDENTIZED_CONFORMAL in methods:
            _validate_sha256(
                self.studentized_learner_policy_hash,
                "studentized_learner_policy_hash",
            )
        else:
            _validate_sha256(
                self.studentized_learner_policy_hash,
                "studentized_learner_policy_hash",
                optional=True,
            )

        for label in (
            "center_aggregation_policy",
            "bootstrap_aggregation_policy",
            "gamma_policy_id",
            "rank_policy_id",
            "rng_policy_id",
            "metric_policy_id",
            "split_algorithm_version",
            "code_version",
            "config_version",
        ):
            _validate_identifier(getattr(self, label), label)

        if protocol in _ALIGNED_PROTOCOLS:
            if family is not ResultFamily.ALIGNED or not self.claim_aligned:
                raise ValueError("Aligned protocols require the aligned result family and claim_aligned=True.")
            if self.claim_exact_paper:
                raise ValueError("Aligned protocols cannot claim exact paper parity.")
            if self.rank_policy_id != EXACT_RANK_POLICY_ID:
                raise ValueError(
                    "Aligned protocols require exact direct rank policy; legacy NumPy-higher is forbidden."
                )
            if self.rng_policy_id != ALIGNED_RNG_POLICY_ID:
                raise ValueError(
                    "Aligned protocols require local named RNG substreams; source global RNG is forbidden."
                )
            if self.metric_policy_id != METRIC_POLICY_ID:
                raise ValueError(f"Aligned protocols require metric policy {METRIC_POLICY_ID!r}.")
            forbidden_gamma = ("legacy", "paper_pcs", "bounded_binary", "numpy_higher")
            if any(token in self.gamma_policy_id for token in forbidden_gamma):
                raise ValueError("Legacy binary/NumPy-higher paper gamma policies cannot be labeled aligned.")
            if self.center_aggregation_policy != "median":
                raise ValueError("Aligned protocols require the declared median center aggregation.")
            if self.bootstrap_aggregation_policy != ALIGNED_AGGREGATION_POLICY_ID:
                raise ValueError("Aligned protocols require the declared bootstrap aggregation policy.")
        elif protocol in _PAPER_PROTOCOLS:
            if family is not ResultFamily.PAPER or self.claim_aligned:
                raise ValueError("Paper protocols cannot claim aligned status or use the aligned result family.")
            if (
                protocol is ProtocolId.PAPER_COMPONENT_PLUS_EXTENSION_V1
                and self.claim_exact_paper
            ):
                raise ValueError(
                    "The paper component plus extension is local and cannot claim exact paper parity."
                )
        else:
            if family is not ResultFamily.NATIVE or self.claim_aligned:
                raise ValueError("Native/sensitivity protocols require the native result family and cannot claim aligned status.")
            if self.claim_exact_paper:
                raise ValueError("Native/sensitivity protocols cannot claim exact paper parity.")

        payload = self.canonical_data()
        object.__setattr__(
            self,
            "manifest_hash",
            "sha256:" + hashlib.sha256(_canonical_json_bytes(payload)).hexdigest(),
        )

    @property
    def result_keys(self):
        return tuple(
            ResultKey(self.protocol, self.dataset_name, self.split_seed, method)
            for method in self.methods
        )

    @property
    def test_row_hash(self):
        return hash_row_ids(self.test_row_ids)

    def canonical_data(self):
        """Return model-free canonical manifest data used for its hash."""
        return {
            "schema_version": self.schema_version,
            "protocol": self.protocol.value,
            "result_family": self.result_family.value,
            "dataset_name": self.dataset_name,
            "dataset_content_hash": self.dataset_content_hash,
            "original_row_order_hash": self.original_row_order_hash,
            "methods": [method.value for method in self.methods],
            "alpha": self.alpha,
            "split_seed": self.split_seed,
            "row_ids": {
                "train": list(self.train_row_ids),
                "calibration": list(self.calibration_row_ids),
                "test": list(self.test_row_ids),
                "tune": None if self.tune_row_ids is None else list(self.tune_row_ids),
            },
            "row_cap_policy": self.row_cap_policy.value,
            "row_cap": self.row_cap,
            "center_config": _thaw_json(self.center_config),
            "center_config_hash": self.center_config_hash,
            "preprocessor_config": _thaw_json(self.preprocessor_config),
            "preprocessor_config_hash": self.preprocessor_config_hash,
            "preprocessor_fit_row_hash": self.preprocessor_fit_row_hash,
            "B_ep": self.b_ep,
            "B_al": self.b_al,
            "center_aggregation_policy": self.center_aggregation_policy,
            "bootstrap_aggregation_policy": self.bootstrap_aggregation_policy,
            "gamma_policy_id": self.gamma_policy_id,
            "rank_policy_id": self.rank_policy_id,
            "rng_policy_id": self.rng_policy_id,
            "aleatoric_learner_policy_hash": self.aleatoric_learner_policy_hash,
            "studentized_learner_policy_hash": self.studentized_learner_policy_hash,
            "metric_policy_id": self.metric_policy_id,
            "split_algorithm_version": self.split_algorithm_version,
            "code_version": self.code_version,
            "config_version": self.config_version,
            "claim_aligned": self.claim_aligned,
            "claim_exact_paper": self.claim_exact_paper,
        }

    def validate_fit_request(
        self,
        *,
        alpha,
        n_bootstraps,
        train_row_ids,
        calibration_row_ids,
        test_row_ids,
        center_aggregation_policy,
        bootstrap_aggregation_policy,
    ):
        """Fail before fitting if a requested bundle differs from this job."""
        if _canonical_alpha(alpha) != self.alpha:
            raise ValueError(f"Bundle alpha {alpha!r} does not match manifest alpha {self.alpha!r}.")
        if _positive_int(n_bootstraps, "B_ep") != self.b_ep:
            raise ValueError(
                f"Bundle B_ep {n_bootstraps!r} does not match manifest B_ep {self.b_ep}."
            )
        for label, supplied, expected in (
            ("train", train_row_ids, self.train_row_ids),
            ("calibration", calibration_row_ids, self.calibration_row_ids),
            ("test", test_row_ids, self.test_row_ids),
        ):
            actual = _normalize_row_ids(supplied, f"{label}_row_ids")
            if actual != expected:
                kind = "order" if _row_token_set(actual) == _row_token_set(expected) else "membership"
                raise ValueError(f"Bundle {label} row {kind} does not match the manifest.")
        if center_aggregation_policy != self.center_aggregation_policy:
            raise ValueError("Bundle center aggregation does not match the manifest.")
        if bootstrap_aggregation_policy != self.bootstrap_aggregation_policy:
            raise ValueError("Bundle bootstrap aggregation does not match the manifest.")
        return True

    def validate_bundle(self, bundle):
        """Validate retained bundle identity without loading or serializing it."""
        required = (
            "alpha",
            "n_bootstraps",
            "train_row_ids",
            "calibration_row_ids",
            "test_row_ids",
            "row_id_hashes",
            "center_aggregation_policy",
            "bootstrap_aggregation_policy",
            "manifest_hash",
            "center_config_hash",
            "preprocessor_config_hash",
        )
        missing = [name for name in required if not hasattr(bundle, name)]
        if missing:
            raise ValueError(f"Shared bundle lacks manifest identity fields: {missing}.")
        self.validate_fit_request(
            alpha=bundle.alpha,
            n_bootstraps=bundle.n_bootstraps,
            train_row_ids=bundle.train_row_ids,
            calibration_row_ids=bundle.calibration_row_ids,
            test_row_ids=bundle.test_row_ids,
            center_aggregation_policy=bundle.center_aggregation_policy,
            bootstrap_aggregation_policy=bundle.bootstrap_aggregation_policy,
        )
        expected_hashes = {
            "train": hash_row_ids(self.train_row_ids),
            "calibration": hash_row_ids(self.calibration_row_ids),
            "test": hash_row_ids(self.test_row_ids),
        }
        if dict(bundle.row_id_hashes) != expected_hashes:
            raise ValueError("Bundle row-ID hashes do not match exact manifest row order.")
        if bundle.manifest_hash != self.manifest_hash:
            raise ValueError("Bundle manifest hash does not match this manifest.")
        if bundle.center_config_hash != self.center_config_hash:
            raise ValueError("Bundle center config identity does not match the manifest.")
        if bundle.preprocessor_config_hash != self.preprocessor_config_hash:
            raise ValueError("Bundle preprocessor config identity does not match the manifest.")
        return True


@dataclass(frozen=True)
class OobBenchmarkManifest:
    """Validated identity for one aligned practical two-stage-OOB job.

    Unlike :class:`BenchmarkManifest`, this schema has one full fit pool whose
    rows are also the declared OOB score rows.  Screening rows only record the
    temporary selection partition and are never represented as calibration
    rows.
    """

    schema_version: str
    protocol: ProtocolId
    result_family: ResultFamily
    dataset_name: str
    dataset_content_hash: str
    original_row_order_hash: str
    methods: tuple[MethodId, ...]
    alpha: str
    split_seed: int
    fit_pool_row_ids: tuple
    score_row_ids: tuple
    test_row_ids: tuple
    screen_train_row_ids: tuple
    screen_validation_row_ids: tuple
    row_cap_policy: RowCapPolicy
    row_cap: int | None
    center_config: Mapping[str, Any]
    center_config_hash: str
    preprocessor_config: Mapping[str, Any]
    preprocessor_config_hash: str
    preprocessor_fit_row_hash: str
    b_ep: int
    b_al: int
    center_aggregation_policy: str
    bootstrap_aggregation_policy: str
    gamma_policy_id: str
    rank_policy_id: str
    rng_policy_id: str
    aleatoric_learner_policy_hash: str
    metric_policy_id: str
    split_algorithm_version: str
    code_version: str
    config_version: str
    strict_response_exclusion: bool
    two_stage_oob: bool
    claim_aligned: bool = False
    claim_exact_paper: bool = False
    manifest_hash: str = field(init=False)

    def __post_init__(self):
        if self.schema_version != "oob_benchmark_manifest_v1":
            raise ValueError(
                "schema_version must be 'oob_benchmark_manifest_v1' for an OOB manifest."
            )
        protocol = _enum_value(ProtocolId, self.protocol, "protocol")
        if protocol not in {
            ProtocolId.ALIGNED_TWO_STAGE_OOB_CAPPED_PILOT_V1,
            ProtocolId.ALIGNED_TWO_STAGE_OOB_V1,
        }:
            raise ValueError("OobBenchmarkManifest requires the aligned two-stage-OOB protocol.")
        family = _enum_value(ResultFamily, self.result_family, "result family")
        if family is not ResultFamily.ALIGNED or not self.claim_aligned:
            raise ValueError("The aligned OOB protocol requires aligned family and claim_aligned=True.")
        if self.claim_exact_paper:
            raise ValueError("The aligned OOB protocol cannot claim exact paper parity.")
        object.__setattr__(self, "protocol", protocol)
        object.__setattr__(self, "result_family", family)

        if not isinstance(self.dataset_name, str) or not self.dataset_name.strip():
            raise ValueError("dataset_name must be a nonempty string.")
        _validate_sha256(self.dataset_content_hash, "dataset_content_hash")
        _validate_sha256(self.original_row_order_hash, "original_row_order_hash")
        object.__setattr__(self, "alpha", _canonical_alpha(self.alpha))
        object.__setattr__(self, "split_seed", _nonnegative_int(self.split_seed, "split_seed"))

        methods = tuple(_enum_value(MethodId, value, "method") for value in self.methods)
        if not methods or len(methods) != len(set(methods)):
            raise ValueError("methods must be nonempty and contain no duplicate labels.")
        object.__setattr__(self, "methods", methods)

        pool = _normalize_row_ids(self.fit_pool_row_ids, "fit_pool_row_ids")
        score = _normalize_row_ids(self.score_row_ids, "score_row_ids")
        test = _normalize_row_ids(self.test_row_ids, "test_row_ids")
        screen_train = _normalize_row_ids(
            self.screen_train_row_ids, "screen_train_row_ids"
        )
        screen_validation = _normalize_row_ids(
            self.screen_validation_row_ids, "screen_validation_row_ids"
        )
        if score != pool:
            raise ValueError(
                "OOB score rows must equal the full fit pool in exact row order."
            )
        pool_tokens = _row_token_set(pool)
        test_overlap = pool_tokens & _row_token_set(test)
        if test_overlap:
            raise ValueError("OOB fit-pool and test rows must be disjoint.")
        train_tokens = _row_token_set(screen_train)
        validation_tokens = _row_token_set(screen_validation)
        if train_tokens & validation_tokens:
            raise ValueError("Screen-train and screen-validation rows must be disjoint.")
        if train_tokens | validation_tokens != pool_tokens:
            raise ValueError(
                "Temporary screening rows must partition the full capped fit pool."
            )
        object.__setattr__(self, "fit_pool_row_ids", pool)
        object.__setattr__(self, "score_row_ids", score)
        object.__setattr__(self, "test_row_ids", test)
        object.__setattr__(self, "screen_train_row_ids", screen_train)
        object.__setattr__(self, "screen_validation_row_ids", screen_validation)

        cap_policy = _enum_value(RowCapPolicy, self.row_cap_policy, "row-cap policy")
        if protocol is ProtocolId.ALIGNED_TWO_STAGE_OOB_CAPPED_PILOT_V1:
            if cap_policy is not RowCapPolicy.DECLARED_CAP:
                raise ValueError("The capped OOB pilot requires a declared row cap.")
            row_cap = _positive_int(self.row_cap, "row_cap")
        else:
            if cap_policy is not RowCapPolicy.UNCAPPED:
                raise ValueError("The production OOB protocol requires uncapped rows.")
            if self.row_cap is not None:
                raise ValueError("The uncapped production OOB protocol requires row_cap=None.")
            row_cap = None
        object.__setattr__(self, "row_cap_policy", cap_policy)
        object.__setattr__(self, "row_cap", row_cap)

        center = _canonical_json_value(self.center_config, "center_config")
        preprocessor = _canonical_json_value(
            self.preprocessor_config, "preprocessor_config"
        )
        if canonical_config_hash(center) != self.center_config_hash:
            raise ValueError("center_config_hash does not match center_config.")
        if canonical_config_hash(preprocessor) != self.preprocessor_config_hash:
            raise ValueError("preprocessor_config_hash does not match preprocessor_config.")
        if self.preprocessor_fit_row_hash != hash_row_ids(pool):
            raise ValueError("preprocessor_fit_row_hash must identify the full fit pool.")
        object.__setattr__(self, "center_config", _freeze_json(center))
        object.__setattr__(self, "preprocessor_config", _freeze_json(preprocessor))
        for label in (
            "center_config_hash",
            "preprocessor_config_hash",
            "preprocessor_fit_row_hash",
            "aleatoric_learner_policy_hash",
        ):
            _validate_sha256(getattr(self, label), label)
        object.__setattr__(self, "b_ep", _positive_int(self.b_ep, "B_ep"))
        object.__setattr__(self, "b_al", _positive_int(self.b_al, "B_al"))

        for label in (
            "center_aggregation_policy",
            "bootstrap_aggregation_policy",
            "gamma_policy_id",
            "rank_policy_id",
            "rng_policy_id",
            "metric_policy_id",
            "split_algorithm_version",
            "code_version",
            "config_version",
        ):
            _validate_identifier(getattr(self, label), label)
        if self.center_aggregation_policy != "median":
            raise ValueError("Aligned OOB jobs require median center aggregation.")
        if self.bootstrap_aggregation_policy != ALIGNED_AGGREGATION_POLICY_ID:
            raise ValueError("Aligned OOB jobs require the aligned aggregation policy.")
        if self.rank_policy_id != EXACT_RANK_POLICY_ID:
            raise ValueError("Aligned OOB jobs require exact direct rank calibration.")
        if self.rng_policy_id != ALIGNED_RNG_POLICY_ID:
            raise ValueError("Aligned OOB jobs require named SeedSequence substreams.")
        if self.metric_policy_id != METRIC_POLICY_ID:
            raise ValueError("Aligned OOB jobs require strict paired regression metrics.")
        if self.strict_response_exclusion is not False or self.two_stage_oob is not True:
            raise ValueError(
                "This protocol must declare strict_response_exclusion=false and two_stage_oob=true."
            )

        object.__setattr__(
            self,
            "manifest_hash",
            "sha256:" + hashlib.sha256(_canonical_json_bytes(self.canonical_data())).hexdigest(),
        )

    @property
    def fit_pool_row_hash(self):
        return hash_row_ids(self.fit_pool_row_ids)

    @property
    def score_row_hash(self):
        return hash_row_ids(self.score_row_ids)

    @property
    def test_row_hash(self):
        return hash_row_ids(self.test_row_ids)

    def canonical_data(self):
        return {
            "schema_version": self.schema_version,
            "protocol": self.protocol.value,
            "result_family": self.result_family.value,
            "dataset_name": self.dataset_name,
            "dataset_content_hash": self.dataset_content_hash,
            "original_row_order_hash": self.original_row_order_hash,
            "methods": [method.value for method in self.methods],
            "alpha": self.alpha,
            "split_seed": self.split_seed,
            "row_ids": {
                "fit_pool": list(self.fit_pool_row_ids),
                "score": list(self.score_row_ids),
                "test": list(self.test_row_ids),
                "screen_train": list(self.screen_train_row_ids),
                "screen_validation": list(self.screen_validation_row_ids),
            },
            "row_hashes": {
                "fit_pool": self.fit_pool_row_hash,
                "score": self.score_row_hash,
                "test": self.test_row_hash,
                "screen_train": hash_row_ids(self.screen_train_row_ids),
                "screen_validation": hash_row_ids(self.screen_validation_row_ids),
            },
            "row_cap_policy": self.row_cap_policy.value,
            "row_cap": self.row_cap,
            "center_config": _thaw_json(self.center_config),
            "center_config_hash": self.center_config_hash,
            "preprocessor_config": _thaw_json(self.preprocessor_config),
            "preprocessor_config_hash": self.preprocessor_config_hash,
            "preprocessor_fit_row_hash": self.preprocessor_fit_row_hash,
            "B_ep": self.b_ep,
            "B_al": self.b_al,
            "center_aggregation_policy": self.center_aggregation_policy,
            "bootstrap_aggregation_policy": self.bootstrap_aggregation_policy,
            "gamma_policy_id": self.gamma_policy_id,
            "rank_policy_id": self.rank_policy_id,
            "rng_policy_id": self.rng_policy_id,
            "aleatoric_learner_policy_hash": self.aleatoric_learner_policy_hash,
            "metric_policy_id": self.metric_policy_id,
            "split_algorithm_version": self.split_algorithm_version,
            "code_version": self.code_version,
            "config_version": self.config_version,
            "strict_response_exclusion": self.strict_response_exclusion,
            "two_stage_oob": self.two_stage_oob,
            "claim_aligned": self.claim_aligned,
            "claim_exact_paper": self.claim_exact_paper,
        }

    def constructor_data(self):
        """Return constructor fields, useful for immutable test variations."""
        data = self.canonical_data()
        rows = data.pop("row_ids")
        data.pop("row_hashes")
        data["fit_pool_row_ids"] = tuple(rows["fit_pool"])
        data["score_row_ids"] = tuple(rows["score"])
        data["test_row_ids"] = tuple(rows["test"])
        data["screen_train_row_ids"] = tuple(rows["screen_train"])
        data["screen_validation_row_ids"] = tuple(rows["screen_validation"])
        data["b_ep"] = data.pop("B_ep")
        data["b_al"] = data.pop("B_al")
        return data

    def validate_fit_request(
        self,
        *,
        alpha,
        n_bootstraps,
        fit_pool_row_ids,
        test_row_ids,
        center_aggregation_policy,
        bootstrap_aggregation_policy,
    ):
        if _canonical_alpha(alpha) != self.alpha:
            raise ValueError("Bundle alpha does not match the OOB manifest.")
        if _positive_int(n_bootstraps, "B_ep") != self.b_ep:
            raise ValueError("Bundle B_ep does not match the OOB manifest.")
        for label, supplied, expected in (
            ("fit_pool", fit_pool_row_ids, self.fit_pool_row_ids),
            ("test", test_row_ids, self.test_row_ids),
        ):
            actual = _normalize_row_ids(supplied, f"{label}_row_ids")
            if actual != expected:
                raise ValueError(f"Bundle {label} rows do not match the OOB manifest.")
        if center_aggregation_policy != self.center_aggregation_policy:
            raise ValueError("Bundle center aggregation does not match the OOB manifest.")
        if bootstrap_aggregation_policy != self.bootstrap_aggregation_policy:
            raise ValueError("Bundle bootstrap aggregation does not match the OOB manifest.")
        return True

    def validate_bundle(self, bundle):
        required = (
            "protocol_mode",
            "alpha",
            "n_bootstraps",
            "fit_pool_row_ids",
            "test_row_ids",
            "row_id_hashes",
            "manifest_hash",
            "center_config_hash",
            "preprocessor_config_hash",
        )
        missing = [name for name in required if not hasattr(bundle, name)]
        if missing:
            raise ValueError(f"Shared OOB bundle lacks identity fields: {missing}.")
        if bundle.protocol_mode != "oob" or bundle.calibration_row_ids is not None:
            raise ValueError("OOB bundle must have no calibration split or fake calibration rows.")
        self.validate_fit_request(
            alpha=bundle.alpha,
            n_bootstraps=bundle.n_bootstraps,
            fit_pool_row_ids=bundle.fit_pool_row_ids,
            test_row_ids=bundle.test_row_ids,
            center_aggregation_policy=bundle.center_aggregation_policy,
            bootstrap_aggregation_policy=bundle.bootstrap_aggregation_policy,
        )
        expected = {
            "train": self.fit_pool_row_hash,
            "fit_pool": self.fit_pool_row_hash,
            "score": self.score_row_hash,
            "test": self.test_row_hash,
        }
        if dict(bundle.row_id_hashes) != expected:
            raise ValueError("OOB bundle row hashes do not match the manifest.")
        if bundle.manifest_hash != self.manifest_hash:
            raise ValueError("OOB bundle manifest hash does not match.")
        if bundle.center_config_hash != self.center_config_hash:
            raise ValueError("OOB bundle center config does not match.")
        if bundle.preprocessor_config_hash != self.preprocessor_config_hash:
            raise ValueError("OOB bundle preprocessor config does not match.")
        return True


@dataclass(frozen=True)
class TalentOobBenchmarkManifest:
    """Official-test TALENT row roles and seven-method job identity.

    This focused schema keeps TALENT's official train/validation/test roles,
    the temporary shared screen, and the empirical additive fit/calibration
    roles explicit.  It deliberately does not overload the older outer-split
    OOB manifest's row fields or alter that manifest's accepted protocols.
    """

    schema_version: str
    protocol: ProtocolId
    result_family: ResultFamily
    dataset_name: str
    inventory_hash: str
    dataset_inventory_record_hash: str
    dataset_content_hash: str
    source_file_hashes: Mapping[str, str]
    source_file_hashes_hash: str
    original_row_order_hash: str
    methods: tuple[MethodId, ...]
    alpha: str
    split_seed: int
    official_train_row_ids: tuple
    official_validation_row_ids: tuple
    fit_pool_row_ids: tuple
    score_row_ids: tuple
    screen_train_row_ids: tuple
    screen_validation_row_ids: tuple
    additive_fit_row_ids: tuple
    additive_calibration_row_ids: tuple
    test_row_ids: tuple
    preprocessing_discovery_row_ids: tuple
    numeric_imputation_fit_row_ids: tuple
    row_cap_policy: RowCapPolicy
    row_cap: int | None
    center_config: Mapping[str, Any]
    center_config_hash: str
    preprocessor_config: Mapping[str, Any]
    preprocessor_config_hash: str
    preprocessing_discovery_row_hash: str
    b_ep: int
    b_al: int
    center_aggregation_policy: str
    bootstrap_aggregation_policy: str
    gamma_policy_id: str
    rank_policy_id: str
    rng_policy_id: str
    rng_substreams: Mapping[str, int]
    aleatoric_learner_policy_hash: str
    aleatoric_learner_policy: Mapping[str, Any]
    scientific_protocol_config: Mapping[str, Any]
    scientific_protocol_config_hash: str
    metric_policy_id: str
    split_algorithm_version: str
    code_version: str
    config_version: str
    artifact_schema_id: str
    artifact_generation_id: str
    code_bundle_hash: str
    strict_response_exclusion: bool
    two_stage_oob: bool
    additive_screening_reuses_calibration_labels: bool
    additive_strict_conformal_theorem_claim: bool
    claim_aligned: bool = True
    claim_exact_paper: bool = False
    manifest_hash: str = field(init=False)

    def __post_init__(self):
        if self.schema_version != "talent_oob_benchmark_manifest_v1":
            raise ValueError(
                "schema_version must be 'talent_oob_benchmark_manifest_v1'."
            )
        protocol = _enum_value(ProtocolId, self.protocol, "protocol")
        talent_protocols = {
            ProtocolId.ALIGNED_TALENT_OFFICIAL_TEST_TWO_STAGE_OOB_V1,
            ProtocolId.ALIGNED_TALENT_PCS_REPEATED_SPLIT_TWO_STAGE_OOB_V1,
            ProtocolId.ALIGNED_TALENT_OFFICIAL_SPLIT_SENSITIVITY_TWO_STAGE_OOB_V1,
        }
        if protocol not in talent_protocols:
            raise ValueError("TalentOobBenchmarkManifest requires a named TALENT protocol.")
        family = _enum_value(ResultFamily, self.result_family, "result family")
        if family is not ResultFamily.ALIGNED or not self.claim_aligned:
            raise ValueError("The TALENT protocol requires aligned family and claim_aligned=True.")
        if self.claim_exact_paper:
            raise ValueError("The TALENT protocol cannot claim exact paper parity.")
        object.__setattr__(self, "protocol", protocol)
        object.__setattr__(self, "result_family", family)

        if not isinstance(self.dataset_name, str) or not self.dataset_name.strip():
            raise ValueError("dataset_name must be a nonempty string.")
        _validate_sha256(self.inventory_hash, "inventory_hash")
        _validate_sha256(self.dataset_inventory_record_hash, "dataset_inventory_record_hash")
        _validate_sha256(self.dataset_content_hash, "dataset_content_hash")
        _validate_sha256(self.original_row_order_hash, "original_row_order_hash")
        source_hashes = _canonical_json_value(self.source_file_hashes, "source_file_hashes")
        if not source_hashes:
            raise ValueError("source_file_hashes must contain the source dataset files.")
        for name, value in source_hashes.items():
            if not name:
                raise ValueError("source_file_hashes keys must be nonempty file names.")
            _validate_sha256(value, f"source_file_hashes[{name!r}]")
        if canonical_config_hash(source_hashes) != self.source_file_hashes_hash:
            raise ValueError("source_file_hashes_hash does not match source_file_hashes.")
        _validate_sha256(self.source_file_hashes_hash, "source_file_hashes_hash")
        object.__setattr__(self, "source_file_hashes", _freeze_json(source_hashes))
        object.__setattr__(self, "alpha", _canonical_alpha(self.alpha))
        seed = _nonnegative_int(self.split_seed, "split_seed")
        if seed not in TALENT_SEEDS:
            raise ValueError("The frozen TALENT protocol requires seeds 777 through 786.")
        if (
            protocol
            is ProtocolId.ALIGNED_TALENT_OFFICIAL_SPLIT_SENSITIVITY_TWO_STAGE_OOB_V1
            and seed != 777
        ):
            raise ValueError("The official-split sensitivity is frozen to seed 777.")
        object.__setattr__(self, "split_seed", seed)

        methods = tuple(_enum_value(MethodId, value, "method") for value in self.methods)
        if methods != TALENT_METHODS:
            raise ValueError(
                "TALENT methods must contain the frozen seven labels in canonical order."
            )
        object.__setattr__(self, "methods", methods)

        row_fields = (
            "official_train_row_ids",
            "official_validation_row_ids",
            "fit_pool_row_ids",
            "score_row_ids",
            "screen_train_row_ids",
            "screen_validation_row_ids",
            "additive_fit_row_ids",
            "additive_calibration_row_ids",
            "test_row_ids",
            "preprocessing_discovery_row_ids",
            "numeric_imputation_fit_row_ids",
        )
        rows = {}
        for name in row_fields:
            value = _normalize_row_ids(getattr(self, name), name)
            rows[name] = value
            object.__setattr__(self, name, value)
        official_train = rows["official_train_row_ids"]
        official_pool = official_train + rows["official_validation_row_ids"]
        discovery = rows["preprocessing_discovery_row_ids"]
        fit_pool = rows["fit_pool_row_ids"]
        test_rows = rows["test_row_ids"]
        if rows["score_row_ids"] != fit_pool:
            raise ValueError("OOB score rows must equal the outer fit pool in exact order.")
        if _row_token_set(fit_pool) & _row_token_set(test_rows):
            raise ValueError("Outer fit and test rows must be disjoint.")
        if protocol is ProtocolId.ALIGNED_TALENT_PCS_REPEATED_SPLIT_TWO_STAGE_OOB_V1:
            expected_fit_pos, expected_test_pos = talent_main_outer_split_positions(
                len(discovery), seed
            )
            if fit_pool != tuple(discovery[index] for index in expected_fit_pos):
                raise ValueError("Main fit rows do not match direct sklearn 80/20 splitting.")
            if test_rows != tuple(discovery[index] for index in expected_test_pos):
                raise ValueError("Main test rows do not match direct sklearn 80/20 splitting.")
            if rows["numeric_imputation_fit_row_ids"] != fit_pool:
                raise ValueError("Main numeric means must be fitted on the outer 80% exactly.")
        else:
            if fit_pool != official_pool:
                raise ValueError(
                    "Official-split OOB fit rows must be train+validation in exact order."
                )
            official_test = discovery[len(official_pool):]
            if test_rows != official_test:
                raise ValueError("Official-split test rows must equal official test exactly.")
            if rows["numeric_imputation_fit_row_ids"] != official_train:
                raise ValueError("Official-split numeric means must use official train only.")
        screen_train = rows["screen_train_row_ids"]
        screen_validation = rows["screen_validation_row_ids"]
        if _row_token_set(screen_train) & _row_token_set(screen_validation):
            raise ValueError("Screen train and validation rows must be disjoint.")
        if _row_token_set(screen_train) | _row_token_set(screen_validation) != _row_token_set(fit_pool):
            raise ValueError("The screen 75/25 rows must partition the outer fit pool.")
        expected_validation = int(math.ceil(0.25 * len(fit_pool)))
        if len(screen_validation) != expected_validation or len(screen_train) != len(fit_pool) - expected_validation:
            raise ValueError("The deterministic screen partition must use the exact 75/25 row counts.")
        expected_train_pos, expected_validation_pos = talent_screen_split_positions(
            len(fit_pool), seed
        )
        expected_screen_train = tuple(fit_pool[index] for index in expected_train_pos)
        expected_screen_validation = tuple(
            fit_pool[index] for index in expected_validation_pos
        )
        if screen_train != expected_screen_train or screen_validation != expected_screen_validation:
            raise ValueError("Screen rows do not match the canonical seeded split membership/order.")
        if rows["additive_fit_row_ids"] != screen_train:
            raise ValueError("Empirical additive fit rows must equal screen-train rows exactly.")
        if rows["additive_calibration_row_ids"] != screen_validation:
            raise ValueError(
                "Empirical additive calibration rows must equal screen-validation rows exactly."
            )
        if discovery[:len(official_pool)] != official_pool:
            raise ValueError(
                "PCS category discovery rows must be official train+val+test in exact order."
            )
        if _row_token_set(fit_pool) | _row_token_set(test_rows) != _row_token_set(discovery):
            raise ValueError("Outer fit/test roles must partition every pooled source row.")

        cap_policy = _enum_value(RowCapPolicy, self.row_cap_policy, "row-cap policy")
        if cap_policy is not RowCapPolicy.UNCAPPED or self.row_cap is not None:
            raise ValueError("The TALENT protocol is uncapped and requires row_cap=None.")
        object.__setattr__(self, "row_cap_policy", cap_policy)

        center = _canonical_json_value(self.center_config, "center_config")
        preprocessor = _canonical_json_value(self.preprocessor_config, "preprocessor_config")
        aleatoric_policy = _canonical_json_value(
            self.aleatoric_learner_policy, "aleatoric_learner_policy"
        )
        scientific = _canonical_json_value(
            self.scientific_protocol_config, "scientific_protocol_config"
        )
        if canonical_config_hash(center) != self.center_config_hash:
            raise ValueError("center_config_hash does not match center_config.")
        if canonical_config_hash(preprocessor) != self.preprocessor_config_hash:
            raise ValueError("preprocessor_config_hash does not match preprocessor_config.")
        if canonical_config_hash(aleatoric_policy) != self.aleatoric_learner_policy_hash:
            raise ValueError("aleatoric learner policy hash mismatch.")
        if canonical_config_hash(scientific) != self.scientific_protocol_config_hash:
            raise ValueError("scientific protocol config hash mismatch.")
        if self.preprocessing_discovery_row_hash != hash_row_ids(discovery):
            raise ValueError(
                "preprocessing_discovery_row_hash must identify global feature discovery rows."
            )
        object.__setattr__(self, "center_config", _freeze_json(center))
        object.__setattr__(self, "preprocessor_config", _freeze_json(preprocessor))
        object.__setattr__(self, "aleatoric_learner_policy", _freeze_json(aleatoric_policy))
        object.__setattr__(self, "scientific_protocol_config", _freeze_json(scientific))
        for label in (
            "center_config_hash",
            "preprocessor_config_hash",
            "preprocessing_discovery_row_hash",
            "aleatoric_learner_policy_hash",
            "scientific_protocol_config_hash",
            "code_bundle_hash",
        ):
            _validate_sha256(getattr(self, label), label)
        object.__setattr__(self, "b_ep", _positive_int(self.b_ep, "B_ep"))
        object.__setattr__(self, "b_al", _positive_int(self.b_al, "B_al"))

        for label in (
            "center_aggregation_policy",
            "bootstrap_aggregation_policy",
            "gamma_policy_id",
            "rank_policy_id",
            "rng_policy_id",
            "metric_policy_id",
            "split_algorithm_version",
            "code_version",
            "config_version",
            "artifact_schema_id",
            "artifact_generation_id",
        ):
            _validate_identifier(getattr(self, label), label)
        if self.center_aggregation_policy != "median":
            raise ValueError("TALENT OOB jobs require median center aggregation.")
        if self.bootstrap_aggregation_policy != ALIGNED_AGGREGATION_POLICY_ID:
            raise ValueError("TALENT OOB jobs require the aligned aggregation policy.")
        if self.rank_policy_id != EXACT_RANK_POLICY_ID:
            raise ValueError("TALENT jobs require exact direct rank calibration.")
        if self.rng_policy_id != ALIGNED_RNG_POLICY_ID:
            raise ValueError("TALENT jobs require named SeedSequence substreams.")
        if self.metric_policy_id != METRIC_POLICY_ID:
            raise ValueError("TALENT jobs require strict paired regression metrics.")
        rng = _canonical_json_value(self.rng_substreams, "rng_substreams")
        expected_rng = talent_rng_substreams(seed)
        if rng != expected_rng:
            raise ValueError("rng_substreams do not match the deterministic named policy.")
        object.__setattr__(self, "rng_substreams", _freeze_json(rng))
        if self.strict_response_exclusion is not False or self.two_stage_oob is not True:
            raise ValueError(
                "The six OOB methods must declare two-stage approximate OOB and no strict response exclusion."
            )
        if self.additive_screening_reuses_calibration_labels is not True:
            raise ValueError("The empirical additive label-reuse claim must be explicit.")
        if self.additive_strict_conformal_theorem_claim is not False:
            raise ValueError("The empirical additive method may not claim an untouched theorem.")

        object.__setattr__(
            self,
            "manifest_hash",
            "sha256:" + hashlib.sha256(_canonical_json_bytes(self.canonical_data())).hexdigest(),
        )

    @property
    def fit_pool_row_hash(self):
        return hash_row_ids(self.fit_pool_row_ids)

    @property
    def score_row_hash(self):
        return hash_row_ids(self.score_row_ids)

    @property
    def test_row_hash(self):
        return hash_row_ids(self.test_row_ids)

    def canonical_data(self):
        row_names = (
            "official_train", "official_validation", "fit_pool", "score",
            "screen_train", "screen_validation", "additive_fit",
            "additive_calibration", "test", "preprocessing_discovery",
            "numeric_imputation_fit",
        )
        attributes = (
            self.official_train_row_ids, self.official_validation_row_ids,
            self.fit_pool_row_ids, self.score_row_ids, self.screen_train_row_ids,
            self.screen_validation_row_ids, self.additive_fit_row_ids,
            self.additive_calibration_row_ids, self.test_row_ids,
            self.preprocessing_discovery_row_ids,
            self.numeric_imputation_fit_row_ids,
        )
        row_ids = {name: list(values) for name, values in zip(row_names, attributes)}
        return {
            "schema_version": self.schema_version,
            "protocol": self.protocol.value,
            "result_family": self.result_family.value,
            "dataset_name": self.dataset_name,
            "inventory_hash": self.inventory_hash,
            "dataset_inventory_record_hash": self.dataset_inventory_record_hash,
            "dataset_content_hash": self.dataset_content_hash,
            "source_file_hashes": _thaw_json(self.source_file_hashes),
            "source_file_hashes_hash": self.source_file_hashes_hash,
            "original_row_order_hash": self.original_row_order_hash,
            "methods": [method.value for method in self.methods],
            "alpha": self.alpha,
            "split_seed": self.split_seed,
            "row_ids": row_ids,
            "row_hashes": {name: hash_row_ids(values) for name, values in zip(row_names, attributes)},
            "row_cap_policy": self.row_cap_policy.value,
            "row_cap": self.row_cap,
            "center_config": _thaw_json(self.center_config),
            "center_config_hash": self.center_config_hash,
            "preprocessor_config": _thaw_json(self.preprocessor_config),
            "preprocessor_config_hash": self.preprocessor_config_hash,
            "preprocessing_discovery_row_hash": self.preprocessing_discovery_row_hash,
            "B_ep": self.b_ep,
            "B_al": self.b_al,
            "center_aggregation_policy": self.center_aggregation_policy,
            "bootstrap_aggregation_policy": self.bootstrap_aggregation_policy,
            "gamma_policy_id": self.gamma_policy_id,
            "rank_policy_id": self.rank_policy_id,
            "rng_policy_id": self.rng_policy_id,
            "rng_substreams": _thaw_json(self.rng_substreams),
            "aleatoric_learner_policy_hash": self.aleatoric_learner_policy_hash,
            "aleatoric_learner_policy": _thaw_json(self.aleatoric_learner_policy),
            "scientific_protocol_config": _thaw_json(self.scientific_protocol_config),
            "scientific_protocol_config_hash": self.scientific_protocol_config_hash,
            "metric_policy_id": self.metric_policy_id,
            "split_algorithm_version": self.split_algorithm_version,
            "code_version": self.code_version,
            "config_version": self.config_version,
            "artifact_schema_id": self.artifact_schema_id,
            "artifact_generation_id": self.artifact_generation_id,
            "code_bundle_hash": self.code_bundle_hash,
            "strict_response_exclusion": self.strict_response_exclusion,
            "two_stage_oob": self.two_stage_oob,
            "additive_screening_reuses_calibration_labels": self.additive_screening_reuses_calibration_labels,
            "additive_strict_conformal_theorem_claim": self.additive_strict_conformal_theorem_claim,
            "claim_aligned": self.claim_aligned,
            "claim_exact_paper": self.claim_exact_paper,
        }

    def validate_fit_request(
        self, *, alpha, n_bootstraps, fit_pool_row_ids, test_row_ids,
        center_aggregation_policy, bootstrap_aggregation_policy,
    ):
        if _canonical_alpha(alpha) != self.alpha:
            raise ValueError("Bundle alpha does not match the TALENT manifest.")
        if _positive_int(n_bootstraps, "B_ep") != self.b_ep:
            raise ValueError("Bundle B_ep does not match the TALENT manifest.")
        if _normalize_row_ids(fit_pool_row_ids, "fit_pool_row_ids") != self.fit_pool_row_ids:
            raise ValueError("Bundle fit-pool rows do not match the TALENT manifest.")
        if _normalize_row_ids(test_row_ids, "test_row_ids") != self.test_row_ids:
            raise ValueError("Bundle test rows do not match the TALENT manifest.")
        if center_aggregation_policy != self.center_aggregation_policy:
            raise ValueError("Bundle center aggregation does not match.")
        if bootstrap_aggregation_policy != self.bootstrap_aggregation_policy:
            raise ValueError("Bundle bootstrap aggregation does not match.")
        return True

    def validate_bundle(self, bundle):
        if getattr(bundle, "protocol_mode", None) != "oob" or bundle.calibration_row_ids is not None:
            raise ValueError("The TALENT shared bundle must be full-pool OOB.")
        self.validate_fit_request(
            alpha=bundle.alpha,
            n_bootstraps=bundle.n_bootstraps,
            fit_pool_row_ids=bundle.fit_pool_row_ids,
            test_row_ids=bundle.test_row_ids,
            center_aggregation_policy=bundle.center_aggregation_policy,
            bootstrap_aggregation_policy=bundle.bootstrap_aggregation_policy,
        )
        expected = {
            "train": self.fit_pool_row_hash,
            "fit_pool": self.fit_pool_row_hash,
            "score": self.score_row_hash,
            "test": self.test_row_hash,
        }
        if dict(bundle.row_id_hashes) != expected:
            raise ValueError("OOB bundle row hashes do not match the TALENT manifest.")
        if bundle.manifest_hash != self.manifest_hash:
            raise ValueError("OOB bundle TALENT manifest hash does not match.")
        if bundle.center_config_hash != self.center_config_hash:
            raise ValueError("OOB bundle selected center config does not match.")
        if bundle.preprocessor_config_hash != self.preprocessor_config_hash:
            raise ValueError("OOB bundle preprocessing config does not match.")
        return True


@dataclass(frozen=True)
class FiniteRegressionMetricResult:
    protocol: ProtocolId
    method: MethodId
    dataset: str
    seed: int
    alpha: str
    manifest_hash: str
    test_row_hash: str
    n_test_expected: int
    n_test_evaluated: int
    response_range: float
    normalized_metric_status: NormalizedMetricStatus
    marginal_coverage: float
    mean_width: float
    median_width: float
    mean_width_scaled: float | None
    median_width_scaled: float | None
    two_sided_pinball_loss: float
    interval_score: float
    status: PolicyResultStatus = PolicyResultStatus.FINITE_PERFORMANCE

    def __post_init__(self):
        object.__setattr__(self, "protocol", _enum_value(ProtocolId, self.protocol, "protocol"))
        object.__setattr__(self, "method", _enum_value(MethodId, self.method, "method"))
        object.__setattr__(self, "alpha", _canonical_alpha(self.alpha))
        _validate_sha256(self.manifest_hash, "manifest_hash")
        _validate_sha256(self.test_row_hash, "test_row_hash")
        ResultKey(self.protocol, self.dataset, self.seed, self.method)
        if self.status is not PolicyResultStatus.FINITE_PERFORMANCE:
            raise ValueError("A finite regression metric record must have finite_performance status.")
        if self.n_test_expected <= 0 or self.n_test_evaluated <= 0:
            raise ValueError("Finite metric denominators must be positive.")
        numeric = {
            "response_range": self.response_range,
            "marginal_coverage": self.marginal_coverage,
            "mean_width": self.mean_width,
            "median_width": self.median_width,
            "two_sided_pinball_loss": self.two_sided_pinball_loss,
            "interval_score": self.interval_score,
        }
        bad = [name for name, value in numeric.items() if not math.isfinite(value)]
        if bad:
            raise ValueError(f"Finite metric records require finite values; invalid {bad}.")
        if not 0.0 <= self.marginal_coverage <= 1.0:
            raise ValueError("marginal_coverage must lie in [0, 1].")
        if self.response_range < 0 or self.mean_width < 0 or self.median_width < 0:
            raise ValueError("Response range and width metrics must be nonnegative.")
        if self.normalized_metric_status is NormalizedMetricStatus.DEFINED:
            if self.response_range <= 0:
                raise ValueError("Defined normalized metrics require a positive response range.")
            if self.mean_width_scaled is None or self.median_width_scaled is None:
                raise ValueError("Defined normalized metrics require both scaled widths.")
            if not all(
                math.isfinite(value)
                for value in (self.mean_width_scaled, self.median_width_scaled)
            ):
                raise ValueError("Defined normalized width metrics must be finite.")
        elif self.normalized_metric_status is NormalizedMetricStatus.UNDEFINED_ZERO_RESPONSE_RANGE:
            if self.response_range != 0 or self.mean_width_scaled is not None or self.median_width_scaled is not None:
                raise ValueError("Zero-range normalization must be typed undefined with null scaled widths.")
        else:
            raise ValueError("Unknown normalized metric status.")

    @property
    def result_key(self):
        return ResultKey(self.protocol, self.dataset, self.seed, self.method)

    @property
    def mean_width_scaled_by_test_response_range(self):
        return self.mean_width_scaled

    @property
    def median_width_scaled_by_test_response_range(self):
        return self.median_width_scaled


@dataclass(frozen=True)
class UnattainablePolicyResult:
    """Typed non-performance record, excluded from finite summaries."""

    protocol: ProtocolId
    method: MethodId
    dataset: str
    seed: int
    alpha: str
    test_row_hash: str
    manifest_hash: str
    reason: str
    status: PolicyResultStatus = PolicyResultStatus.UNATTAINABLE_LOW_ALPHA

    def __post_init__(self):
        object.__setattr__(self, "protocol", _enum_value(ProtocolId, self.protocol, "protocol"))
        object.__setattr__(self, "method", _enum_value(MethodId, self.method, "method"))
        object.__setattr__(self, "alpha", _canonical_alpha(self.alpha))
        _validate_sha256(self.test_row_hash, "test_row_hash")
        _validate_sha256(self.manifest_hash, "manifest_hash")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("An unattainable result requires a nonempty reason.")

    @property
    def result_key(self):
        return ResultKey(self.protocol, self.dataset, self.seed, self.method)


@dataclass(frozen=True)
class PointwiseWidthRatioResult:
    method: MethodId
    baseline_method: MethodId
    test_row_hash: str
    n_test: int
    zero_baseline_width_count: int
    status: WidthRatioStatus
    mean: float | None
    median: float | None
    std: float | None
    minimum: float | None
    maximum: float | None
    pointwise: np.ndarray = field(repr=False, compare=False)

    def __post_init__(self):
        object.__setattr__(self, "method", _enum_value(MethodId, self.method, "method"))
        object.__setattr__(
            self, "baseline_method", _enum_value(MethodId, self.baseline_method, "baseline method")
        )
        _validate_sha256(self.test_row_hash, "test_row_hash")
        if self.n_test <= 0 or self.zero_baseline_width_count < 0:
            raise ValueError("Width-ratio counts must be valid nonnegative counts.")
        pointwise = np.asarray(self.pointwise, dtype=float)
        if pointwise.ndim != 1 or len(pointwise) != self.n_test:
            raise ValueError("pointwise width ratios must match the full ordered test set.")
        pointwise = pointwise.copy()
        pointwise.setflags(write=False)
        object.__setattr__(self, "pointwise", pointwise)
        summary = (self.mean, self.median, self.std, self.minimum, self.maximum)
        if self.status is WidthRatioStatus.DEFINED:
            if self.zero_baseline_width_count != 0 or not np.isfinite(pointwise).all():
                raise ValueError("Defined width ratios require positive baseline widths and finite ratios.")
            if any(value is None or not math.isfinite(value) for value in summary):
                raise ValueError("Defined width ratios require all finite summary statistics.")
        elif self.status is WidthRatioStatus.UNDEFINED_ZERO_PCS_WIDTH:
            if self.zero_baseline_width_count <= 0:
                raise ValueError("Undefined width ratios require at least one zero PCS width.")
            if any(value is not None for value in summary) or not np.isnan(pointwise).all():
                raise ValueError("Undefined width ratios require null summaries and explicit NaN pointwise values.")
        else:
            raise ValueError("Unknown width-ratio status.")


def _metric_vector(values, label):
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a one-dimensional numeric vector.") from exc
    if arr.ndim != 1:
        raise ValueError(f"{label} must be one-dimensional; got shape {arr.shape}.")
    return arr


def _row_preview(row_ids, indices):
    return [row_ids[int(index)] for index in np.asarray(indices)[:20]]


def strict_paired_regression_metrics(
    y_test,
    intervals=None,
    *,
    lower=None,
    upper=None,
    test_row_ids,
    alpha,
    expected_test_row_hash,
    protocol,
    method,
    dataset,
    seed,
    manifest_hash,
):
    """Compute strict finite metrics on every declared test row.

    Two-sided pinball is
    ``0.5 * mean(rho_{alpha/2}(y-L) + rho_{1-alpha/2}(y-U))``, where
    ``rho_q(r) = q*r`` for ``r >= 0`` and ``(q-1)*r`` otherwise.

    The standard interval score is averaged rowwise:
    ``(U-L) + 2/alpha*(L-y)*1[y<L] + 2/alpha*(y-U)*1[y>U]``.
    Coverage is inclusive.  No row is filtered under any circumstance.
    """
    row_ids = _normalize_row_ids(test_row_ids, "test_row_ids")
    actual_row_hash = hash_row_ids(row_ids)
    _validate_sha256(expected_test_row_hash, "expected_test_row_hash")
    if actual_row_hash != expected_test_row_hash:
        raise ValueError(
            "test row hash mismatch: row membership or order differs from the manifest."
        )
    _validate_sha256(manifest_hash, "manifest_hash")
    protocol = _enum_value(ProtocolId, protocol, "protocol")
    method = _enum_value(MethodId, method, "method")
    alpha_string = _canonical_alpha(alpha)
    alpha_value = float(Decimal(alpha_string))
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("dataset must be a nonempty string.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an explicit integer.")

    y = _metric_vector(y_test, "y_test")
    if intervals is not None:
        if lower is not None or upper is not None:
            raise ValueError("Supply either intervals or separate lower/upper bounds, not both.")
        try:
            bounds = np.asarray(intervals, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("intervals must be a numeric array with shape (n_test, 2).") from exc
        if bounds.ndim != 2 or bounds.shape[1] != 2:
            raise ValueError(f"intervals must have shape (n_test, 2); got {bounds.shape}.")
        lower_arr, upper_arr = bounds[:, 0], bounds[:, 1]
    else:
        if lower is None or upper is None:
            raise ValueError("Both lower and upper bounds are required when intervals is omitted.")
        lower_arr = _metric_vector(lower, "lower")
        upper_arr = _metric_vector(upper, "upper")

    n_expected = len(row_ids)
    lengths = {
        "test_row_ids": n_expected,
        "y_test": len(y),
        "lower": len(lower_arr),
        "upper": len(upper_arr),
    }
    if len(set(lengths.values())) != 1:
        raise ValueError(
            f"Strict metric length mismatch {lengths}; no reduced denominator is permitted."
        )

    for label, values in (("responses", y), ("lower bounds", lower_arr), ("upper bounds", upper_arr)):
        bad = np.flatnonzero(~np.isfinite(values))
        if bad.size:
            raise ValueError(
                f"Nonfinite {label} at test row IDs {_row_preview(row_ids, bad)}; "
                "the entire dataset-seed result fails and no rows are filtered."
            )
    crossed = np.flatnonzero(upper_arr < lower_arr)
    if crossed.size:
        raise ValueError(
            f"Crossed intervals (upper < lower) at test row IDs "
            f"{_row_preview(row_ids, crossed)}; the entire result fails."
        )
    widths = upper_arr - lower_arr
    bad_width = np.flatnonzero(~np.isfinite(widths))
    if bad_width.size:
        raise ValueError(
            f"Nonfinite widths at test row IDs {_row_preview(row_ids, bad_width)}; "
            "the entire result fails."
        )

    covered = (lower_arr <= y) & (y <= upper_arr)
    response_range = float(np.max(y) - np.min(y))
    if not math.isfinite(response_range):
        extrema = np.flatnonzero((y == np.min(y)) | (y == np.max(y)))
        raise ValueError(
            f"Nonfinite test-response range from finite extreme rows "
            f"{_row_preview(row_ids, extrema)}; the entire result fails."
        )
    mean_width = float(np.mean(widths))
    median_width = float(np.median(widths))
    if response_range == 0.0:
        normalized_status = NormalizedMetricStatus.UNDEFINED_ZERO_RESPONSE_RANGE
        mean_scaled = None
        median_scaled = None
    else:
        normalized_status = NormalizedMetricStatus.DEFINED
        mean_scaled = mean_width / response_range
        median_scaled = median_width / response_range

    q_lower = alpha_value / 2.0
    q_upper = 1.0 - q_lower
    lower_residual = y - lower_arr
    upper_residual = y - upper_arr
    lower_pinball = np.where(
        lower_residual >= 0,
        q_lower * lower_residual,
        (q_lower - 1.0) * lower_residual,
    )
    upper_pinball = np.where(
        upper_residual >= 0,
        q_upper * upper_residual,
        (q_upper - 1.0) * upper_residual,
    )
    pinball = float(0.5 * np.mean(lower_pinball + upper_pinball))
    interval_scores = (
        widths
        + (2.0 / alpha_value) * (lower_arr - y) * (y < lower_arr)
        + (2.0 / alpha_value) * (y - upper_arr) * (y > upper_arr)
    )
    derived = {
        "two-sided pinball loss": pinball,
        "interval score": float(np.mean(interval_scores)),
    }
    bad_derived = [name for name, value in derived.items() if not math.isfinite(value)]
    if bad_derived:
        raise ValueError(
            f"Nonfinite derived metrics {bad_derived}; the entire result fails and no rows are filtered."
        )

    return FiniteRegressionMetricResult(
        protocol=protocol,
        method=method,
        dataset=dataset,
        seed=int(seed),
        alpha=alpha_string,
        manifest_hash=manifest_hash,
        test_row_hash=actual_row_hash,
        n_test_expected=n_expected,
        n_test_evaluated=n_expected,
        response_range=response_range,
        normalized_metric_status=normalized_status,
        marginal_coverage=float(np.mean(covered)),
        mean_width=mean_width,
        median_width=median_width,
        mean_width_scaled=mean_scaled,
        median_width_scaled=median_scaled,
        two_sided_pinball_loss=pinball,
        interval_score=derived["interval score"],
    )


def strict_talent_regression_metrics(
    y_test,
    intervals,
    center,
    *,
    test_row_ids,
    alpha,
    expected_test_row_hash,
    protocol,
    method,
    dataset,
    seed,
    manifest_hash,
):
    """Return the strict paired record plus width SD and center RMSE.

    The appropriate center is supplied explicitly so callers cannot silently
    use the OOB ensemble center for the empirical single-fit additive method.
    """
    base = strict_paired_regression_metrics(
        y_test,
        intervals,
        test_row_ids=test_row_ids,
        alpha=alpha,
        expected_test_row_hash=expected_test_row_hash,
        protocol=protocol,
        method=method,
        dataset=dataset,
        seed=seed,
        manifest_hash=manifest_hash,
    )
    y = _metric_vector(y_test, "y_test")
    bounds = np.asarray(intervals, dtype=float)
    center_values = _metric_vector(center, "center")
    if len(center_values) != len(y):
        raise ValueError("Strict center RMSE requires one finite center per ordered test row.")
    bad = np.flatnonzero(~np.isfinite(center_values))
    if bad.size:
        rows = _normalize_row_ids(test_row_ids, "test_row_ids")
        raise ValueError(
            f"Nonfinite centers at test row IDs {_row_preview(rows, bad)}; no rows are filtered."
        )
    with np.errstate(over="ignore", invalid="ignore"):
        derived = {
            "std_width": float(np.std(bounds[:, 1] - bounds[:, 0])),
            "rmse": float(np.sqrt(np.mean(np.square(y - center_values)))),
        }
    bad_derived = [name for name, value in derived.items() if not math.isfinite(value)]
    if bad_derived:
        raise ValueError(
            f"Nonfinite derived TALENT metrics {bad_derived}; the entire result fails "
            "and no rows are filtered."
        )
    return base, derived


def strict_pointwise_width_ratios(
    intervals_by_method: Mapping[MethodId | str, Any],
    *,
    test_row_ids,
    expected_test_row_hash,
    baseline_method=MethodId.PCS_UQ_OOB,
    expected_methods=None,
):
    """Compute ordered pointwise width ratios before any aggregation.

    Every interval is validated as finite, equal-length, and uncrossed.  If
    any PCS baseline width is zero, all ratios for the paired job are typed
    undefined; rows are neither removed nor epsilon-regularized.
    """
    rows = _normalize_row_ids(test_row_ids, "test_row_ids")
    actual_hash = hash_row_ids(rows)
    _validate_sha256(expected_test_row_hash, "expected_test_row_hash")
    if actual_hash != expected_test_row_hash:
        raise ValueError("test row hash mismatch for pointwise width ratios.")
    baseline_method = _enum_value(MethodId, baseline_method, "baseline method")
    normalized = {}
    for method, values in intervals_by_method.items():
        method = _enum_value(MethodId, method, "method")
        if method in normalized:
            raise ValueError(f"Duplicate interval method {method.value}.")
        try:
            bounds = np.asarray(values, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Intervals for {method.value} must be numeric.") from exc
        if bounds.shape != (len(rows), 2):
            raise ValueError(
                f"Intervals for {method.value} must have shape ({len(rows)}, 2); got {bounds.shape}."
            )
        bad = np.argwhere(~np.isfinite(bounds))
        if bad.size:
            raise ValueError(f"Nonfinite intervals for {method.value}; no rows are filtered.")
        crossed = np.flatnonzero(bounds[:, 1] < bounds[:, 0])
        if crossed.size:
            raise ValueError(
                f"Crossed intervals for {method.value} at row IDs {_row_preview(rows, crossed)}."
            )
        normalized[method] = bounds
    if expected_methods is not None:
        expected = tuple(_enum_value(MethodId, method, "expected method") for method in expected_methods)
        if set(normalized) != set(expected) or len(normalized) != len(expected):
            raise ValueError("Pointwise width-ratio method set does not match the declared methods.")
    if baseline_method not in normalized:
        raise ValueError("PCS-UQ baseline intervals are required for width ratios.")
    widths = {method: bounds[:, 1] - bounds[:, 0] for method, bounds in normalized.items()}
    baseline_width = widths[baseline_method]
    zero_count = int(np.count_nonzero(baseline_width == 0.0))
    results = {}
    for method, method_width in widths.items():
        if zero_count:
            results[method] = PointwiseWidthRatioResult(
                method=method,
                baseline_method=baseline_method,
                test_row_hash=actual_hash,
                n_test=len(rows),
                zero_baseline_width_count=zero_count,
                status=WidthRatioStatus.UNDEFINED_ZERO_PCS_WIDTH,
                mean=None,
                median=None,
                std=None,
                minimum=None,
                maximum=None,
                pointwise=np.full(len(rows), np.nan),
            )
            continue
        ratio = method_width / baseline_width
        results[method] = PointwiseWidthRatioResult(
            method=method,
            baseline_method=baseline_method,
            test_row_hash=actual_hash,
            n_test=len(rows),
            zero_baseline_width_count=0,
            status=WidthRatioStatus.DEFINED,
            mean=float(np.mean(ratio)),
            median=float(np.median(ratio)),
            std=float(np.std(ratio)),
            minimum=float(np.min(ratio)),
            maximum=float(np.max(ratio)),
            pointwise=ratio,
        )
    return results


def validate_paired_metric_records(
    records: Iterable[FiniteRegressionMetricResult], *, expected_methods=None
):
    """Assert that finite method records form one strictly paired job."""
    records = tuple(records)
    if not records:
        raise ValueError("At least one finite metric record is required.")
    for record in records:
        if not isinstance(record, FiniteRegressionMetricResult):
            raise TypeError(
                "Paired finite summaries accept only FiniteRegressionMetricResult; "
                "typed unattainable results must be recorded separately."
            )
        if record.n_test_expected != record.n_test_evaluated:
            raise ValueError(
                f"Method {record.method.value} evaluated {record.n_test_evaluated} of "
                f"{record.n_test_expected} expected test rows."
            )

    keys = [record.result_key for record in records]
    if len(set(keys)) != len(keys):
        raise ValueError("A duplicate method/result key was found in the paired records.")
    methods = [record.method for record in records]
    if len(set(methods)) != len(methods):
        raise ValueError("A duplicate method label was found in the paired records.")

    first = records[0]
    comparisons = (
        ("test_row_hash", first.test_row_hash),
        ("n_test_expected", first.n_test_expected),
        ("n_test_evaluated", first.n_test_evaluated),
        ("dataset", first.dataset),
        ("seed", first.seed),
        ("protocol", first.protocol),
        ("alpha", first.alpha),
        ("manifest_hash", first.manifest_hash),
        ("response_range denominator", first.response_range),
        ("normalized metric status", first.normalized_metric_status),
    )
    attribute_names = {
        "response_range denominator": "response_range",
        "normalized metric status": "normalized_metric_status",
    }
    for record in records[1:]:
        for label, expected in comparisons:
            actual = getattr(record, attribute_names.get(label, label))
            if actual != expected:
                raise ValueError(
                    f"Paired record {label} mismatch for method {record.method.value}: "
                    f"{actual!r} != {expected!r}."
                )

    if expected_methods is not None:
        expected = tuple(
            _enum_value(MethodId, method, "expected method") for method in expected_methods
        )
        if len(set(expected)) != len(expected):
            raise ValueError("expected_methods contains a duplicate method.")
        if set(methods) != set(expected):
            missing = sorted(method.value for method in set(expected) - set(methods))
            extra = sorted(method.value for method in set(methods) - set(expected))
            raise ValueError(
                f"Paired method set mismatch; missing={missing}, extra={extra}."
            )
    return records


__all__ = [
    "ALIGNED_AGGREGATION_POLICY_ID",
    "ALIGNED_RNG_POLICY_ID",
    "EXACT_RANK_POLICY_ID",
    "MANIFEST_SCHEMA_VERSION",
    "METRIC_POLICY_ID",
    "BenchmarkManifest",
    "OobBenchmarkManifest",
    "TalentOobBenchmarkManifest",
    "FiniteRegressionMetricResult",
    "MethodId",
    "NormalizedMetricStatus",
    "PolicyResultStatus",
    "ProtocolId",
    "PointwiseWidthRatioResult",
    "ResultFamily",
    "ResultKey",
    "RowCapPolicy",
    "UnattainablePolicyResult",
    "WidthRatioStatus",
    "TALENT_METHODS",
    "TALENT_RNG_ROLES",
    "TALENT_SEEDS",
    "canonical_config_hash",
    "hash_row_ids",
    "named_rng_substream_seed",
    "strict_paired_regression_metrics",
    "strict_pointwise_width_ratios",
    "strict_talent_regression_metrics",
    "talent_rng_substreams",
    "talent_screen_split_positions",
    "validate_paired_metric_records",
]
