"""Normalize external epistemic and aleatoric component arrays.

This module owns the compatibility contract that converts official-style
component dictionaries and arrays into canonical median/lower/upper vectors.
It deliberately contains no calibration or estimator policy.
"""

from __future__ import annotations

import numpy as np


_COMPONENT_ALIASES = {
    "median": {
        "median",
        "med",
        "mid",
        "center",
        "centre",
        "prediction",
        "pred",
        "q50",
        "quantile50",
        "quantile05",
        "predictionquant05",
    },
    "lower": {
        "lower",
        "lo",
        "left",
        "lowerbound",
        "lowerbounds",
        "qlo",
        "q025",
        "q05",
        "quantile025",
        "quantile05lower",
        "predictionquant0025",
        "predictionquant005",
    },
    "upper": {
        "upper",
        "hi",
        "right",
        "upperbound",
        "upperbounds",
        "qhi",
        "q975",
        "q95",
        "quantile975",
        "quantile95",
        "predictionquant0975",
        "predictionquant095",
    },
}


def _clean_component_key(key):
    return "".join(ch for ch in str(key).lower() if ch.isalnum())


def _component_vector(values, name):
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim == 2 and 1 in arr.shape:
        arr = arr.reshape(-1)
    elif arr.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional array.")
    return arr.astype(float, copy=False)


def _component_dict(median, lower, upper, label):
    out = {
        "median": _component_vector(median, f"{label}.median"),
        "lower": _component_vector(lower, f"{label}.lower"),
        "upper": _component_vector(upper, f"{label}.upper"),
    }
    n = len(out["median"])
    if len(out["lower"]) != n or len(out["upper"]) != n:
        raise ValueError(f"{label} component arrays must have the same length.")
    return out


def _lookup_component(mapping, target, label):
    cleaned = {_clean_component_key(key): value for key, value in mapping.items()}
    for alias in _COMPONENT_ALIASES[target]:
        if alias in cleaned:
            return cleaned[alias]
    raise ValueError(f"{label} component is missing a {target!r} array.")


def _normalize_component(component, label):
    if isinstance(component, dict):
        return _component_dict(
            _lookup_component(component, "median", label),
            _lookup_component(component, "lower", label),
            _lookup_component(component, "upper", label),
            label,
        )

    arr = np.asarray(component, dtype=float)
    if arr.ndim != 2:
        raise ValueError(
            f"{label} must be a dict with median/lower/upper or an (n, 3) "
            "array ordered as lower, median, upper."
        )
    if arr.shape[1] == 3:
        lower, median, upper = arr[:, 0], arr[:, 1], arr[:, 2]
    elif arr.shape[0] == 3:
        lower, median, upper = arr[0], arr[1], arr[2]
    else:
        raise ValueError(
            f"{label} array must have three component columns ordered as "
            "lower, median, upper."
        )
    return _component_dict(median, lower, upper, label)


def _minimum_preserve(left, right):
    """Return an existing ordered input object when elementwise min needs no edit."""
    if np.all(left <= right):
        return left
    if np.all(right <= left):
        return right
    return np.minimum(left, right)


def _maximum_preserve(left, right):
    """Return an existing ordered input object when elementwise max needs no edit."""
    if np.all(left >= right):
        return left
    if np.all(right >= left):
        return right
    return np.maximum(left, right)


def _ordered_component(component):
    """Return canonical bounds while preserving already ordered array objects."""
    median = component["median"]
    lower = _minimum_preserve(component["lower"], median)
    upper = _maximum_preserve(component["upper"], median)
    return median, lower, upper, {
        "median": median,
        "lower": lower,
        "upper": upper,
    }


def components_from_arrays(
    ep_median,
    ep_lower,
    ep_upper,
    al_median,
    al_lower,
    al_upper,
):
    """Build official-style external component dictionaries.

    The explicit argument order is median/lower/upper for each component. For
    raw official PCS interval arrays, pass columns ``[:, 1]``, ``[:, 0]``, and
    ``[:, 2]`` respectively.
    """

    return {
        "epistemic": _component_dict(ep_median, ep_lower, ep_upper, "epistemic"),
        "aleatoric": _component_dict(al_median, al_lower, al_upper, "aleatoric"),
    }


def _split_component_inputs(epistemic, aleatoric):
    if aleatoric is None and isinstance(epistemic, dict):
        cleaned = {_clean_component_key(key): value for key, value in epistemic.items()}
        if "epistemic" in cleaned and "aleatoric" in cleaned:
            return cleaned["epistemic"], cleaned["aleatoric"]
    if aleatoric is None:
        raise ValueError("aleatoric components must be provided.")
    return epistemic, aleatoric
