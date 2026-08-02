#!/usr/bin/env python3
"""Reconstruct the frozen Insurance CLEAR/PCS intervals without fitting models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEEDS = range(777, 787)
METHODS = ("clear_oob", "pcs_uq_oob")
ALPHA = 0.1
EXPECTED = {
    "clear_oob": {
        "coverage": 0.9067164179104478,
        "mean_width": 14464.00605504763,
        "two_sided_pinball": 537.921931490792,
        "interval_score": 21516.87724586094,
        "calibration_pinball": 546.1659112566584,
        "mean_left_radius": 4278.767812514881,
        "mean_right_radius": 10185.23824253275,
        "lower_tail_pinball": 200.9907152011998,
        "upper_tail_pinball": 874.853147780384,
        "gamma": 0.8550569746570585,
        "lambda": 1.5418952098668506,
        "effective_aleatoric_fraction": 0.5571068456875706,
    },
    "pcs_uq_oob": {
        "coverage": 0.9123134328358209,
        "mean_width": 9773.954606992064,
        "two_sided_pinball": 564.2653336107636,
        "interval_score": 22570.613344430544,
        "calibration_pinball": 587.327962259952,
        "mean_left_radius": 4126.685605875746,
        "mean_right_radius": 5647.269001116318,
        "lower_tail_pinball": 177.0708719401511,
        "upper_tail_pinball": 951.4597952813762,
    },
}


def pinball(y, prediction, quantile):
    residual = y - prediction
    return np.where(
        residual >= 0, quantile * residual, (quantile - 1) * residual
    )


def components(arrays, split):
    center = arrays["center_pool_oob" if split == "pool" else "center_test"]
    suffix = "pool_oob" if split == "pool" else "test"
    ep_left = center - arrays[f"epistemic_lower_{suffix}"]
    ep_right = arrays[f"epistemic_upper_{suffix}"] - center
    al_median = arrays[f"aleatoric_{'pool' if split == 'pool' else 'test'}_median"]
    al_left = al_median - arrays[f"aleatoric_{'pool' if split == 'pool' else 'test'}_lower"]
    al_right = arrays[f"aleatoric_{'pool' if split == 'pool' else 'test'}_upper"] - al_median
    return center, ep_left, ep_right, al_left, al_right


def bounds(arrays, method, split):
    center, ep_left, ep_right, al_left, al_right = components(arrays, split)
    gamma = float(arrays[f"param_{method}_gamma"])
    lam = float(arrays[f"param_{method}_lambda"])
    if method == "clear_oob":
        left = gamma * (al_left + lam * ep_left)
        right = gamma * (al_right + lam * ep_right)
    else:
        left, right = gamma * ep_left, gamma * ep_right
    return np.column_stack([center - left, center + right]), left, right


def metric_row(seed, method, arrays, y_pool, selected_aleatoric):
    test_bounds, left, right = bounds(arrays, method, "test")
    stored = arrays[f"interval_{method}"]
    interval_difference = float(np.max(np.abs(test_bounds - stored)))
    assert interval_difference == 0.0
    y_test = arrays["y_test"]
    lower_loss = pinball(y_test, stored[:, 0], ALPHA / 2)
    upper_loss = pinball(y_test, stored[:, 1], 1 - ALPHA / 2)
    pool_bounds, _, _ = bounds(arrays, method, "pool")
    calibration_loss = (
        pinball(y_pool, pool_bounds[:, 0], ALPHA / 2)
        + pinball(y_pool, pool_bounds[:, 1], 1 - ALPHA / 2)
    ) / 2
    width = stored[:, 1] - stored[:, 0]
    interval_score = (
        width
        + 2 / ALPHA * (stored[:, 0] - y_test) * (y_test < stored[:, 0])
        + 2 / ALPHA * (y_test - stored[:, 1]) * (y_test > stored[:, 1])
    )
    aleatoric_fraction = np.nan
    if method == "clear_oob":
        _, _, _, al_left, al_right = components(arrays, "test")
        gamma = float(arrays[f"param_{method}_gamma"])
        aleatoric_fraction = float(np.mean(gamma * (al_left + al_right)) / np.mean(width))
    return {
        "seed": seed,
        "method": method,
        "coverage": np.mean((stored[:, 0] <= y_test) & (y_test <= stored[:, 1])),
        "mean_width": np.mean(width),
        "two_sided_pinball": np.mean(lower_loss + upper_loss) / 2,
        "interval_score": np.mean(interval_score),
        "calibration_pinball": np.mean(calibration_loss),
        "mean_left_radius": np.mean(left),
        "mean_right_radius": np.mean(right),
        "lower_tail_pinball": np.mean(lower_loss),
        "upper_tail_pinball": np.mean(upper_loss),
        "gamma": float(arrays[f"param_{method}_gamma"]),
        "lambda": float(arrays[f"param_{method}_lambda"]),
        "effective_aleatoric_fraction": aleatoric_fraction,
        "selected_aleatoric": selected_aleatoric,
        "interval_reconstruction_max_abs_diff": interval_difference,
    }


def analyze(artifact_root, y_path):
    y = np.loadtxt(y_path, dtype=float).ravel()
    rows = []
    for seed in SEEDS:
        job = Path(artifact_root) / f"seed_{seed}"
        pool_ids, test_ids = train_test_split(
            np.arange(len(y)), test_size=0.2, random_state=seed, shuffle=True
        )
        audit = json.loads((job / "aligned_oob_audit.json").read_text())
        with np.load(job / "aligned_oob_arrays.npz", allow_pickle=False) as arrays:
            np.testing.assert_array_equal(test_ids, arrays["test_row_ids"])
            y_difference = float(np.max(np.abs(y[test_ids] - arrays["y_test"])))
            assert y_difference <= 2e-12
            for method in METHODS:
                row = metric_row(seed, method, arrays, y[pool_ids], audit["selected_aleatoric"])
                row["y_test_csv_max_abs_diff"] = y_difference
                rows.append(row)
    frame = pd.DataFrame(rows)
    means = frame.groupby("method").mean(numeric_only=True)
    for method, expected in EXPECTED.items():
        for metric, value in expected.items():
            np.testing.assert_allclose(means.loc[method, metric], value, rtol=0, atol=1e-6)
    pivot = frame.pivot(index="seed", columns="method")
    assert (pivot["calibration_pinball"]["clear_oob"] < pivot["calibration_pinball"]["pcs_uq_oob"]).all()
    assert (pivot["two_sided_pinball"]["clear_oob"] < pivot["two_sided_pinball"]["pcs_uq_oob"]).sum() == 8
    assert frame.loc[frame["method"].eq("clear_oob"), "selected_aleatoric"].value_counts().to_dict() == {"ExpectileGAM": 9, "QXGB": 1}
    assert np.isclose(pd.Series(y).skew(), 1.5158796580240383)
    return frame


def main(argv=None):
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("/root/pcsuq-artifacts/aligned-oob-17/extracted-e23e007a/jobs/data_insurance"),
    )
    parser.add_argument(
        "--y-path",
        type=Path,
        default=Path("/root/repos/PCS_UQ/experiments/data/regression/data_insurance/y.csv"),
    )
    parser.add_argument("--output", type=Path, default=here / "insurance_clear_metrics.csv")
    args = parser.parse_args(argv)
    frame = analyze(args.artifact_root, args.y_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    means = frame.groupby("method").mean(numeric_only=True)
    print(means[["coverage", "mean_width", "two_sided_pinball", "interval_score"]])
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
