"""Integrity and regeneration tests for the promoted figures."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from scripts import plot_average_lengths as average
from scripts import plot_width_ratios as widths

ROOT = Path(__file__).resolve().parents[1]


def test_average_length_projection_is_exact_and_complete():
    values = average.load_values(ROOT / "results/figures/average_lengths.csv")
    assert len(values) == 17 * 6
    assert values["dataset"].nunique() == 17
    assert values.groupby("dataset")["method"].nunique().eq(6).all()
    assert set(values.loc[values["method"].str.startswith("standard"), "source_role"]) == {
        "historical_pcsuq_repository_aggregate"
    }
    assert set(values.loc[values["method"].str.startswith("oob"), "n_seeds"]) == {10}


def test_width_ratio_projection_reconstructs_promoted_headlines():
    ratios, bars = widths.load_values(
        ROOT / "results/figures/width_ratio_dataset_ratios.csv",
        ROOT / "results/figures/width_ratio_bars.csv",
    )
    assert len(ratios) == 684 and len(bars) == 12
    aligned_split = bars.loc[
        bars["suite"].eq("aligned-17") & bars["method"].eq("additive_split")
    ].iloc[0]
    assert aligned_split["ratio_of_macro_means"] == pytest.approx(1.402291351396601)
    assert aligned_split["mean_of_dataset_ratios"] == pytest.approx(1.4338658327560687)
    talent_clear = bars.loc[
        bars["suite"].eq("talent") & bars["method"].eq("clear_oob")
    ].iloc[0]
    assert talent_clear["ratio_of_macro_means"] == pytest.approx(0.960852, abs=1e-6)
    talent = ratios.loc[ratios["suite"].eq("talent")]
    assert talent["dataset"].nunique() == 97
    assert talent.groupby("dataset")["method"].nunique().eq(6).all()
    assert talent.groupby("dataset")["n_seeds"].nunique().eq(1).all()


def test_source_hashes_fail_closed_after_mutation(tmp_path):
    average_copy = tmp_path / "average.csv"
    average_copy.write_bytes((ROOT / "results/figures/average_lengths.csv").read_bytes() + b"\n")
    with pytest.raises(average.SourceError, match="hash"):
        average.load_values(average_copy)

    ratios_copy = tmp_path / "ratios.csv"
    ratios_copy.write_bytes((ROOT / "results/figures/width_ratio_dataset_ratios.csv").read_bytes())
    frame = pd.read_csv(ratios_copy)
    frame.loc[0, "dataset_ratio"] += 0.01
    frame.to_csv(ratios_copy, index=False)
    with pytest.raises(widths.SourceError, match="hash"):
        widths.load_values(ratios_copy, ROOT / "results/figures/width_ratio_bars.csv")


def test_all_three_figures_render_from_tracked_inputs(tmp_path):
    average_values = average.load_values(ROOT / "results/figures/average_lengths.csv")
    figure = average.draw(average_values)
    average_output = tmp_path / "average.png"
    figure.savefig(average_output, dpi=80)
    plt.close(figure)

    ratios, bars = widths.load_values(
        ROOT / "results/figures/width_ratio_dataset_ratios.csv",
        ROOT / "results/figures/width_ratio_bars.csv",
    )
    outputs = [average_output]
    for suite in ("aligned-17", "talent"):
        figure = widths.draw(
            ratios.loc[ratios["suite"].eq(suite)],
            bars.loc[bars["suite"].eq(suite)],
        )
        output = tmp_path / f"{suite}.png"
        figure.savefig(output, dpi=80)
        plt.close(figure)
        outputs.append(output)
    for output in outputs:
        assert output.stat().st_size > 10_000
        image = plt.imread(output)
        assert np.isfinite(image).all() and image.shape[0] > 100 and image.shape[1] > 100
