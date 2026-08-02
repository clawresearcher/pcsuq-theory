from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.text import Annotation
import numpy as np
import pandas as pd
import pytest


AREA = Path(__file__).resolve().parent
ROOT = AREA.parents[1]
sys.path.insert(0, str(AREA))
import plot_width_ratios as pwr  # noqa: E402


def write(path: Path, rows: list[dict[str, object]]) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_loader_aliases_width_preference_and_failures(tmp_path: Path) -> None:
    valid = [
        {"dataset": "d", "seed": 1, "method": "pcs_uq_oob",
         "paper_scaled_width": 1.0, "mean_width_scaled": 100.0},
        {"dataset": "d", "seed": 1, "method": "pcs_uq_plus_oob",
         "paper_scaled_width": 2.0, "mean_width_scaled": 200.0},
    ]
    rows = pwr.load_rows(write(tmp_path / "valid.csv", valid),
                         (pwr.PCS, "pcs_plus_oob"))
    assert rows.width.tolist() == [2.0, 1.0]
    assert set(rows.method) == {pwr.PCS, "pcs_plus_oob"}

    duplicate = valid + [
        {"dataset": "d", "seed": 1, "method": "pcs_plus_oob",
         "paper_scaled_width": 3.0}
    ]
    with pytest.raises(pwr.InputError, match="duplicate"):
        pwr.load_rows(write(tmp_path / "duplicate.csv", duplicate),
                      (pwr.PCS, "pcs_plus_oob"))
    unknown = [dict(valid[0], method="mystery")]
    with pytest.raises(pwr.InputError, match="unknown methods"):
        pwr.load_rows(write(tmp_path / "unknown.csv", unknown), (pwr.PCS,))
    invalid = [dict(valid[0], paper_scaled_width=0.0)]
    with pytest.raises(pwr.InputError, match="positive and finite"):
        pwr.load_rows(write(tmp_path / "invalid.csv", invalid), (pwr.PCS,))


def test_split_protocol_is_explicit_and_keys_are_exact(tmp_path: Path) -> None:
    keys = [("a", 777), ("a", 778), ("b", 777), ("b", 778)]
    main = write(tmp_path / "main.csv", [
        {"dataset": dataset, "seed": seed, "mean_width_scaled": 1.0}
        for dataset, seed in keys
    ])
    alt = write(tmp_path / "alt.csv", [
        {"dataset": dataset, "seed": seed, "method": "conformal-additive",
         "marginal_mean_width_scaled": 2.0}
        for dataset, seed in keys
    ])
    main_rows = pwr.load_split(main)
    alt_rows = pwr.load_split(alt, "alt-75-25")
    assert main_rows.width.eq(1).all() and alt_rows.width.eq(2).all()
    with pytest.raises(pwr.InputError, match="main-split columns"):
        pwr.load_split(alt)
    pwr.validate_grid(main_rows, 2, 2)

    oob = main_rows.assign(method=pwr.PCS)
    combined = pwr.combine_aligned(oob, main_rows)
    pwr.validate_paired(combined)
    with pytest.raises(pwr.InputError, match="keys differ"):
        pwr.combine_aligned(oob, main_rows.iloc[:-1])


def test_estimands_are_dataset_unweighted_and_points_match_between_panes() -> None:
    rows = pd.DataFrame([
        {"dataset": "small", "seed": 1, "method": pwr.PCS, "width": 1.0},
        {"dataset": "small", "seed": 1, "method": "additive_oob", "width": 2.0},
        {"dataset": "large", "seed": 1, "method": pwr.PCS, "width": 10.0},
        {"dataset": "large", "seed": 1, "method": "additive_oob", "width": 10.0},
    ])
    ratios, bars = pwr.summarize(rows, "fixture")
    additive = bars.set_index("method").loc["additive_oob"]
    assert additive.ratio_of_macro_means == pytest.approx(12 / 11)
    assert additive.mean_of_dataset_ratios == pytest.approx(1.5)
    pcs = bars.set_index("method").loc[pwr.PCS]
    assert pcs.ratio_of_macro_means == pcs.mean_of_dataset_ratios == 1.0

    figure = pwr.draw(ratios, bars)
    left, right = figure.axes
    assert left.get_ylim() == right.get_ylim() == (0.0, 1.5)
    for left_points, right_points in zip(left.collections, right.collections):
        np.testing.assert_array_equal(left_points.get_offsets(), right_points.get_offsets())
    assert any(text.arrow_patch is not None for text in left.texts
               if isinstance(text, Annotation))
    plt.close(figure)


def _compare_to_old(new_ratios: pd.DataFrame, new_bars: pd.DataFrame,
                    old_path: Path, methods: set[str]) -> None:
    old = pd.read_csv(old_path)
    old["method"] = old.method.replace({"empirical_additive": pwr.SPLIT})
    old_points = old.loc[
        old.row_type.eq("point") & old.pane.eq("ratio_of_macro_means")
        & old.method.isin(methods), ["method", "dataset", "value"]
    ].sort_values(["method", "dataset"])
    points = new_ratios.loc[new_ratios.method.isin(methods),
                            ["method", "dataset", "dataset_ratio"]].sort_values(
                                ["method", "dataset"])
    assert old_points[["method", "dataset"]].reset_index(drop=True).equals(
        points[["method", "dataset"]].reset_index(drop=True)
    )
    np.testing.assert_allclose(old_points.value, points.dataset_ratio, rtol=0, atol=1e-14)
    for pane in pwr.PANES:
        old_bar = old.loc[old.row_type.eq("bar") & old.pane.eq(pane)
                          & old.method.isin(methods), ["method", "value"]].sort_values("method")
        bars = new_bars.loc[new_bars.method.isin(methods), ["method", pane]].sort_values("method")
        np.testing.assert_allclose(old_bar.value, bars[pane], rtol=0, atol=1e-14)


def test_real_artifacts_preserve_all_unchanged_values() -> None:
    paths = pwr.defaults()
    oob = pwr.load_rows(paths["oob"], pwr.OOB_METHODS)
    split = pwr.load_split(paths["split"])
    pwr.validate_grid(oob, 17, 10)
    pwr.validate_grid(split, 17, 10)
    aligned_all = pwr.combine_aligned(oob, split)
    assert "data_computer" in set(aligned_all.dataset)
    aligned_ratios, aligned_bars = pwr.summarize(pwr.omit_clear_a(aligned_all), "aligned-17")

    talent_all = pwr.load_rows(paths["talent"], pwr.TALENT_METHODS)
    assert "clear_aleatoric_oob" in set(talent_all.method)
    assert {"mv", "Brazilian_houses_reproduced", "BNG(mv)"}.issubset(set(talent_all.dataset))
    talent = talent_all.loc[~talent_all.dataset.isin(pwr.TALENT_EXCLUSIONS)]
    talent_ratios, talent_bars = pwr.summarize(pwr.omit_clear_a(talent), "talent")
    assert talent_ratios.dataset.nunique() == 97

    old_dir = AREA / "snapshots/alternate-75-25"
    unchanged_aligned = set(pwr.OOB_METHODS) - {"clear_aleatoric_oob"}
    _compare_to_old(aligned_ratios, aligned_bars,
                    old_dir / "width_ratio_plot_values_17.csv", unchanged_aligned)
    _compare_to_old(talent_ratios, talent_bars,
                    old_dir / "width_ratio_plot_values_talent.csv",
                    set(pwr.ORDER) - {"clear_aleatoric_oob"})


def test_run_writes_compact_outputs_without_path_or_time_provenance(tmp_path: Path) -> None:
    args = pwr.parser().parse_args(["--output-dir", str(tmp_path)])
    ratios, bars = pwr.run(args)
    assert len(ratios) == 684 and len(bars) == 12
    assert bars.loc[bars.method.eq(pwr.PCS), list(pwr.PANES)].eq(1).all(axis=None)
    expected = [
        "snapshots/width_ratio_dataset_ratios.csv", "snapshots/width_ratio_bars.csv",
        "snapshots/width_ratio_manifest.json", "figures/width_ratios_17.png",
        "figures/width_ratios_17.pdf", "figures/width_ratios_talent.png",
        "figures/width_ratios_talent.pdf",
    ]
    assert all((tmp_path / name).is_file() for name in expected)
    manifest_text = (tmp_path / "snapshots/width_ratio_manifest.json").read_text()
    manifest = json.loads(manifest_text)
    assert "/root/" not in manifest_text and "timestamp" not in manifest_text
    assert manifest["datasets"] == {"aligned-17": 17, "talent": 97}
    assert manifest["exclusions"]["talent"] == list(pwr.TALENT_EXCLUSIONS)
