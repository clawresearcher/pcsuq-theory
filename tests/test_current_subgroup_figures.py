from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts import plot_current_subgroups

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_current_paper_style_values_are_complete_and_paired() -> None:
    manifest = json.loads((ROOT / "results/subgroups/current_paper_style_manifest.json").read_text())
    values = pd.read_csv(ROOT / manifest["values"]["path"])

    assert len(values) == 7 * 2 * 4
    assert bool(values.groupby(["figure", "panel"])["method"].nunique().eq(4).all())
    assert set(values.method_label) == {"PCS-UQ", "PCS-studentized", "Additive OOB", "CLEAR"}
    assert values.n_seeds.eq(10).all()
    assert "subgroup response range" in manifest["width_denominator"]
    assert digest(ROOT / manifest["values"]["path"]) == manifest["values"]["sha256"]
    assert set(values[values.method.eq("OOB studentized")].method_label) == {"PCS-studentized"}

    jobs = plot_current_subgroups.load_current_jobs(ROOT / manifest["jobs"]["path"])
    ca_rows = jobs[
        jobs.dataset.eq("data_ca_housing")
        & jobs.seed.eq(777)
        & jobs.method.eq("OOB studentized")
    ]
    low_group = ca_rows.subgroup.iloc[0]
    source = ca_rows[ca_rows.subgroup.ne(low_group)]
    expected = source.width_sum.sum() / source.n_subgroup.sum() / (
        source.y_subgroup_max.max() - source.y_subgroup_min.min()
    )
    actual = values[
        values.figure.eq("S6")
        & values.panel.eq(2)
        & values.method.eq("OOB studentized")
    ]
    seed_rows = plot_current_subgroups.panelize(jobs)
    seed_actual = seed_rows[
        seed_rows.dataset.eq("data_ca_housing")
        & seed_rows.seed.eq(777)
        & seed_rows.panel.eq(2)
        & seed_rows.method.eq("OOB studentized")
    ].mean_width_subgroup_range_scaled.item()
    assert np.isclose(seed_actual, expected)
    assert len(actual) == 1

    for figure, spec in plot_current_subgroups.FIGURES.items():
        points = values[values.figure.eq(figure)]
        assert points.mean_width_scaled_mean.between(*spec["xlim"]).all()
        assert points.coverage_mean.between(*spec["ylim"]).all()

    for figure, entry in manifest["figures"].items():
        assert figure in plot_current_subgroups.FIGURES
        assert digest(ROOT / entry["path"]) == entry["sha256"]


def test_current_paper_style_renderer_is_deterministic(tmp_path: Path) -> None:
    values = tmp_path / "values.csv"
    figures = tmp_path / "figures"
    manifest_path = tmp_path / "manifest.json"
    del manifest_path  # Manifest writing is covered by the promoted CLI run.

    jobs = plot_current_subgroups.load_current_jobs(ROOT / "results/subgroups/current_oob_job_subgroups.csv")
    regenerated = plot_current_subgroups.aggregate_job_rows(plot_current_subgroups.panelize(jobs))
    regenerated.to_csv(values, index=False)
    assert digest(values) == json.loads(
        (ROOT / "results/subgroups/current_paper_style_manifest.json").read_text()
    )["values"]["sha256"]

    for figure, spec in plot_current_subgroups.FIGURES.items():
        output = figures / f"{spec['stem']}.png"
        plot_current_subgroups.draw_figure(regenerated, figure, output)
        promoted = ROOT / "figures/current-subgroups" / f"{spec['stem']}.png"
        assert digest(output) == digest(promoted)
