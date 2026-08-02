from __future__ import annotations

import hashlib
import json
from pathlib import Path

import fitz
import pandas as pd

from scripts import paper_s1_s7

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_paper_s1_s7_assets_and_values_match_manifest() -> None:
    manifest = json.loads((ROOT / "results/subgroups/paper_s1_s7_manifest.json").read_text())
    values = pd.read_csv(ROOT / manifest["values_path"])

    assert manifest["arxiv_id"] == "2505.08784v3"
    assert manifest["png_dpi"] == 300
    assert len(values) == 7 * 2 * 4
    assert values.groupby(["figure", "panel"])["method"].nunique().eq(4).all()
    assert set(values["method"]) == {
        "PCS",
        "Split Conformal (XGBoost)",
        "Studentized Conformal (Bagged Ensemble)",
        "J+aB (XGBoost)",
    }
    assert digest(ROOT / manifest["values_path"]) == manifest["values_sha256"]

    for figure, stem in paper_s1_s7.FIGURES.items():
        entry = manifest["figures"][figure]
        pdf = ROOT / entry["pdf"]
        png = ROOT / entry["png"]
        assert pdf == ROOT / "figures/paper-s1-s7" / f"{stem}.pdf"
        assert png == ROOT / "figures/paper-s1-s7" / f"{stem}.png"
        assert digest(pdf) == entry["pdf_sha256"]
        assert digest(png) == entry["png_sha256"]
        doc = fitz.open(pdf)
        assert doc.page_count == 1
        assert doc[0].get_images() == []  # Canonical figures remain vector assets.
        assert len(doc[0].get_drawings()) >= 60


def test_paper_s1_s7_renderer_is_deterministic(tmp_path: Path) -> None:
    manifest = json.loads((ROOT / "results/subgroups/paper_s1_s7_manifest.json").read_text())
    entry = manifest["figures"]["S1"]
    rendered = tmp_path / "s1.png"
    paper_s1_s7.render(ROOT / entry["pdf"], rendered, dpi=manifest["png_dpi"])
    assert digest(rendered) == entry["png_sha256"]
