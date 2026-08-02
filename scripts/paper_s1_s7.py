#!/usr/bin/env python3
"""Verify and render arXiv:2505.08784v3 Figures S1-S7.

The canonical PDFs are the vector figure assets submitted with arXiv v3. This
script verifies their pinned hashes and renders deterministic 300-DPI PNGs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import fitz
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "figures/paper-s1-s7"
VALUES = ROOT / "results/subgroups/paper_s1_s7_values.csv"
MANIFEST = ROOT / "results/subgroups/paper_s1_s7_manifest.json"

FIGURES = {
    "S1": "figure_s1_miami",
    "S2": "figure_s2_insurance",
    "S3": "figure_s3_energy_efficiency",
    "S4": "figure_s4_airfoil",
    "S5": "figure_s5_concrete",
    "S6": "figure_s6_ca_housing",
    "S7": "figure_s7_powerplant",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(pdf: Path, png: Path, *, dpi: int = 300) -> None:
    doc = fitz.open(pdf)
    if doc.page_count != 1:
        raise ValueError(f"{pdf}: expected one page")
    pix = doc[0].get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), alpha=False)
    pix.save(png)


def verify_values() -> None:
    values = pd.read_csv(VALUES)
    expected = {
        "S1": "data_miami_housing",
        "S2": "data_insurance",
        "S3": "data_energy_efficiency",
        "S4": "data_airfoil",
        "S5": "data_concrete",
        "S6": "data_ca_housing",
        "S7": "data_powerplant",
    }
    if len(values) != 56:
        raise ValueError("expected 7 figures x 2 panels x 4 methods")
    if values.groupby(["figure", "panel"])["method"].nunique().ne(4).any():
        raise ValueError("each panel must contain four methods")
    if values.groupby("figure")["dataset"].first().to_dict() != expected:
        raise ValueError("figure/dataset registry mismatch")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text())
    verify_values()
    reference = manifest["reference_values"]
    if sha256(VALUES) != reference["sha256"]:
        raise ValueError("paper S1-S7 reference-values hash mismatch")

    for figure, stem in FIGURES.items():
        pdf = FIGURE_DIR / f"{stem}.pdf"
        png = FIGURE_DIR / f"{stem}.png"
        entry = manifest["figures"][figure]
        if sha256(pdf) != entry["pdf_sha256"]:
            raise ValueError(f"{figure}: canonical arXiv PDF hash mismatch")
        render(pdf, png, dpi=args.dpi)
        if args.dpi == manifest["png_dpi"] and sha256(png) != entry["png_sha256"]:
            raise ValueError(f"{figure}: rendered PNG hash mismatch")
    print("Verified and rendered arXiv:2505.08784v3 Figures S1-S7.")


if __name__ == "__main__":
    main()
