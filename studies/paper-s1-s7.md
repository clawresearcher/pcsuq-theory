# arXiv v3 Figures S1-S7

`figures/paper-s1-s7/` contains the exact vector assets submitted with
[arXiv:2505.08784v3](https://arxiv.org/abs/2505.08784v3), plus 300-DPI PNG
renders suitable for chat and slides.

| Figure | Dataset | Canonical PDF |
|---|---|---|
| S1 | Miami Housing | `figures/paper-s1-s7/figure_s1_miami.pdf` |
| S2 | Insurance | `figures/paper-s1-s7/figure_s2_insurance.pdf` |
| S3 | Energy Efficiency | `figures/paper-s1-s7/figure_s3_energy_efficiency.pdf` |
| S4 | Airfoil | `figures/paper-s1-s7/figure_s4_airfoil.pdf` |
| S5 | Concrete | `figures/paper-s1-s7/figure_s5_concrete.pdf` |
| S6 | California Housing | `figures/paper-s1-s7/figure_s6_ca_housing.pdf` |
| S7 | Powerplant | `figures/paper-s1-s7/figure_s7_powerplant.pdf` |

These PDFs are byte-identical to the corresponding files in the v3 arXiv
source tar. The source-tar, paper-PDF, figure-PDF, and rendered-PNG hashes are
pinned in `results/subgroups/paper_s1_s7_manifest.json`. This is exact **asset
preservation and rendering**, not exact regeneration from the unpublished
producer bundle: the public repository does not retain the April 2026 result
bundle bound to these figures.

Each figure has two panels and four points per panel:

- PCS
- Split Conformal (XGBoost)
- Studentized Conformal (Bagged Ensemble)
- J+aB (XGBoost)

The source notebook labels a legacy aggregate key
`studentized_conformal/RandomForest` as "Studentized Conformal (Bagged
Ensemble)" in the published figures. `results/subgroups/paper_s1_s7_values.csv`
retains 56 reference coordinates from the older `b004ebc3` aggregate. They are
useful for scientific cross-checks but are **not** claimed as the exact producer
inputs for the v3 assets; the public repository lacks that bound result bundle.

## Why these studentized widths differ from the current overview

These figures do **not** plot the current OOB studentized method. Their purple
point is the legacy `studentized_conformal/RandomForest` split-conformal arm,
while their blue PCS point is legacy `pcs_oob`. In the retained legacy
reference aggregate, the purple width is 1.12-3.69 times the blue PCS width
across these 14 panels.

`figures/average_lengths.png` instead distinguishes that legacy standard
studentized arm from the newer `oob_studentized` arm. The newer arm uses the
aligned OOB center and a screened native-forest local-MAE scale model. Across
the 17 current datasets its macro normalized width is 0.1570 versus 0.1648 for
current OOB PCS-UQ, and the per-dataset ratio is near one on Airfoil, Concrete,
and CA Housing. The apparent contradiction is therefore a protocol/era mix-up,
not the same studentized interval changing width.

Regenerate and verify PNGs:

```bash
python -m scripts.paper_s1_s7
```

The exact PDF design is preserved: two horizontal panels, LaTeX serif text,
large orange X / green circle / blue triangle / purple diamond markers, dashed
black 0.9 reference line, dashed gray grid, and a shared bottom legend. The
published figures contain no error bars.

This v3 surface is distinct from `figures/subgroups_17.png`, which extends a
legacy repository-era subgroup benchmark to the current OOB methods and is not
a reproduction of v3 Figures S1-S7.
