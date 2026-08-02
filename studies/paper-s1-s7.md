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
source tar. The source-tar, paper-PDF, figure-PDF, rendered-PNG, and plotted-value
hashes are pinned in `results/subgroups/paper_s1_s7_manifest.json`.

Each figure has two panels and four points per panel:

- PCS
- Split Conformal (XGBoost)
- Studentized Conformal (Bagged Ensemble)
- J+aB (XGBoost)

The source notebook labels the historical aggregate key
`studentized_conformal/RandomForest` as "Studentized Conformal (Bagged
Ensemble)" in the published figures. `results/subgroups/paper_s1_s7_values.csv`
retains the exact 56 plotted coordinates from that aggregate.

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
