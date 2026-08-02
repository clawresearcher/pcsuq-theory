# B=200 PCS-OOB Table S2 Diagnostic Summary

Source artifact: `pcs_oob_table_s2_airfoil_energy_computer_seeds777_781_b200_original_summary.csv`.

Protocol: original PCS-UQ Table S2 external 80/20 split, cap external train to 5000 after split, original `PCS_OOB`, seeds 777--781, B=200.

| Dataset | Table S2 cov | B=200 cov | Δ cov | Table S2 scaled width | B=200 scaled width | Δ width | gamma | mean fit sec/seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Airfoil | 0.917 | 0.9262 | +0.0092 | 0.133 | 0.1427 | +0.0097 | 1.356 | 10.9 |
| Energy | 0.920 | 0.9377 | +0.0177 | 0.030 | 0.0307 | +0.0007 | 1.460 | 9.0 |
| Computer | 0.902 | 0.9084 | +0.0064 | 0.066 | 0.0695 | +0.0035 | 1.959 | 78.7 |

Mean absolute deltas: coverage `0.0111`, scaled width `0.0046`.

Interpretation: B=200 is much closer to Table S2 than B=100 on the diagnostic datasets and may be a practical compromise. It still overcovers a bit, especially Energy, but the scaled widths are close. Next cheap check: run B=200 over all 17 datasets × 5 seeds, original `PCS_OOB` only.
