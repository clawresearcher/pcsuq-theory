# PCS/CLEAR Plus Diagnostics

- DGP: simple_example.py dgp2, n=900, alpha=0.1
- PCS n_boot: 40
- CLEAR n_bootstraps: 12
- Compact CLEAR lambda grid: [0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10]
- PCS-UQ+ beta_grid_size: 11
- CLEAR+ beta_grid_size: 8

| method | beta | gamma | lambda | loss |
|---|---:|---:|---:|---:|
| PCS-UQ | 0 | 16.8163 | NA | NA |
| PCS-UQ+ | 3.97453 | 1.14009 | NA | 0.327305 |
| CLEAR | 0 | 1.04194 | 1.0 | 0.321465 |
| CLEAR+ | 2.8427 | 0.629719 | 0.0 | 0.313452 |
