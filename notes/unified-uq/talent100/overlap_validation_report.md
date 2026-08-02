# TALENT/PCS overlap validation

This report validates only locally available mapped datasets. Missing TALENT directories are recorded as unavailable and are not inferred.

- TALENT root: `/root/repos/TALENT/example_datasets`
- PCS root: `/root/repos/PCS_UQ/experiments/data/regression`
- Available mappings: 1 of 11
- Exact feature+target row-multiset matches: 1
- Fatal target/contract failures: 0

| TALENT | PCS | Status | TALENT rows/features | Evidence |
|---|---|---|---:|---|
| cpu_act | data_computer | exact_row_multiset_match | 8192 / 21 | target multiset=True; joint row multiset=True |
| airfoil_self_noise | data_airfoil | unavailable | unavailable | not evaluated |
| concrete_compressive_strength | data_concrete | unavailable | unavailable | not evaluated |
| debutanizer | data_debutanizer | unavailable | unavailable | not evaluated |
| elevators | data_elevator | unavailable | unavailable | not evaluated |
| kin8nm | data_kin8nm | unavailable | unavailable | not evaluated |
| combined_cycle_power_plant | data_powerplant | unavailable | unavailable | not evaluated |
| Diamonds | data_diamond | unavailable | unavailable | not evaluated |
| MiamiHousing2016 | data_miami_housing | unavailable | unavailable | not evaluated |
| Parkinsons_Telemonitoring | data_parkinsons | unavailable | unavailable | not evaluated |
| Superconductivty | data_superconductor | unavailable | unavailable | not evaluated |

`source_version_difference` means the artifacts do not expose a common exact row set sufficient to diagnose target identity. `wrong_target_failure` is reserved for equal feature row multisets paired with different targets. Vector or ambiguous targets are fatal validation failures.
