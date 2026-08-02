# TALENT partial snapshot

The retained TALENT evidence is the frozen 2026-07-13 snapshot, not a completed
100-dataset benchmark.

- 1,026 completed artifacts and 7,182 metric rows were verified.
- Main jobs: 942/1,000.
- Main datasets represented: 99; `colleges` had zero complete main jobs.
- Production budgets were `B_ep=1000` and `B_al=100`.
- The two recorded protocols are PCS-style repeated-split two-stage OOB and the
  official-split sensitivity.
- Width-ratio figures contain 97 datasets after the explicit exclusions `mv`
  and `Brazilian_houses_reproduced`; `BNG(mv)` remains a distinct retained name.
- The retained plotting projection contains all six methods and matching
  per-dataset seed counts for each of the 97 plotted datasets. It does not retain
  seed identifiers, so exact seed-key pairing cannot be independently rechecked;
  describe the figure as a compact partial snapshot rather than claiming a
  separately established 91-dataset core.

`results/talent/partial_integrity.json` is the compact integrity record.
`partial_headline_methods.csv`, `partial_global_summary.csv`, and
`partial_official_sensitivity.csv` contain promoted summaries. They must always
be labeled partial; missing jobs may not be treated as failures, zeros, or a
completed benchmark.

The old SCF submission bundle, scheduler scripts, duplicated inventories, raw
rows, and operational reports were deleted from the current tree. They are
available in Git history if forensic reconstruction is needed.
