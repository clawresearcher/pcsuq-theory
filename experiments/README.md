# Experiments

This directory groups the current PCS-UQ experiment evidence by scientific
question. Shared method implementations remain at repository root.

- [`aligned-oob-17/`](aligned-oob-17/): one aligned two-stage-OOB runner, one
  collector, one split-conformal runner, protected 17-dataset snapshots, and
  artifact-only analyses.
- [`talent100-oob/`](talent100-oob/): immutable partial snapshot dated
  2026-07-13 plus completed mechanism analyses. TALENT production/SCF files and
  results under `notes/unified-uq/` were not moved or edited. Its live helper
  symlink still targets the aligned runner, whose imported compatibility
  surface is covered by TALENT contract tests.
- [`table-s2/`](table-s2/): one reproduction runner, one summarizer, and
  completed Table S2 evidence.
- [`clear-history/`](clear-history/): reports and result provenance only; no
  active benchmark or orchestration code.
- [`width-ratios/`](width-ratios/): artifact-only relative-width plots and
  compact derived-value snapshots. The aligned plot uses the primary 50/50
  split-conformal artifact; the former 75/25 plot is preserved as a labeled
  sensitivity snapshot.

Start with [`OVERNIGHT_REPORT.md`](OVERNIGHT_REPORT.md) for the corrected
scientific conclusions, canonical width ratios, validation status, and remaining
SCF boundary. The organization audit remains in
[`ORGANIZATION_PLAN.md`](ORGANIZATION_PLAN.md) and
[`SESSION_INVENTORY.csv`](SESSION_INVENTORY.csv). The execution handoff is
preserved in [`OVERNIGHT_STATE.md`](OVERNIGHT_STATE.md).

Completed bulky artifacts live under `/root/pcsuq-artifacts/`. Round-3
externalizations are recorded in
[`EXTERNAL_ARTIFACTS_ROUND3.csv`](EXTERNAL_ARTIFACTS_ROUND3.csv), and the
source inventory is [`ROUND3_NOTES_INVENTORY.csv`](ROUND3_NOTES_INVENTORY.csv).
Current area READMEs point to their external families. Historical reports and
compact results retain their executed provenance; retired executable archives
were removed.
