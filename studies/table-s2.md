# Paper-reference audit

The retained Table S2 files are compact reference evidence, not a second active
benchmark framework.

- `original_all17_summary.csv` records the recovered original-repository PCS
  OOB summary over the 17 datasets and seeds 777–786 at `B=1000`.
- `targets_vs_original.csv` compares those recovered aggregates with the paper
  table labels.
- `aligned_vs_paper.csv` records the aligned-study comparison.
- `kin8nm_evidence.csv` and `kin8nm_default100_probe.csv` preserve the bounded
  Kin8nm discrepancy diagnosis.

The source audit found that paper/repository parity is sensitive to historical
learner defaults, feature scope, row caps, and environment state. These files
must not be relabeled as current aligned benchmark results. The many exploratory
reproduction rounds and raw diagnostics were removed; Git history is the
forensic archive.
