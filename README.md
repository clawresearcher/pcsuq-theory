# PCS-UQ

Research code and promoted evidence for regression prediction intervals built from
PCS-UQ, CLEAR, additive conformal, and studentized conformal constructions.

This repository intentionally contains only the current implementation, compact
result tables, reproducible figures, and concise protocol records. Historical
pilots, copied source trees, raw scheduler outputs, intermediate plots, and
superseded reports remain available in Git history rather than in the working
repository.

## Layout

- `src/pcsuq/` — interval engine, shared bootstrap components, and benchmark contracts.
- `scripts/` — current 17-dataset runners, strict complete TALENT analysis, collectors, and figure builders.
- `notes/unified-uq/scf_talent100_oob_v1/` — frozen, self-contained TALENT-100 SCF execution bundle; expensive outputs remain external.
- `results/` — compact promoted tables and provenance manifests; no fitted models.
- `figures/` — figures regenerated from tracked compact tables.
- `studies/` — scientific claims, protocol definitions, and limitations.
- `tests/` — numerical, protocol, provenance, and rendering checks.

## Install and verify

```bash
uv sync --locked --extra test --extra benchmark --extra figures
uv run pytest -q
uv run ruff check .
uv run python -m compileall -q src scripts tests
```

The core package needs NumPy and scikit-learn. Benchmark runners additionally
need pandas, XGBoost, quantile-forest, and pygam.

## ASTRA scientific interface

`astra.yaml` now registers the complete processed-data-to-report graph, including
the pinned `aagarwal1996/PCS_UQ` data/code source, external aligned and
PCS-studentized row-level stores, fitting/calibration stages, aggregations,
subgroup construction, figures, and reports. It deliberately uses draft ASTRA
issues #52/#55 and PR #58 for sources, immutable cross-source references,
in-file universes/multiverses, cross-universe artifact projection, and concrete
targets.

The released validator does not support that draft surface, so validation is
expected to fail. `ASTRA_RFC_NOTES.md` records the exact compatibility and
provenance gaps; this is preferable to deleting scientific edges for a green
schema check.

## Figures

```bash
python -m scripts.plot_average_lengths
python -m scripts.plot_width_ratios
```

The paper-style subgroup material has two explicitly separate surfaces:

- `studies/paper-s1-s7.md` preserves the exact arXiv v3 Figures S1-S7 as
  canonical vector PDFs and 300-DPI PNGs.
- `studies/current-subgroup-figures.md` remakes those seven panels with current
  exactly paired OOB PCS-UQ, **PCS-studentized**, additive OOB, and CLEAR.
- `studies/subgroups.md` documents the broader 17-dataset subgroup extension,
  to exactly paired current OOB row-level artifacts; it is not a v3 reproduction.

Both commands read only tracked files under `results/figures/`. They fail closed
when a source hash, row count, dataset registry, method registry, or numerical
identity differs from the promoted projection.

![Average normalized interval length](figures/average_lengths.png)

## Scientific scope

The aligned OOB benchmark has 17 datasets, seeds 777–786, and six policies.
Its two-stage methods are **approximately OOB**: each row is directly omitted
from its focal center/scale prediction, but indirect response dependence remains
through the learned two-stage pipeline. We do not claim strict
leave-one-response-out validity.

The average-length overview mixes historical capped 50/50 split baselines with
current uncapped OOB arms; the canonical OOB snapshot retains its historical
five-feature Computer ablation. It is useful descriptively but is not a
fully protocol-aligned causal comparison. Exact caveats and current studentized
selection are recorded in `studies/benchmark17/`.

The retained TALENT tables are a frozen **partial** snapshot from 2026-07-13,
not a complete benchmark; see `studies/talent.md`. A separate full 100-dataset,
1,100-job run is registered in ASTRA and packaged for SCF, with strict complete-
case promotion and analysis documented in `studies/talent100.md`. No complete
results are claimed until that sweep finishes and passes its gates.
