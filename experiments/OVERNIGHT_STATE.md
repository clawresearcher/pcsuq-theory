# Overnight PCS-UQ work state

Updated: 2026-07-14 04:20 Asia/Shanghai

## Start here

Read [`OVERNIGHT_REPORT.md`](OVERNIGHT_REPORT.md). It contains the corrected scientific conclusions, canonical width ratios, artifact-only loose-end audits, validation results, and deliberate non-actions.

## Current state

- The completed local work is organized under the five areas documented in [`README.md`](README.md).
- The fixed-XGBoost split baseline now uses the paper-primary 50/50 inner allocation; the former 75/25 result is retained as an explicit sensitivity.
- Completed bulky arrays, per-job fragments, models, and caches are under `/root/pcsuq-artifacts/`, with hash ledgers in this directory.
- `notes/` contains only the active frozen TALENT tree and two compatibility symlinks required by its immutable bundle.
- The repository venv lives at `/root/.venvs/pcsuq-oob`; `.venv-pcsuq-oob` is a compatibility symlink.
- Final local validation passed: 233 tests and 4,059 subtests; the relocated-environment smoke executable returned `SETUP_OK`.
- The working tree is intentionally dirty/untracked. No commit or push was made.

## Hard boundary

Do not query, retry, resubmit, move, or edit unfinished TALENT/SCF production work unless Anthony explicitly asks. Full TALENT completion is the only blocking production computation.
