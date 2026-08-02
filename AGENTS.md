# Repository conventions

- `src/pcsuq/` is the only method implementation. Do not restore top-level compatibility modules.
- `scripts/` contains current executable research workflows; expensive outputs must be written outside the repository.
- `results/` contains compact promoted tables/manifests only. Never commit fitted models, raw job arrays, scheduler logs, or copied datasets.
- `figures/` must regenerate from tracked `results/figures/` inputs.
- `studies/` records current scientific claims and caveats. Git history is the archive for superseded reports.
- Use exact Decimal-backed conformal ranks and strict paired metrics. Do not silently filter invalid rows.
- Label practical OOB methods as two-stage approximately OOB unless strict response exclusion is actually established.
- Treat the 2026-07-13 TALENT snapshot as partial.
- The root `astra.yaml` is the descriptive scientific interface; keep its inputs,
  outputs, decisions, and recipes synchronized with promoted analyses. ASTRA
  validity does not certify scientific truth or protocol alignment.

Before committing:

```bash
pytest -q
ruff check .
python -m compileall -q src scripts tests
python -m scripts.plot_average_lengths
python -m scripts.plot_width_ratios
uvx --from astra-tools astra validate astra.yaml
uvx --from astra-tools astra validate universes/baseline.yaml --analysis astra.yaml
git diff --check
```
