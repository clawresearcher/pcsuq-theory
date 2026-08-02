# Repository conventions

- `src/pcsuq/` is the only method implementation. Do not restore top-level compatibility modules.
- `scripts/` contains current executable research workflows; expensive outputs must be written outside the repository.
- `results/` contains compact promoted tables/manifests only. Never commit fitted models, raw job arrays, scheduler logs, or copied datasets.
- `figures/` must regenerate from tracked `results/figures/` inputs.
- `studies/` records current scientific claims and caveats. Git history is the archive for superseded reports.
- Use exact Decimal-backed conformal ranks and strict paired metrics. Do not silently filter invalid rows.
- Label practical OOB methods as two-stage approximately OOB unless strict response exclusion is actually established.
- Treat the 2026-07-13 TALENT snapshot as partial. Full TALENT promotion requires
  the strict 1,100-job/7,700-row gates in `studies/talent100.md`; never substitute
  available-case summaries.
- The root `astra.yaml` is the descriptive scientific interface; keep its full
  processed-data-to-report graph synchronized with promoted analyses. It uses
  approved draft RFCs, so released validator failure is expected and documented
  in `ASTRA_RFC_NOTES.md`; never delete real provenance edges just to make it pass.

Before committing:

```bash
pytest -q
ruff check .
python -m compileall -q src scripts tests
python -m scripts.plot_average_lengths
python -m scripts.plot_width_ratios
# ASTRA draft RFC fields are intentionally rejected by released astra-tools;
# parse YAML and run the real recipes/tests instead. See ASTRA_RFC_NOTES.md.
python -c 'import yaml; yaml.safe_load(open("astra.yaml"))'
git diff --check
```
