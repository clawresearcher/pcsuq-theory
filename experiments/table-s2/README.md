# Table S2

This is completed PCS-OOB Table S2 evidence. Reports and compact result CSVs
are the provenance archive; retired runners were removed.

One reproduction command remains:

```bash
/root/.venvs/pcsuq-oob/bin/python experiments/table-s2/reproduce_pcs_oob_table_s2.py \
  --n-boot 1000 --out /path/to/reproduction.csv
```

It calls the original external `PCS_UQ.PCS_OOB` implementation under the
Table-S2 outer 80/20 split and post-split 5,000-row cap. Use `--datasets` and
`--seeds` for bounded jobs and `--resume` to retain completed rows.

The sole artifact summarizer is:

```bash
/root/.venvs/pcsuq-oob/bin/python experiments/table-s2/summarize_b1000_results.py
```

Final compact artifacts are in `results/final/`, source-parity diagnostics in
`results/exact-diagnostics/`, negative PCS+ evidence in
`results/pcs-plus-negative/`, and scientific history in `reports/`. The 426
retained per-job fragments remain external at
`/root/pcsuq-artifacts/table-s2/b1000-jobs/`.
