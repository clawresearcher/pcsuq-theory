# ASTRA draft-RFC status

`astra.yaml` deliberately uses the approved draft surface from ASTRA issue #52,
issue #55, and PR #58. Scientific completeness is preferred over a green released
validator.

## Draft fields in use

- `sources` and immutable/source-qualified references from #55;
- in-file `universes` and `multiverses`, plus `artifact#selector`, from #52;
- concrete `Output.target` paths and URIs from PR #58.

The released `astra-tools` CLI is version 0.2.11 and validates schema version
0.0.12. It does not implement these fields. Therefore `astra validate astra.yaml`
is expected to fail. The CLI has no `astra verify` command yet, so that command
also fails at command dispatch rather than scientifically verifying this graph.
Neither failure is waived or described as success.

## End-to-end boundary

The graph starts at processed data checked into
`aagarwal1996/PCS_UQ@b004ebc3b22f08e2c70324903acc5b798c91140a`:

- `experiments/data/regression/data_*/X.csv`
- `experiments/data/regression/data_*/y.csv`
- `experiments/data/regression/data_*/bin_df.pkl`
- `experiments/data/regression/data_*/importances.csv`

That pinned revision contains 17 dataset directories and 68 files of those four
types. `download_process_data_regression.ipynb` is the upstream processing record;
this repository does not claim to regenerate the original public downloads.

The current path is:

1. processed PCS_UQ data;
2. seeded 80/20 pool/test and internal 75/25 screening row partitions;
3. center/aleatoric screening, shared OOB fitting, and exact-rank calibration;
4. 170 aligned row-level jobs in the external aligned artifact store;
5. eight-candidate native-forest screening and 170 PCS-studentized jobs;
6. promoted benchmark tables or row-ID-based subgroup metrics;
7. seed aggregation and California-panel construction;
8. figures and scientific reports.

The historical path separately registers PCS_UQ's legacy runner, 5,000-row cap,
job pickles, and aggregate pickles. It is not silently merged into the current
protocol.

The prospective TALENT-100 path is separately registered from the retained
partial snapshot:

1. archive-hashed TALENT dataset-latest tree and content-bound 100-regression
   inventory;
2. deterministic SCF upload bundle, exact dependency pins, and task/resource
   manifests;
3. required full-budget pilot plus manually reviewed scheduler accounting;
4. 1,000 repeated-split and 100 official-split sensitivity jobs, with seven
   methods paired within each job;
5. strict deep collection and compact external result archive;
6. complete-only dataset/method summaries, split sensitivity, figure, manifest,
   and report.

`talent100_complete_*` targets are prospective. They remain unmaterialized until
all 1,100 jobs and 7,700 method rows pass the declared gates. The older partial
projection remains a distinct input and cannot satisfy those outputs.

## Known unresolved source edges

RFC #55 intends cross-source references to address ASTRA-declared artifacts. The
pinned PCS_UQ revision, aligned artifact store, studentized archive, and arXiv
source do not themselves contain compatible ASTRA documents declaring the output
IDs used here. Their source declarations are honest provenance intentions, not
currently resolvable ASTRA links. The local stores are pinned by retained SHA-256
digests rather than Git revisions.

## Target ambiguity

PR #58 permits a scalar output target. Several outputs are collections (170 jobs,
seven figures, or a universe-dependent projection), so a directory target is used.
The RFC does not yet define per-universe templating or collection serialization.

## Multiverse execution gap

`protocol_robustness_tables` and `method_sensitivity_figure` demonstrate actual
cross-universe dependencies. Issue #52 defines their resolution semantics but not
runner scheduling, binding, serialization, or cache layout. They are declared but
not falsely presented as executable recipes or existing files.
