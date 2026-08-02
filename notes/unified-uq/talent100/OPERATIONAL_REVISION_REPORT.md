# TALENT-100 SCF operational revision v1.1 report

Date: 2026-07-14

## Deliverable

- Archive: `notes/unified-uq/talent100/bundles/scf_talent100_oob_v1_1.tar.gz`
- Archive root: `scf_talent100_oob_v1_1/`
- Archive bytes: `3307881`
- Archive SHA-256: `71f53e54afe4772e9c023c33de73f8e7cdf00f84d406ce584652439eb2f2072a`
- Relative checksum file SHA-256: `6d77907a620b50d882f3da4c3484692dde0fd2f681e45d55e28a0e3a72183a7b`
- New bundle checksum-manifest identity: `sha256:321edb239079f43e60c404caf92e537a042939c4ca7c143aa98bf107bb0f2b7e`
- Base approved identity: `sha256:d40cdec678edada7c78701a81c3c369de76093a8b9689325128f68c2049b2ec6`

The new identity differs intentionally. Production/retry requires an approval
marker rebound by `approve_pilot.sh` after manual review of the existing
full-B pilot and accounting. This local revision does not claim approval.

## Provenance invariants

- Frozen source snapshot file SHA-256:
  `99eabf1361de335096d7f92fa2100fa0a83e045f49d409a37906d444eb1efeab`
- Frozen source count: `8`
- Frozen `src/unified_uq.py` SHA-256:
  `480ea8eee14797fe3d3beb01e211033e4dda98c7be8ed32883287d3f9905c7a8`
- Inventory JSON file SHA-256:
  `9d5acecf4473ddf9b74a55c382c937bf144a83724defda7fed1900539fcfae1d`
- Inventory scientific hash:
  `sha256:b70dca9050a3870065da858e4b36b46c08cafac5ef7a938c348d2ef752e4760c`
- Frozen task-manifest set digest:
  `a5f8dc221ad750bf01a8485e7b032eb7538b58411327b5daaa27abced7fdce9a`
- Cardinalities: main `1000`, official sensitivity `100`, pilot `1`
- Resource tiers: standard `75`, large `19`, xlarge `6`

No frozen source, scientific task TSV, inventory, result artifact, scientific
budget, or live unified-UQ refactor file was changed.

## Command evidence

- `notes/unified-uq/scf_talent100_oob_v1/build_upload_bundle.sh`
  - passed frozen source/inventory verification;
  - deterministically regenerated unchanged task/resource manifests;
  - wrote and verified an exact 59-file payload manifest;
  - built, extracted, and verified the v1.1 archive.
- Repeating the final builder produced the same archive SHA-256 before and after:
  `71f53e54afe4772e9c023c33de73f8e7cdf00f84d406ce584652439eb2f2072a`.
- `sha256sum -c scf_talent100_oob_v1_1.tar.gz.sha256`: passed.
- Independent extracted `./verify_bundle.py`: passed with 8 sources and 59
  payload files.
- Bundle-focused tests:
  `python3 -m pytest -q notes/unified-uq/scf_talent100_oob_v1/tests/test_bundle.py`
  -> `21 passed in 12.27s` on the final post-review build.
- Full repository suite: `PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider --durations=10`
  -> `210 passed, 291 subtests passed in 181.78s`.
- `bash -n` over all bundle `*.sh` and `*.sbatch` files:
  `24` files passed.
- Python 3.11 compilation of the new verifier and affected bundle Python
  entry points passed before the final cache-cleaning rebuild.
- Ruff passed on the live unified-UQ refactor and affected bundle Python/tests
  using the repository's available Ruff binary with `--no-cache`.
- `.ruff_cache/` is explicitly excluded and removed so linting cannot alter the
  packaged payload or archive identity.

The available Python was 3.11.15 with pytest 9.1.1; `conda` was not installed
in this execution environment.

No SCF connection, upload, job submission, commit, or push occurred.

## Independent review closure

An independent unified-UQ review found no scientific or compatibility
regressions: all moved callables retain their historical module paths and
pickle identity, and randomized `_ordered_component` comparisons were
bitwise-identical to the inline baseline.

The independent scheduler review found no provenance blocker, but identified a
partial-submission risk: a later `sbatch` failure could discard IDs from arrays
already accepted by Slurm. Pilot, production, and retry submission now preserve
partial IDs atomically on exit and guard both final and temporary ID files. A
simulated failure after two accepted arrays verifies that both IDs survive and
the command retains the later failure's nonzero exit status.
