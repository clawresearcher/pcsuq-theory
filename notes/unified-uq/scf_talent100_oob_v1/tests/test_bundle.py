from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import bundle_cli  # noqa: E402


def test_frozen_manifest_sets_cardinality_uniqueness_and_order():
    result = bundle_cli.validate_manifest_set()
    assert result == {
        "datasets": 100,
        "inventory_hash": "sha256:b70dca9050a3870065da858e4b36b46c08cafac5ef7a938c348d2ef752e4760c",
        "main_tasks": 1000,
        "pilot_tasks": 1,
        "sensitivity_tasks": 100,
    }


def test_resource_tiers_partition_every_dataset_and_are_conservative():
    payload = json.loads((ROOT / "manifests/resource_tiers.json").read_text())
    assert payload["dataset_counts"] == {"large": 19, "standard": 75, "xlarge": 6}
    assert sum(payload["dataset_counts"].values()) == 100
    assert payload["array_concurrency_throttle"] is None
    assert payload["outer_fit_policy"] == "one_outer_fit_at_a_time"
    assert payload["observed_low_b_mobile_maxrss_gib"] > 1.8
    assert payload["defaults"]["pilot_full_b"]["partition"] == "jsteinhardt"
    assert payload["defaults"]["xlarge"]["memory"] == "96G"
    submit_pilot = (ROOT / "submit_pilot.sh").read_text()
    assert "PILOT_PARTITION=${PILOT_PARTITION:-jsteinhardt}" in submit_pilot


def test_frozen_lambda_grid_hash_and_source_identity_are_architecture_stable():
    runner = bundle_cli.load_runner()
    expected = "sha256:f88f26a4e0dbfffa16c166ed3feb2b67d9e2db7b36f8a29164e4956c7bb1f7ed"
    assert len(runner.LAMBDA_GRID) == 411
    assert runner.LAMBDA_GRID.flags.writeable is False
    assert runner._array_hash(("lambda_grid", runner.LAMBDA_GRID)) == expected
    config = runner.frozen_scientific_protocol_config(n_jobs=8)
    assert config["methods"]["clear_oob"]["lambda_grid_hash"] == expected
    assert config["methods"]["clear_plus_oob"]["lambda_grid_hash"] == expected
    assert any(
        path.endswith("notes/unified-uq/frozen_lambda_grid.py")
        for path in runner.code_bundle_identity()["files"]
    )


def test_exact_legacy_pilot_attestation_is_narrow_and_fail_closed(tmp_path, monkeypatch):
    real_runner = bundle_cli.load_runner()
    science = real_runner.frozen_scientific_protocol_config(
        n_jobs=8, protocol_family="main"
    )
    assert (
        real_runner.canonical_config_hash(science)
        == bundle_cli.CANONICAL_FROZEN_SCIENCE_HASH
    )
    old_code = {
        "hash": bundle_cli.LEGACY_EQUIVALENT_PILOT_CODE_HASH,
        "files": {"legacy-source.py": "sha256:" + "a" * 64},
    }
    audit = {
        "n_jobs": 8,
        "code_bundle": old_code,
        "code_bundle_hash": bundle_cli.LEGACY_EQUIVALENT_PILOT_CODE_HASH,
        "scientific_protocol_config": science,
        "scientific_protocol_config_hash": bundle_cli.CANONICAL_FROZEN_SCIENCE_HASH,
    }
    audit_path = tmp_path / "audit.json"
    audit_path.write_text(json.dumps(audit))
    paths = {"audit": audit_path}
    monkeypatch.setattr(bundle_cli, "task_paths", lambda row, root: paths)
    fake_runner = SimpleNamespace(
        frozen_scientific_protocol_config=real_runner.frozen_scientific_protocol_config,
        canonical_config_hash=real_runner.canonical_config_hash,
        code_bundle_identity=lambda: {"hash": "current"},
    )

    def validate(*args, **kwargs):
        return (
            fake_runner.code_bundle_identity() == old_code,
            "code identity was not substituted",
        )

    fake_runner.validate_job_artifacts = validate
    row = {
        "dataset": "cpu_act",
        "seed": "777",
        "protocol_family": "main",
        "output_root": "pilot",
    }
    ok, reason, details = bundle_cli._legacy_equivalent_pilot_attestation(
        row, tmp_path, {}, {"cpu_act": {}}, fake_runner
    )
    assert ok is True
    assert reason == "ok_legacy_frozen_grid_attested"
    assert details is not None
    assert details["lambda_grid_hash"] == bundle_cli.CANONICAL_FROZEN_LAMBDA_HASH
    assert fake_runner.code_bundle_identity() == {"hash": "current"}

    audit["scientific_protocol_config_hash"] = "sha256:" + "0" * 64
    audit_path.write_text(json.dumps(audit))
    ok, reason, details = bundle_cli._legacy_equivalent_pilot_attestation(
        row, tmp_path, {}, {"cpu_act": {}}, fake_runner
    )
    assert ok is False
    assert "scientific hash" in reason
    assert details is None


@pytest.mark.parametrize("script", ["pilot.sbatch", "tier.sbatch"])
def test_spooled_sbatch_uses_exported_absolute_bundle_root(tmp_path, script):
    fake_root = tmp_path / "shared_bundle"
    fake_root.mkdir()
    capture = fake_root / "capture.txt"
    run_task = fake_root / "run_task.sh"
    run_task.write_text(f"#!/bin/sh\nprintf '%s\\n' \"$@\" > {capture}\n")
    run_task.chmod(0o755)
    manifest = fake_root / "tasks.tsv"
    manifest.write_text("task_id\n0\n")
    spool = tmp_path / "var/spool/slurmd/job999"
    spool.mkdir(parents=True)
    spooled = spool / "slurm_script"
    shutil.copy2(ROOT / "slurm" / script, spooled)
    text = spooled.read_text()
    assert "BASH_SOURCE" not in text
    env = {
        **os.environ,
        "BUNDLE_ROOT": str(fake_root.resolve()),
        "TASK_MANIFEST": str(manifest.resolve()),
        "SLURM_ARRAY_TASK_ID": "0",
    }
    subprocess.run(["bash", str(spooled)], cwd=spool, env=env, check=True)
    called = capture.read_text().splitlines()
    assert called[-1] == "0"
    if script == "tier.sbatch":
        assert called[0] == str(manifest.resolve())
    else:
        assert called[0] == str(fake_root / "manifests/tasks_pilot.tsv")


def _fake_command(directory: Path, name: str, body: str) -> Path:
    path = directory / name
    path.write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body)
    path.chmod(0o755)
    return path


def test_submit_array_uses_parsable_id_no_throttle_nice_and_requeue(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    capture = tmp_path / "sbatch_args.txt"
    _fake_command(bin_dir, "sbatch", f"printf '%s\\n' \"$@\" > {capture}\necho '12345;cluster'\n")
    manifest = tmp_path / "tasks.tsv"
    manifest.write_text("header\nrow0\nrow1\n")
    env_out = tmp_path / "ids.env"
    script = f"""
set -euo pipefail
ROOT={ROOT!s}
RESULTS_BASE={tmp_path!s}/results
TALENT_DATA_ROOT={tmp_path!s}/data
LOG_ROOT={tmp_path!s}/logs
QOS_ARGS=(--qos=low)
source {ROOT!s}/slurm/submission_common.sh
submit_array test-array {manifest!s} low 8 64G 24:00:00 {env_out!s}
"""
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    subprocess.run(["bash", "-c", script], env=env, check=True)
    assert env_out.read_text().strip() == "TEST_ARRAY_JOB_ID=12345"
    args = capture.read_text().splitlines()
    assert "--parsable" in args
    assert "--array=0-1" in args
    assert not any("%" in value for value in args if value.startswith("--array="))
    assert "--nice=10000" in args
    assert "--requeue" in args
    assert "--qos=low" in args


def test_duplicate_active_submission_guard_requires_force(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _fake_command(bin_dir, "squeue", "echo RUNNING\n")
    env_file = tmp_path / "ids.env"
    env_file.write_text("MAIN_JOB_ID=54321\n")
    command = f"source {ROOT!s}/slurm/submission_common.sh; active_submission_guard {env_file!s} 0"
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    failed = subprocess.run(["bash", "-c", command], env=env, text=True, capture_output=True)
    assert failed.returncode != 0
    assert "active submission" in failed.stderr
    subprocess.run(
        ["bash", "-c", f"source {ROOT!s}/slurm/submission_common.sh; active_submission_guard {env_file!s} 1"],
        env=env,
        check=True,
    )


def test_collect_accounting_tolerates_missing_optional_sacct_fields(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _fake_command(
        bin_dir,
        "sacct",
        r'''
field=
while (( $# )); do
    if [[ $1 == -o ]]; then field=$2; shift 2; else shift; fi
done
if [[ $field == Restarts || $field == Suspended ]]; then
    echo "Invalid field requested: $field" >&2
    exit 1
fi
if [[ $field == *,* ]]; then
    IFS=',' read -r -a columns <<< "$field"
    values=()
    for column in "${columns[@]}"; do
        case $column in
            JobIDRaw) values+=("12345.batch") ;;
            JobName) values+=("batch") ;;
            State) values+=("COMPLETED") ;;
            Elapsed) values+=("00:01:02") ;;
            ElapsedRaw) values+=("62") ;;
            TotalCPU) values+=("00:00:50") ;;
            AllocCPUS) values+=("8") ;;
            ReqMem) values+=("64Gn") ;;
            MaxRSS) values+=("2048K") ;;
            NodeList) values+=("node01") ;;
            Partition) values+=("low") ;;
            ExitCode) values+=("0:0") ;;
            *) values+=("") ;;
        esac
    done
    (IFS='|'; printf '%s\n' "${values[*]}")
fi
''',
    )
    env_file = tmp_path / "ids.env"
    env_file.write_text("PILOT_JOB_ID=12345\n")
    output = tmp_path / "accounting.psv"
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    result = subprocess.run(
        ["bash", str(ROOT / "collect_accounting.sh"), str(env_file), str(output)],
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    lines = output.read_text().splitlines()
    assert "MaxRSS" in lines[0]
    assert "Elapsed" in lines[0]
    assert "Restarts" not in lines[0]
    assert "Suspended" not in lines[0]
    assert "2048K" in lines[1]
    assert "ACCOUNTING_FIELD_UNAVAILABLE field=Restarts" in result.stderr


def test_submit_production_stops_before_sbatch_when_approval_refused(tmp_path):
    fake = tmp_path / "bundle"
    (fake / "slurm").mkdir(parents=True)
    shutil.copy2(ROOT / "submit_production.sh", fake / "submit_production.sh")
    (fake / "slurm/submission_common.sh").write_text(
        "require_submission_environment(){ :; }\n"
        "active_submission_guard(){ :; }\n"
        "configure_qos_args(){ QOS_ARGS=(); }\n"
        f"submit_array(){{ touch {tmp_path / 'sbatch_called'}; }}\n"
    )
    python = _fake_command(
        fake,
        "fake_python",
        "echo 'FAIL approval marker absent' >&2\nexit 42\n",
    )
    (fake / ".python_path").write_text(str(python))
    data = tmp_path / "data"
    data.mkdir()
    env = {
        **os.environ,
        "TALENT_DATA_ROOT": str(data),
        "RESULTS_BASE": str(tmp_path / "results"),
    }
    result = subprocess.run(
        ["bash", str(fake / "submit_production.sh")],
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 42
    assert "approval marker absent" in result.stderr
    assert not (tmp_path / "sbatch_called").exists()


def test_partial_submission_ids_survive_a_later_sbatch_failure(tmp_path):
    fake = tmp_path / "bundle"
    (fake / "slurm").mkdir(parents=True)
    (fake / "job_ids").mkdir()
    shutil.copy2(ROOT / "submit_production.sh", fake / "submit_production.sh")
    common = (ROOT / "slurm/submission_common.sh").read_text()
    common += r'''
require_submission_environment(){ :; }
active_submission_guard(){ :; }
configure_qos_args(){ QOS_ARGS=(); }
SUBMIT_CALLS=0
submit_array(){
    SUBMIT_CALLS=$((SUBMIT_CALLS + 1))
    if (( SUBMIT_CALLS == 3 )); then
        return 42
    fi
    printf 'TEST_%s_JOB_ID=%s\n' "$SUBMIT_CALLS" "$((9000 + SUBMIT_CALLS))" >> "$7"
}
'''
    (fake / "slurm/submission_common.sh").write_text(common)
    python = _fake_command(fake, "fake_python", "exit 0\n")
    (fake / ".python_path").write_text(str(python))
    result = subprocess.run(
        ["bash", str(fake / "submit_production.sh")],
        env={
            **os.environ,
            "TALENT_DATA_ROOT": str(tmp_path / "data"),
            "RESULTS_BASE": str(tmp_path / "results"),
        },
        text=True,
        capture_output=True,
    )
    assert result.returncode == 42
    final_ids = fake / "job_ids/production.env"
    assert final_ids.read_text().splitlines() == [
        "TEST_1_JOB_ID=9001",
        "TEST_2_JOB_ID=9002",
    ]
    assert not (fake / "job_ids/production.env.tmp").exists()
    assert "PARTIAL_SUBMISSION_IDS_SAVED" in result.stderr

    for script_name in ("submit_production.sh", "retry_failed.sh", "submit_pilot.sh"):
        script = (ROOT / script_name).read_text()
        assert "persist_partial_job_ids_on_exit" in script
        assert "active_submission_guard" in script and ".tmp" in script


def test_low_b_override_is_statically_confined_from_slurm_production():
    text = (ROOT / "run_task.sh").read_text()
    assert "SCF_ALLOW_LOW_B_TEST_TOKEN" in text
    assert "-z ${SLURM_JOB_ID:-}" in text
    assert "tasks_pilot.tsv" in text
    assert "--smoke" in text
    submit = (ROOT / "submit_production.sh").read_text()
    assert "SCF_BUNDLE_TEST_MODE" not in submit or "submission_common" in submit
    common = (ROOT / "slurm/submission_common.sh").read_text()
    assert "SCF_BUNDLE_TEST_MODE=0" in common


def test_bundle_checksum_manifest_excludes_runtime_and_large_data():
    checksum = ROOT / "manifests/bundle_files.sha256"
    if not checksum.exists():
        pytest.skip("checksum is generated at packaging time")
    entries = [line.split(maxsplit=1)[1].lstrip("*./") for line in checksum.read_text().splitlines()]
    forbidden = (
        ".venv/", "logs/", "job_ids/", "__pycache__/", ".pytest_cache/",
        ".ruff_cache/",
        "full_benchmark_download/",
    )
    assert not any(any(token in entry for token in forbidden) for entry in entries)
    assert "manifests/talent_regression_inventory.json" in entries
    assert "src/notes/unified-uq/talent100/talent_oob_benchmark_runner.py" in entries


@pytest.fixture(scope="session")
def v1_1_archive() -> Path:
    subprocess.run(["bash", str(ROOT / "build_upload_bundle.sh")], check=True)
    archive = ROOT.parent / "talent100/bundles/scf_talent100_oob_v1_1.tar.gz"
    checksum = archive.with_suffix(archive.suffix + ".sha256")
    assert archive.is_file()
    assert checksum.is_file()
    return archive


def _extract_v1_1(archive: Path, destination: Path) -> Path:
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(destination)], check=True)
    extracted = destination / "scf_talent100_oob_v1_1"
    assert extracted.is_dir()
    return extracted


def test_exact_manifest_set_rejects_unlisted_payload_file(tmp_path, v1_1_archive):
    extracted = _extract_v1_1(v1_1_archive, tmp_path)
    (extracted / "unexpected_payload.txt").write_text("drift\n")
    result = subprocess.run(
        [sys.executable, str(extracted / "verify_bundle.py")],
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "unlisted payload files: unexpected_payload.txt" in result.stderr


def test_source_snapshot_mismatch_fails(tmp_path, v1_1_archive):
    extracted = _extract_v1_1(v1_1_archive, tmp_path)
    source = extracted / "src/unified_uq.py"
    source.write_bytes(source.read_bytes() + b"\n# drift\n")
    result = subprocess.run(
        [sys.executable, str(extracted / "verify_bundle.py")],
        text=True,
        capture_output=True,
    )
    assert result.returncode != 0
    assert "source snapshot mismatch: src/unified_uq.py" in result.stderr


def test_builder_has_no_live_science_copy_or_external_talent_dependency():
    text = (ROOT / "build_upload_bundle.sh").read_text()
    assert "--refresh-science" not in text
    assert "/root/repos/TALENT" not in text
    assert "REPO_ROOT" not in text
    assert re.search(r"(?:^|[;&|\s])cp\s", text, flags=re.MULTILINE) is None


def test_extracted_archive_verifier_passes(tmp_path, v1_1_archive):
    extracted = _extract_v1_1(v1_1_archive, tmp_path)
    result = subprocess.run(
        [sys.executable, str(extracted / "verify_bundle.py")],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "BUNDLE_VERIFY_OK sources=8" in result.stdout
    members = subprocess.run(
        ["tar", "-tzf", str(v1_1_archive)],
        text=True,
        capture_output=True,
        check=True,
    ).stdout.splitlines()
    assert members
    assert all(
        member == "scf_talent100_oob_v1_1"
        or member.startswith("scf_talent100_oob_v1_1/")
        for member in members
    )


def test_task_cardinalities_and_resource_tier_splits_remain_frozen():
    expected_tiers = {"standard": 75, "large": 19, "xlarge": 6}
    for tier, datasets in expected_tiers.items():
        main = bundle_cli.read_tasks(ROOT / f"manifests/tasks_main_{tier}.tsv")
        sensitivity = bundle_cli.read_tasks(
            ROOT / f"manifests/tasks_official_sensitivity_{tier}.tsv"
        )
        assert len(main) == datasets * 10
        assert len(sensitivity) == datasets
    assert len(bundle_cli.read_tasks(ROOT / "manifests/tasks_main.tsv")) == 1000
    assert len(
        bundle_cli.read_tasks(ROOT / "manifests/tasks_official_sensitivity.tsv")
    ) == 100


def test_frozen_source_hashes_and_inventory_hashes_are_unchanged():
    snapshot_path = ROOT / "manifests/source_snapshot.json"
    snapshot = json.loads(snapshot_path.read_text())
    assert hashlib.sha256(snapshot_path.read_bytes()).hexdigest() == (
        "99eabf1361de335096d7f92fa2100fa0a83e045f49d409a37906d444eb1efeab"
    )
    assert snapshot["source_count"] == len(snapshot["files"]) == 8
    assert snapshot["files"]["src/unified_uq.py"] == (
        "480ea8eee14797fe3d3beb01e211033e4dda98c7be8ed32883287d3f9905c7a8"
    )
    for relative, expected in snapshot["files"].items():
        assert hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() == expected
    inventory = ROOT / "manifests/talent_regression_inventory.json"
    assert hashlib.sha256(inventory.read_bytes()).hexdigest() == (
        "9d5acecf4473ddf9b74a55c382c937bf144a83724defda7fed1900539fcfae1d"
    )
    assert json.loads(inventory.read_text())["inventory_hash"] == (
        "sha256:b70dca9050a3870065da858e4b36b46c08cafac5ef7a938c348d2ef752e4760c"
    )


def test_operational_revision_requires_new_approval_identity(tmp_path, v1_1_archive):
    revision = json.loads((ROOT / "manifests/operational_revision.json").read_text())
    old_identity = (
        "sha256:d40cdec678edada7c78701a81c3c369de76093a8b9689325128f68c2049b2ec6"
    )
    assert revision["schema"] == "talent100_scf_operational_revision_v1_1"
    assert revision["base_approved_bundle_manifest_identity"] == old_identity
    assert revision["approval_rebind_required"] is True
    assert bundle_cli.bundle_identity() != old_identity

    marker = tmp_path / "approval/production_approved.json"
    marker.parent.mkdir()
    marker.write_text(json.dumps({"status": "approved", "bundle_identity": old_identity}))
    with pytest.raises(ValueError, match="different bundle identity"):
        bundle_cli.check_approval(tmp_path)


def test_submission_environment_reverifies_even_with_preflight_marker():
    common = (ROOT / "slurm/submission_common.sh").read_text()
    verify_call = '"$verify_python" "$ROOT/verify_bundle.py"'
    preflight_marker_check = "preflight marker is not SCF-ready"
    assert verify_call in common
    assert common.index(verify_call) < common.index(preflight_marker_check)
    assert "require_submission_environment" in (ROOT / "submit_production.sh").read_text()
    assert "require_submission_environment" in (ROOT / "retry_failed.sh").read_text()
