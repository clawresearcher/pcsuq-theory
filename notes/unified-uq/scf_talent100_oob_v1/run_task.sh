#!/usr/bin/env bash
set -euo pipefail

ROOT=${BUNDLE_ROOT:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}
[[ $ROOT == /* && -x "$ROOT/run_task.sh" ]] || {
    echo "FAIL BUNDLE_ROOT must be an absolute valid bundle path" >&2
    exit 2
}
TASK_MANIFEST=${1:?usage: run_task.sh TASK_MANIFEST TASK_ID}
TASK_ID=${2:?usage: run_task.sh TASK_MANIFEST TASK_ID}
[[ $TASK_MANIFEST == /* ]] || TASK_MANIFEST="$ROOT/$TASK_MANIFEST"
[[ -f $TASK_MANIFEST && $TASK_ID =~ ^[0-9]+$ ]] || {
    echo "FAIL invalid manifest/task ID" >&2
    exit 2
}
[[ -f "$ROOT/.setup.ok" && -f "$ROOT/.python_path" ]] || {
    echo "FAIL setup marker is absent" >&2
    exit 2
}
PYTHON=$(<"$ROOT/.python_path")
[[ -x $PYTHON ]] || { echo "FAIL setup Python is not executable" >&2; exit 2; }
[[ -n ${TALENT_DATA_ROOT:-} && -d $TALENT_DATA_ROOT ]] || {
    echo "FAIL TALENT_DATA_ROOT is absent" >&2
    exit 2
}
RESULTS_BASE=${RESULTS_BASE:-/scratch/users/ozerov/scf_talent100_oob_v1_results}
PREFIX=talent_aligned_oob_v1

line=$(awk -F '\t' -v id="$TASK_ID" 'NR > 1 && $1 == id {print; n++} END {if (n != 1) exit 3}' "$TASK_MANIFEST") || {
    echo "FAIL task ID $TASK_ID is absent or duplicated" >&2
    exit 2
}
IFS=$'\t' read -r task_id global_task_id family dataset seed inventory_hash \
    record_hash source_hash output_root output_key tier <<<"$line"
seed=${seed%$'\r'}
tier=${tier%$'\r'}
[[ $task_id == "$TASK_ID" && $global_task_id =~ ^[0-9]+$ && $seed =~ ^[0-9]+$ ]] || {
    echo "FAIL malformed task fields" >&2
    exit 2
}
[[ $family == main || $family == official_sensitivity ]] || {
    echo "FAIL invalid protocol family" >&2
    exit 2
}
[[ $inventory_hash == sha256:b70dca9050a3870065da858e4b36b46c08cafac5ef7a938c348d2ef752e4760c ]] || {
    echo "FAIL task inventory hash mismatch" >&2
    exit 2
}

allocated=${SLURM_CPUS_PER_TASK:-1}
[[ $allocated =~ ^[0-9]+$ && $allocated -ge 1 ]] || {
    echo "FAIL invalid SLURM_CPUS_PER_TASK" >&2
    exit 2
}
if [[ -n ${RUNNER_N_JOBS:-} ]]; then
    n_jobs=$RUNNER_N_JOBS
else
    n_jobs=$(( allocated < 8 ? allocated : 8 ))
fi
[[ $n_jobs =~ ^[0-9]+$ && $n_jobs -ge 1 && $n_jobs -le $allocated && $n_jobs -le 16 ]] || {
    echo "FAIL RUNNER_N_JOBS must be within allocated CPUs and <=16" >&2
    exit 2
}
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export PYTHONHASHSEED=0
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/src:$ROOT/src/notes/unified-uq${PYTHONPATH:+:$PYTHONPATH}"

test_mode=${SCF_BUNDLE_TEST_MODE:-0}
runner_extra=()
if [[ $test_mode == 1 ]]; then
    [[ ${SCF_ALLOW_LOW_B_TEST_TOKEN:-} == I_ACKNOWLEDGE_NONPRODUCTION_LOW_B ]] || {
        echo "FAIL low-B test acknowledgement token is absent" >&2
        exit 2
    }
    [[ -z ${SLURM_JOB_ID:-} && $(basename -- "$TASK_MANIFEST") == tasks_pilot.tsv && $RESULTS_BASE == *test* ]] || {
        echo "FAIL low-B test override is forbidden in Slurm/production paths" >&2
        exit 2
    }
    b_ep=${SCF_TEST_B_EP:-4}
    b_al=${SCF_TEST_B_AL:-2}
    [[ $b_ep =~ ^[0-9]+$ && $b_al =~ ^[0-9]+$ && $b_ep -lt 1000 && $b_al -lt 100 ]] || {
        echo "FAIL low-B test budgets are invalid" >&2
        exit 2
    }
    runner_extra+=(--smoke --resume-policy overwrite-all)
else
    [[ -z ${SCF_TEST_B_EP:-}${SCF_TEST_B_AL:-}${SCF_ALLOW_LOW_B_TEST_TOKEN:-} ]] || {
        echo "FAIL test overrides are forbidden outside dedicated test mode" >&2
        exit 2
    }
    b_ep=1000
    b_al=100
    case ${SCF_RETRY_INVALID:-0} in
        0) runner_extra+=(--resume-policy skip-valid) ;;
        1) runner_extra+=(--resume-policy overwrite-invalid) ;;
        *) echo "FAIL SCF_RETRY_INVALID must be 0 or 1" >&2; exit 2 ;;
    esac
fi

STATE_DIR="$RESULTS_BASE/state/$output_root"
mkdir -p "$STATE_DIR"
stem="${family}_task${global_task_id}"
running="$STATE_DIR/$stem.running.json"
done_marker="$STATE_DIR/$stem.done.json"
failed="$STATE_DIR/$stem.failed.json"
failure_kind=normal_failure
finish() {
    code=$?
    if (( code != 0 )); then
        now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
        printf '{"status":"failed","protocol_family":"%s","dataset":"%s","seed":%s,"task_id":%s,"exit_code":%s,"kind":"%s","time_utc":"%s","slurm_job_id":"%s","slurm_array_task_id":"%s"}\n' \
            "$family" "$dataset" "$seed" "$global_task_id" "$code" "$failure_kind" "$now" \
            "${SLURM_JOB_ID:-}" "${SLURM_ARRAY_TASK_ID:-}" > "$failed.tmp-$$"
        mv "$failed.tmp-$$" "$failed"
        rm -f "$running"
        echo "FAIL family=$family dataset=$dataset seed=$seed code=$code kind=$failure_kind" >&2
    fi
}
trap finish EXIT
trap 'failure_kind=signal_TERM; exit 143' TERM
trap 'failure_kind=signal_INT; exit 130' INT
now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf '{"status":"running","protocol_family":"%s","dataset":"%s","seed":%s,"task_id":%s,"tier":"%s","B_ep":%s,"B_al":%s,"time_utc":"%s"}\n' \
    "$family" "$dataset" "$seed" "$global_task_id" "$tier" "$b_ep" "$b_al" "$now" > "$running.tmp-$$"
mv "$running.tmp-$$" "$running"
rm -f "$done_marker" "$failed"

echo "START family=$family dataset=$dataset seed=$seed tier=$tier B_ep=$b_ep B_al=$b_al n_jobs=$n_jobs"
"$PYTHON" "$ROOT/src/notes/unified-uq/talent100/talent_oob_benchmark_runner.py" \
    --dataset-root "$TALENT_DATA_ROOT" --dataset-name "$dataset" --seed "$seed" \
    --output-root "$RESULTS_BASE/$output_root" --prefix "$PREFIX" \
    --protocol-family "$family" --inventory-json "$ROOT/manifests/talent_regression_inventory.json" \
    --b-ep "$b_ep" --b-al "$b_al" --n-jobs "$n_jobs" \
    --max-encoded-bytes 17179869184 "${runner_extra[@]}"

now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
printf '{"status":"done","protocol_family":"%s","dataset":"%s","seed":%s,"task_id":%s,"B_ep":%s,"B_al":%s,"time_utc":"%s"}\n' \
    "$family" "$dataset" "$seed" "$global_task_id" "$b_ep" "$b_al" "$now" > "$done_marker.tmp-$$"
mv "$done_marker.tmp-$$" "$done_marker"
rm -f "$running" "$failed"
trap - EXIT TERM INT
echo "DONE family=$family dataset=$dataset seed=$seed task=$global_task_id"
