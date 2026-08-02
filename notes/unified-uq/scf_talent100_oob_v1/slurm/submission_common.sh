#!/usr/bin/env bash

require_submission_environment() {
    command -v sbatch >/dev/null 2>&1 || { echo "FAIL sbatch is unavailable" >&2; return 1; }
    [[ ${ROOT:-} == /* && -d $ROOT ]] || { echo "FAIL absolute ROOT is required" >&2; return 1; }
    [[ -n ${TALENT_DATA_ROOT:-} && -d $TALENT_DATA_ROOT ]] || { echo "FAIL TALENT_DATA_ROOT is absent" >&2; return 1; }
    [[ -n ${RESULTS_BASE:-} && $RESULTS_BASE == /scratch/users/ozerov/* ]] || {
        echo "FAIL RESULTS_BASE must be below /scratch/users/ozerov/" >&2
        return 1
    }
    [[ -f "$ROOT/.setup.ok" && -f "$ROOT/.preflight.ok" ]] || {
        echo "FAIL setup/preflight markers are absent" >&2
        return 1
    }
    [[ -f "$ROOT/.python_path" ]] || { echo "FAIL setup Python marker is absent" >&2; return 1; }
    local verify_python
    verify_python=$(<"$ROOT/.python_path")
    [[ -x $verify_python ]] || { echo "FAIL setup Python is not executable" >&2; return 1; }
    "$verify_python" "$ROOT/verify_bundle.py" >/dev/null || {
        echo "FAIL bundle verification failed; rerun preflight after restoring the bundle" >&2
        return 1
    }
    grep -q '"setup_kind": "bundle_local_venv"' "$ROOT/.setup.ok" || {
        echo "FAIL production submission requires the bundle-local venv" >&2
        return 1
    }
    grep -q '"scf_ready":true\|"scf_ready": true' "$ROOT/.preflight.ok" || {
        echo "FAIL preflight marker is not SCF-ready" >&2
        return 1
    }
    [[ ${SCF_BUNDLE_TEST_MODE:-0} == 0 ]] || { echo "FAIL test mode is forbidden for submission" >&2; return 1; }
    [[ -z ${SCF_TEST_B_EP:-}${SCF_TEST_B_AL:-}${SCF_ALLOW_LOW_B_TEST_TOKEN:-} ]] || {
        echo "FAIL low-B test variables are forbidden for submission" >&2
        return 1
    }
    mkdir -p "$ROOT/job_ids" "${LOG_ROOT:-$ROOT/logs}" "$RESULTS_BASE"
}

persist_partial_job_ids_on_exit() {
    local exit_code=$1 temporary_file=$2 final_file=$3
    trap - EXIT
    if [[ -s $temporary_file ]]; then
        mv -- "$temporary_file" "$final_file"
        echo "PARTIAL_SUBMISSION_IDS_SAVED file=$final_file" >&2
    else
        rm -f -- "$temporary_file"
    fi
    exit "$exit_code"
}

active_submission_guard() {
    local env_file=$1
    local force=$2
    [[ -f $env_file ]] || return 0
    if ! command -v squeue >/dev/null 2>&1; then
        (( force )) && return 0
        echo "FAIL prior job IDs exist and squeue is unavailable; use --force only after manual review" >&2
        return 1
    fi
    local key value
    while IFS='=' read -r key value; do
        [[ $key == *_JOB_ID && $value =~ ^[0-9]+$ ]] || continue
        if [[ -n $(squeue -h -j "$value" 2>/dev/null) ]]; then
            (( force )) && continue
            echo "FAIL active submission already recorded: $key=$value" >&2
            return 1
        fi
    done < "$env_file"
}

configure_qos_args() {
    QOS_ARGS=()
    case ${SCF_LOW_QOS_MODE:-auto} in
        off) ;;
        on) QOS_ARGS=(--qos=low) ;;
        auto)
            if command -v sacctmgr >/dev/null 2>&1 && \
               sacctmgr -nP show qos format=Name 2>/dev/null | cut -d'|' -f1 | grep -qx low; then
                QOS_ARGS=(--qos=low)
            fi
            ;;
        *) echo "FAIL SCF_LOW_QOS_MODE must be auto, on, or off" >&2; return 1 ;;
    esac
}

submit_array() {
    local label=$1 manifest=$2 partition=$3 cpus=$4 memory=$5 walltime=$6 env_tmp=$7
    local count job_id
    count=$(( $(wc -l < "$manifest") - 1 ))
    (( count > 0 )) || return 0
    job_id=$(sbatch --parsable \
        --job-name="$label" --partition="$partition" --cpus-per-task="$cpus" \
        --mem="$memory" --time="$walltime" --array="0-$((count - 1))" \
        --nice=10000 --requeue "${QOS_ARGS[@]}" \
        --output="${LOG_ROOT:-$ROOT/logs}/${label}_%A_%a.out" \
        --error="${LOG_ROOT:-$ROOT/logs}/${label}_%A_%a.err" \
        --export="ALL,BUNDLE_ROOT=$ROOT,TASK_MANIFEST=$manifest,TALENT_DATA_ROOT=$TALENT_DATA_ROOT,RESULTS_BASE=$RESULTS_BASE,SCF_BUNDLE_TEST_MODE=0,SCF_RETRY_INVALID=${SUBMISSION_RETRY_INVALID:-0}" \
        "$ROOT/slurm/tier.sbatch")
    job_id=${job_id%%;*}
    [[ $job_id =~ ^[0-9]+$ ]] || { echo "FAIL invalid parsable job ID: $job_id" >&2; return 1; }
    printf '%s_JOB_ID=%s\n' "$(tr '[:lower:]-' '[:upper:]_' <<<"$label")" "$job_id" >> "$env_tmp"
    echo "SUBMITTED label=$label tasks=$count job_id=$job_id partition=$partition cpus=$cpus mem=$memory time=$walltime"
}
