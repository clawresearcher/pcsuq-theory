#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ENV_FILE=${1:?usage: collect_accounting.sh JOB_IDS_ENV OUTPUT_PSV}
OUTPUT=${2:?usage: collect_accounting.sh JOB_IDS_ENV OUTPUT_PSV}
command -v sacct >/dev/null 2>&1 || { echo "FAIL sacct is unavailable" >&2; exit 2; }
[[ -f $ENV_FILE ]] || { echo "FAIL job ID file is absent: $ENV_FILE" >&2; exit 2; }
ids=$(awk -F= '$1 ~ /_JOB_ID$/ && $2 ~ /^[0-9]+$/ {print $2}' "$ENV_FILE" | sort -u | paste -sd, -)
[[ -n $ids ]] || { echo "FAIL no parsable job IDs in $ENV_FILE" >&2; exit 2; }
mkdir -p "$(dirname -- "$OUTPUT")"
tmp="$OUTPUT.tmp-$$"

# Slurm installations expose different sacct fields. Probe each field instead of
# making optional columns such as Restarts/Suspended a hard compatibility gate.
candidates=(
    JobIDRaw JobName State Elapsed ElapsedRaw TotalCPU AllocCPUS ReqMem MaxRSS
    NodeList Partition ExitCode Restarts Suspended
)
supported=()
for field in "${candidates[@]}"; do
    if sacct -n -P --units=K -j "$ids" -o "$field" >/dev/null 2>&1; then
        supported+=("$field")
    else
        echo "ACCOUNTING_FIELD_UNAVAILABLE field=$field" >&2
    fi
done
for required in JobIDRaw State Elapsed MaxRSS; do
    [[ " ${supported[*]} " == *" $required "* ]] || {
        echo "FAIL required sacct field is unavailable: $required" >&2
        exit 2
    }
done
fields=$(IFS=,; printf '%s' "${supported[*]}")
header=$(IFS='|'; printf '%s' "${supported[*]}")
printf '%s\n' "$header" > "$tmp"
sacct -n -P --units=K -j "$ids" -o "$fields" >> "$tmp"
mv "$tmp" "$OUTPUT"
maxrss_col=0
for index in "${!supported[@]}"; do
    if [[ ${supported[$index]} == MaxRSS ]]; then
        maxrss_col=$(( index + 1 ))
        break
    fi
done
echo "ACCOUNTING_OK jobs=$ids output=$OUTPUT fields=$fields maxrss_rows=$(awk -F'|' -v c="$maxrss_col" 'NR>1 && c>0 && $c!="" {n++} END{print n+0}' "$OUTPUT")"
