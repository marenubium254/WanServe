#!/usr/bin/env bash
set -euo pipefail

project=$(cd "$(dirname "$0")" && pwd)
workspace=$(realpath "${WANSERVE_WORKSPACE:-$project}")
name=${1:?Specify a new formal run name}
if [[ ! "$name" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "Use a run name with letters, digits, underscores or hyphens" >&2
    exit 2
fi
job="$workspace/$name-job"
run="$workspace/runs/$name"
mkdir -p "$job"
export WANSERVE_LOCK_PATH="$workspace/.gpu.lock"

on_exit() {
    local status=$?
    printf '%s\n' "$status" > "$job/exit-code"
    date -Is > "$job/finished-at"
}
trap on_exit EXIT
date -Is > "$job/started-at"
bash "$project/run.sh" "$run" --mixed --count 100 --loads 0.5 0.8 --seeds 42 123 314
"$WAN_ROOT/.venv/bin/python" "$project/formal_report.py" "$run" --workspace "$workspace"
