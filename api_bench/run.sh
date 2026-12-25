#!/usr/bin/env bash
set -euo pipefail

bench=$(cd "$(dirname "$0")" && pwd)
project=$(dirname "$bench")
: "${WAN_ROOT:?Set WAN_ROOT}"
: "${WAN_GPU:?Set WAN_GPU to a free GPU UUID}"
out=$(realpath -m "${1:?Specify a new output directory}")
shift
port=${WANSERVE_API_PORT:-18091}
export WANSERVE_API_POLICY=${WANSERVE_API_POLICY:-request-fifo}
case "$WANSERVE_API_POLICY" in request-fifo|short-first) ;; *) exit 2 ;; esac
trace="$project/results/formal-20261223/load-0.8-seed-42/trace.json"
mkdir -p "$(dirname "$out")"
mkdir "$out"
exec 9>"$project/.gpu.lock"
flock -n 9
read -r free < <(nvidia-smi -i "$WAN_GPU" --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 65000 )); then
    echo "Selected GPU has only $free MiB free" >&2
    exit 1
fi
nvidia-smi -i "$WAN_GPU" --query-gpu=name,uuid,driver_version,memory.free --format=csv > "$out/gpu.csv"
python="$WAN_ROOT/.venv/bin/python"
site=$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
mkdir "$out/overlay"
cp -a "$site/vllm_omni" "$out/overlay/"
(
    cd "$out/overlay"
    git apply "$project/patches/flash-dense-cross-attention.patch" "$project/patches/wan-step-execution.patch"
    git apply "$project/patches/wan-mixed.patch"
    "$python" "$bench/install_probe.py" vllm_omni
)
ordinal=$(nvidia-smi --query-gpu=pci.bus_id,uuid --format=csv,noheader | sort -k1,1 | awk -v uuid="$WAN_GPU" '$2 == uuid { print NR - 1 }')
test -n "$ordinal"
compat="$WAN_ROOT/cuda-compat-12-9/usr/local/cuda-12.9/compat"
if [[ -d "$compat" ]]; then
    export LD_LIBRARY_PATH="$compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export PYTHONPATH="$out/overlay:$bench:$project${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$ordinal" CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 VLLM_BATCH_INVARIANT=1
export WANSERVE_MIXED=1 WANSERVE_API_EVENTS="$out/server-events.jsonl"
unset WANSERVE_AUDIT
cp "$trace" "$out/trace.json"
cp "$(dirname "$trace")/request-fifo/"{summary.json,requests.csv} "$out/"
mv "$out/summary.json" "$out/engine-summary.json"
mv "$out/requests.csv" "$out/engine-requests.csv"

"$WAN_ROOT/.venv/bin/vllm" serve "$WAN_ROOT/converted" --omni --host 127.0.0.1 --port "$port" --served-model-name wan-bench --model-class-name WanPipeline --dtype bfloat16 --enable-cpu-offload --enforce-eager --flow-shift 5.0 --max-num-seqs 1 --stage-init-timeout 600 > "$out/server.log" 2>&1 &
server_pid=$!
cleanup() {
    kill -TERM "$server_pid" 2>/dev/null || :
    wait "$server_pid" 2>/dev/null || :
}
trap cleanup EXIT
for attempt in $(seq 1 180); do
    if ! kill -0 "$server_pid" 2>/dev/null; then
        tail -60 "$out/server.log" >&2
        exit 1
    fi
    if curl --silent --fail --max-time 2 "http://127.0.0.1:$port/health" >/dev/null; then
        "$python" -u "$bench/replay.py" "$out" --reference "$WAN_ROOT/compare-320x192-17f-8step" --port "$port" --policy "$WANSERVE_API_POLICY" "$@" > "$out/client.log" 2>&1
        exit
    fi
    sleep 3
done
echo 'API failed to become ready before the wait expired' >&2
exit 1
