#!/usr/bin/env bash
set -euo pipefail

project=$(cd "$(dirname "$0")" && pwd)
: "${WAN_ROOT:?Set WAN_ROOT to your Wan vLLM-Omni deployment}"
: "${WAN_GPU:?Set WAN_GPU to an available GPU UUID}"
out=$(realpath -m "${1:?Pass a new output directory}")
shift
mkdir -p "$(dirname "$out")"
mkdir "$out"
exec 9>"${WANSERVE_LOCK_PATH:-$project/.gpu.lock}"
flock -n 9
nvidia-smi -i "$WAN_GPU" --query-gpu=name,uuid,driver_version,memory.free,utilization.gpu --format=csv > "$out/gpu.csv"
read -r free < <(nvidia-smi -i "$WAN_GPU" --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 65000 )); then
    echo "Selected GPU has only $free MiB available" >&2
    exit 1
fi
python="$WAN_ROOT/.venv/bin/python"
site=$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
overlay="$out/overlay"
mkdir "$overlay"
cp -a "$site/vllm_omni" "$overlay/"
(
    cd "$overlay"
    git apply "$project/patches/flash-dense-cross-attention.patch" "$project/patches/wan-step-execution.patch"
    if [[ "${1:-}" == "--mixed" ]]; then
        git apply "$project/patches/wan-mixed.patch"
        "$python" "$project/install_memory_probe.py"
    fi
)
compat="$WAN_ROOT/cuda-compat-12-9/usr/local/cuda-12.9/compat"
if [[ -d "$compat" ]]; then
    export LD_LIBRARY_PATH="$compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export PYTHONPATH="$overlay:$project${PYTHONPATH:+:$PYTHONPATH}"
# vLLM 0.20.2 expects an integer ordinal in CUDA_VISIBLE_DEVICES.
ordinal=$(nvidia-smi --query-gpu=pci.bus_id,uuid --format=csv,noheader | sort -k1,1 | awk -v uuid="$WAN_GPU" '$2 == uuid { print NR - 1 }')
test -n "$ordinal"
export CUDA_VISIBLE_DEVICES="$ordinal" CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_BATCH_INVARIANT=1
if [[ "${1:-}" == "--mixed" ]]; then
    shift
    unset WANSERVE_AUDIT
    export WANSERVE_MIXED=1 WANSERVE_MEMORY="$out/memory.jsonl"
    exec "$python" -u "$project/mixed.py" --wan-root "$WAN_ROOT" --out "$out" "$@" > "$out/run.log" 2>&1
elif [[ "${1:-}" != "--timed" ]]; then
    mkdir "$out/tensors"
    export WANSERVE_AUDIT="$out/tensors"
else
    unset WANSERVE_AUDIT
fi
exec "$python" -u "$project/bench.py" --wan-root "$WAN_ROOT" --out "$out" "$@" > "$out/run.log" 2>&1
