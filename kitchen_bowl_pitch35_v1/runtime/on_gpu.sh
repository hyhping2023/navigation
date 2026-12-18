#!/usr/bin/env bash
# One remote foreground worker per physical GPU. Shell exits with worker status.
set -eu -o pipefail
probe=0
if [[ "$1" == "--available" ]]; then probe=1; shift; fi
gpu="$1"
case "$gpu" in 0|1|3|4|5|6) ;; *) echo "Excluded GPU: $gpu" >&2; exit 2;; esac
shift
root="$(cd "$(dirname "$0")/.." && pwd)"
wait_seconds="${BENCH_GPU_WAIT_S:-0}"
case "$wait_seconds" in ''|*[!0-9]*) echo "Invalid lock timeout" >&2; exit 2;; esac
deadline=$((SECONDS + wait_seconds))
if (( ! probe )); then
    mkdir -p "$root/runs"
    exec 9>"$root/runs/gpu-$gpu.lock"
    flock -w "$wait_seconds" 9 || { echo "Benchmark worker already owns GPU $gpu" >&2; exit 2; }
fi
while true; do
    row="$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits)"
    IFS=, read -r uuid used free utilization <<< "$row"
    # Some displays reserve ~2 GiB on an otherwise idle 4090. Distinguish
    # that reservation from a resident compute job before using this card.
    if (( free >= 6000 && used <= 19000 && utilization <= 15 )); then
        compute="$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)"
        if [[ -z "$compute" ]]; then break; fi
    fi
    if (( probe )); then exit 2; fi
    if (( SECONDS >= deadline )); then echo "GPU $gpu busy: $row" >&2; exit 2; fi
    sleep 1
done
if (( probe )); then exit 0; fi
source /home/ubuntu/isaaclab3-sim62.env
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PXR_WORK_THREAD_LIMIT=6
echo "Worker $$ physical GPU $gpu: $row" >&2
exec python -u "$@" --device cpu '--kit_args=--/renderer/multiGpu/enabled=false --/renderer/multiGpu/activeCudaGpus=0, --/plugins/carb.tasking.plugin/threadCount=6'
