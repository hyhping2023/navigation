#!/usr/bin/env bash
# From the B1 benchmark host, not a real robot. 65 s × 5 Hz. The base uses the reference controller.
set -eo pipefail
source /home/ubuntu/isaaclab3-sim62.env
work="$(cd "$(dirname "$0")" && pwd)"
cd "$work/../.."
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export MODEL_PATH="$work/models/${1:-rgb-transformer}_${2:-2026}/best.pt"
if [[ "$1" == relative-flow ]]; then
  export MODEL_PATH="$work/relative/flow_${2:-2026}/best.pt"
fi
test -f "$MODEL_PATH"
export B1_VARIANT_PROFILE=yaw_only
id="$(basename "$work")_eval_${1:-rgb-transformer}_${2:-2026}_${3:-970006}"
BENCH_GPU_WAIT_S=90 python -Bu run_benchmark.py --tasks B1 --seeds "${3:-970006}" --model "$work/deploy.py:act" --model-name "$id" --output "runs/$id" --gpus "${4:-6}" --control-hz 5 --seconds 65 --decisions 325 --settle-seconds 1.0
