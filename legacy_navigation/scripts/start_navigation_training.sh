#!/usr/bin/env bash
# Start the formal four-GPU run in the background from a GPU-enabled terminal.
set -euo pipefail

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
run_dir="$project_dir/outputs/training/rgbd_gru_zero2_run1"
train_python="$project_dir/.venv-train/bin/python"
resume_args=()
while (($#)); do
    case "$1" in
        --run-dir)
            [[ $# -ge 2 && -n "$2" ]] || { echo "--run-dir requires a path" >&2; exit 2; }
            run_dir="$2"
            shift 2
            ;;
        --resume)
            resume_args=(--resume latest)
            shift
            ;;
        --python)
            [[ $# -ge 2 && -n "$2" ]] || { echo "--python requires an executable path" >&2; exit 2; }
            train_python="$(realpath -m -- "$2")"
            shift 2
            ;;
        -h|--help)
            echo "Usage: bash scripts/start_navigation_training.sh [--python PATH] [--run-dir PATH] [--resume]"
            echo "Defaults: GPUs 0,1,2,3; ZeRO-2; BF16; 50 epochs; effective batch 64."
            echo "CUDA_VISIBLE_DEVICES and PYTHON_BIN can override the GPU list and setup Python."
            echo "--python uses an existing environment directly, including a conda train environment."
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
cd -- "$project_dir"
run_dir="$(realpath -m -- "$run_dir")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

if ! nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv; then
    echo "Training was not started: NVIDIA devices are unavailable in this environment." >&2
    echo "Run this script in a terminal with four GPUs exposed." >&2
    exit 1
fi
if [[ ! -x "$train_python" ]]; then
    if [[ "$train_python" != "$project_dir/.venv-train/bin/python" ]]; then
        echo "Training was not started: Python executable does not exist: $train_python" >&2
        exit 1
    fi
    if ! command -v "${PYTHON_BIN:-python3.12}" >/dev/null; then
        echo "Training was not started: install Python 3.12 or set PYTHON_BIN to its executable." >&2
        exit 1
    fi
fi
if [[ ${#resume_args[@]} -eq 0 && -d "$run_dir" ]] && \
    [[ -n "$(find "$run_dir" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "Training was not started: run directory is nonempty; use --resume or a new --run-dir." >&2
    exit 1
fi
if [[ ${#resume_args[@]} -gt 0 && ! -f "$run_dir/checkpoints/latest.json" ]]; then
    echo "Training was not started: no committed latest checkpoint in $run_dir." >&2
    exit 1
fi

# Keep launcher files outside run_dir; the trainer requires an empty new run.
log_dir="$project_dir/outputs/training_logs"
mkdir -p -- "$log_dir"
run_key="$(printf '%s' "$run_dir" | sha256sum | cut -c1-12)"
log_prefix="$log_dir/$(basename -- "$run_dir")-$run_key"
exec 9>"$log_prefix.lock"
flock -n 9 || { echo "A launcher for this run is already active." >&2; exit 1; }
log_path="$log_prefix-$(date +%Y%m%d_%H%M%S).log"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$project_dir/outputs/.cache/pip}"
export TORCH_HOME="${TORCH_HOME:-$project_dir/outputs/.cache/torch}"
export PYTHONUNBUFFERED=1

# FD 9 stays open in the launcher to hold the per-run lock until it exits.
nohup setsid bash -c '
    set -euo pipefail
    project_dir="$1"
    run_dir="$2"
    train_python="$3"
    shift 3
    cd -- "$project_dir"
    printf "Training launcher started with Python: %s\n" "$train_python"
    if [[ ! -x "$train_python" ]]; then
        bash scripts/setup_navigation_training.sh
    fi
    export PATH="$(dirname -- "$train_python"):$PATH"
    "$train_python" -c "import torch; n = torch.cuda.device_count(); print(f\"Visible CUDA devices: {n}\", flush=True); assert n >= 4, f\"Four GPU ranks requested, only {n} visible\""
    "$train_python" scripts/launch_navigation_training.py \
        --nproc-per-node 4 --strategy zero2 --run-dir "$run_dir" --preflight
    exec "$train_python" scripts/launch_navigation_training.py \
        --nproc-per-node 4 --strategy zero2 --run-dir "$run_dir" "$@"
' navigation-training "$project_dir" "$run_dir" "$train_python" "${resume_args[@]}" \
    >"$log_path" 2>&1 </dev/null &
launcher_pid=$!
printf '%s\n' "$launcher_pid" >"$log_prefix.pid"
for ((attempt=0; attempt<50; attempt++)); do
    [[ -s "$log_path" ]] && break
    kill -0 "$launcher_pid" 2>/dev/null || { cat "$log_path"; exit 1; }
    sleep 0.1
done
printf 'Background launcher PID: %s\nLog: %s\nRun: %s\n' "$launcher_pid" "$log_path" "$run_dir"
echo "Dependencies and preflight run first; training progress appears in run_dir/metrics.jsonl."
