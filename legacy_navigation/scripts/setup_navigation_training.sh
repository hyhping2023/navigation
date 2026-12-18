#!/usr/bin/env bash
# Keep training dependencies separate from Isaac Sim and recording environments.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
train_venv="${1:-${project_dir}/.venv-train}"
"${PYTHON_BIN:-python3.12}" -m venv "$train_venv"
"$train_venv/bin/python" -m pip install --upgrade pip setuptools wheel
"$train_venv/bin/python" -m pip install torch==2.7.1 torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cu128
DS_BUILD_OPS=0 "$train_venv/bin/python" -m pip install -r "$project_dir/config/navigation_training_requirements.txt"
"$train_venv/bin/python" "$project_dir/scripts/launch_navigation_training.py" --preflight
