#!/usr/bin/env bash
set -u -o pipefail
cd /workspace/navigation/kitchen_bowl_data_v1 || exit 1
source /home/ubuntu/isaaclab3-sim62.env >/dev/null 2>&1
D=training/data/b1_all_381.npz
run(){
  name="$1"; shift
  echo "=== $name START $(date -Is) ==="
  "$@" > "/tmp/train_${name}.log" 2>&1
  code=$?
  echo "=== $name EXIT $code $(date -Is) ==="
}
run delta python -m training.b1_delta_bc --dataset "$D" --output training/runs/b1_delta_380/checkpoint.pt --epochs 140 --hidden 256 --cpu
run delta_aug python -m training.b1_delta_aug --dataset "$D" --output training/runs/b1_delta_aug_380/checkpoint.pt --epochs 140 --hidden 256 --cpu
run chunk python -m training.b1_chunk --dataset "$D" --output training/runs/b1_chunk_380/checkpoint.pt --epochs 100 --hidden 512 --cpu
echo "ALL DONE $(date -Is)"
