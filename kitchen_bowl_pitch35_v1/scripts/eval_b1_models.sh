#!/usr/bin/env bash
set -u -o pipefail
cd /workspace/navigation/kitchen_bowl_data_v1 || exit 1
source /home/ubuntu/isaaclab3-sim62.env >/dev/null 2>&1
mkdir -p training/runs/b1_state_bc training/runs/b1_delta_bc training/runs/b1_delta_aug training/runs/b1_chunk_bc
cp -f training/runs/b1_state_380/checkpoint.pt training/runs/b1_state_bc/checkpoint.pt
cp -f training/runs/b1_delta_380/checkpoint.pt training/runs/b1_delta_bc/checkpoint.pt
cp -f training/runs/b1_delta_aug_380/checkpoint.pt training/runs/b1_delta_aug/checkpoint.pt
cp -f training/runs/b1_chunk_380/checkpoint.pt training/runs/b1_chunk_bc/checkpoint.pt
run_one(){
  name="$1"; model="$2"; gpu=3; seed=900000
  rm -rf "runs/$name"
  echo "=== $name START $(date -Is) ==="
  python run_benchmark.py --tasks B1 --seeds "$seed" --model "$model" \
    --model-name "$name" --output "runs/$name" --gpus "$gpu" \
    --control-hz 5 --seconds 130 --decisions 650 --settle-seconds 1.0 \
    > "/tmp/${name}.log" 2>&1
  echo "=== $name EXIT $? $(date -Is) ==="
}
run_one eval_state_bc_expertbase policies/b1_bc_hybrid_policy.py:act
run_one eval_delta_hybrid policies/b1_delta_hybrid_policy.py:act
run_one eval_delta_aug_hybrid policies/b1_delta_aug_hybrid_policy.py:act
run_one eval_chunk_hybrid policies/b1_chunk_hybrid_policy.py:act
run_one eval_scripted_reference policies/b1_expert_variants.py:act
echo "ALL EVALS DONE $(date -Is)"
