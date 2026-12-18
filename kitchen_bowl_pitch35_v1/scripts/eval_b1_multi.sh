#!/usr/bin/env bash
set -u -o pipefail
cd /workspace/navigation/kitchen_bowl_data_v1 || exit 1
source /home/ubuntu/isaaclab3-sim62.env >/dev/null 2>&1
run_batch(){
  name="$1"; model="$2"; shift 2
  rm -rf "runs/$name"
  echo "=== $name START $(date -Is) ==="
  python run_benchmark.py --tasks B1 --seeds 900001 900002 900003 900004 \
    --model "$model" --model-name "$name" --output "runs/$name" --gpus 3 \
    --control-hz 5 --seconds 130 --decisions 650 --settle-seconds 1.0 \
    > "/tmp/${name}.log" 2>&1
  echo "=== $name EXIT $? $(date -Is) ==="
}
run_batch eval_state_bc_multi policies/b1_bc_hybrid_policy.py:act
run_batch eval_expert_multi policies/b1_expert_variants.py:act
echo "MULTI EVALS DONE $(date -Is)"
