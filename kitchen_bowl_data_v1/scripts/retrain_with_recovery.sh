#!/usr/bin/env bash
# Export combined B1 dataset (normal + recovery), retrain, screen fresh seeds,
# then evaluate every model on seeds where the scripted expert succeeds.
set -u -o pipefail
cd /workspace/navigation/kitchen_bowl_data_v1 || exit 1
source /home/ubuntu/isaaclab3-sim62.env >/dev/null 2>&1
LOG=runs/retrain_with_recovery.log
say(){ echo "=== $* $(date -Is)" | tee -a "$LOG"; }

say "EXPORT combined dataset"
args=()
for d in runs/b1_yaw_b runs/b1_yaw_c runs/b1_yaw_d runs/overnight_* runs/cont_b1_* runs/recovery_regrasp_*; do
  [ -d "$d/episodes/B1" ] && args+=(--run "$d")
done
python -m training.b1_pipeline export "${args[@]}" --output training/data/b1_normal_recovery.npz --min-success 300 >> "$LOG" 2>&1
say "EXPORT done"

train(){ python -m training."$1" --dataset training/data/b1_normal_recovery.npz --output training/runs/"$2"/checkpoint.pt --epochs "$3" --hidden "$4" --cpu >> "$LOG" 2>&1; }
say "TRAIN delta_aug"; train b1_delta_aug b1_delta_aug_nr 140 256
say "TRAIN chunk";    train b1_chunk     b1_chunk_nr     100 512
say "TRAIN delta";    train b1_delta_bc  b1_delta_nr     140 256
say "TRAIN state";    train b1_pipeline  b1_state_nr     80  512
cp -f training/runs/b1_delta_aug_nr/checkpoint.pt training/runs/b1_delta_aug/checkpoint.pt
cp -f training/runs/b1_chunk_nr/checkpoint.pt     training/runs/b1_chunk_bc/checkpoint.pt
cp -f training/runs/b1_delta_nr/checkpoint.pt     training/runs/b1_delta_bc/checkpoint.pt
cp -f training/runs/b1_state_nr/checkpoint.pt     training/runs/b1_state_bc/checkpoint.pt
say "CHECKPOINTS installed"

say "SCREEN baseline expert on fresh seeds"
rm -rf runs/screen_fresh
env B1_VARIANT_PROFILE=yaw_only python run_benchmark.py --tasks B1 \
  --seeds 970000 970001 970002 970003 970004 970005 970006 970007 970008 970009 970010 970011 \
  --model "$PWD/policies/b1_expert_variants.py:act" --model-name screen \
  --output runs/screen_fresh --gpus 3 --control-hz 5 --seconds 130 --decisions 650 --settle-seconds 1.0 >> "$LOG" 2>&1
python3 - <<'PY' > /tmp/fresh_seeds.txt
import glob,json
ok=[]
for r in sorted(glob.glob("runs/screen_fresh/episodes/B1/*/result.json")):
    d=json.load(open(r))
    if d["final"]["success"] is True: ok.append(r.split("/")[-2])
print(" ".join(ok))
PY
FS=$(cat /tmp/fresh_seeds.txt)
say "FRESH successful seeds: $FS"

ev(){ rm -rf "runs/$1"; env B1_VARIANT_PROFILE=yaw_only python run_benchmark.py --tasks B1 --seeds $FS \
  --model "policies/$2:act" --model-name "$1" --output "runs/$1" --gpus 3 --control-hz 5 --seconds 130 --decisions 650 --settle-seconds 1.0 >> "$LOG" 2>&1; }
say "EVAL delta_aug"; ev eval_nr_delta_aug b1_delta_aug_hybrid_policy.py
say "EVAL chunk";     ev eval_nr_chunk     b1_chunk_hybrid_policy.py
say "EVAL delta";     ev eval_nr_delta     b1_delta_hybrid_policy.py
say "EVAL state";     ev eval_nr_state     b1_bc_hybrid_policy.py

python3 - <<'PY' | tee -a "$LOG"
import glob,json
for n in ["eval_nr_delta_aug","eval_nr_chunk","eval_nr_delta","eval_nr_state"]:
    ok=tot=0
    for r in glob.glob(f"runs/{n}/episodes/B1/*/result.json"):
        d=json.load(open(r)); tot+=1
        ok += d["final"]["success"] is True
    print(f"RESULT {n}: {ok}/{tot}")
PY
say "ALL DONE"
