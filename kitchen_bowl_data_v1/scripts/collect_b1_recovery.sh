#!/usr/bin/env bash
# Generate B1 recovery demonstrations automatically and keep only 2/2 successes.
set -u -o pipefail
ROOT=/workspace/navigation/kitchen_bowl_data_v1
cd "$ROOT" || exit 1
source /home/ubuntu/isaaclab3-sim62.env >/dev/null 2>&1
MODE="${MODE:-regrasp}"
GPU="${GPU:-3}"
SEED_BASE="${SEED_BASE:-960000}"
BATCH="${BATCH:-10}"
BATCHES="${BATCHES:-20}"
LABELS="$ROOT/runs/recovery_labels.json"
[ -f "$LABELS" ] || echo '{}' > "$LABELS"

for ((b=0; b<BATCHES; b++)); do
  out="runs/recovery_${MODE}_$(printf '%03d' "$b")"
  rm -rf "$out"
  seeds=()
  for ((i=0; i<BATCH; i++)); do seeds+=("$((SEED_BASE + b*BATCH + i))"); done
  echo "batch $b mode $MODE seeds ${seeds[0]}..${seeds[-1]} $(date -Is)"
  env B1_VARIANT_PROFILE=yaw_only B1_RECOVERY_MODE="$MODE" python run_benchmark.py \
    --tasks B1 --seeds "${seeds[@]}" \
    --model "$ROOT/policies/b1_recovery_expert.py:act" \
    --model-name "b1-recovery-$MODE" --output "$out" --gpus "$GPU" \
    --control-hz 5 --seconds 150 --decisions 750 --settle-seconds 1.0 \
    >> "/tmp/recovery_${MODE}.log" 2>&1 || echo "batch $b exited nonzero"
  python3 - "$LABELS" "$out" "$MODE" <<'PY'
import json,sys
path,out,mode=sys.argv[1],sys.argv[2],sys.argv[3]
d=json.load(open(path));d[out]={"recovery_mode":mode,"failure":"miss_grasp_then_retry" if mode=="regrasp" else "mis_dock_then_redock"}
json.dump(d,open(path,"w"),indent=1,sort_keys=True)
PY
  python3 - "$ROOT" <<'PY'
import glob,json,sys
root=sys.argv[1];ok=total=0
for r in glob.glob(root+"/runs/recovery_*/episodes/B1/*/result.json"):
    try:d=json.load(open(r))
    except Exception:continue
    total+=1
    if d.get("final",{}).get("success") is True:ok+=1
json.dump({"success":ok,"completed":total},open(root+"/recovery_status.json","w"))
print(f"recovery total success {ok}/{total}")
PY
  sleep 2
done
echo "recovery generation finished $(date -Is)"
