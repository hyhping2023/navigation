#!/usr/bin/env bash
# Continue B1 scripted data collection on one GPU until total useful successes >= TARGET.
set -u -o pipefail
ROOT=/workspace/navigation/kitchen_bowl_data_v1
cd "$ROOT" || exit 1
source /home/ubuntu/isaaclab3-sim62.env >/dev/null 2>&1
TARGET_SUCCESS="${TARGET_SUCCESS:-500}"
MAX_SECONDS="${MAX_SECONDS:-86400}"
BATCH="${BATCH:-20}"
GPU="${GPU:-1}"
SEED_BASE="${SEED_BASE:-400000}"
START=$(date +%s)
STATUS="$ROOT/continuation_status.json"

count_success(){
  python3 - "$ROOT" <<'PY'
import glob,json,sys
root=sys.argv[1]
patterns=[
 root+'/runs/b1_yaw_b/episodes/B1/*/result.json',
 root+'/runs/b1_yaw_c/episodes/B1/*/result.json',
 root+'/runs/b1_yaw_d/episodes/B1/*/result.json',
 root+'/runs/overnight_*/episodes/B1/*/result.json',
 root+'/runs/cont_b1_*/episodes/B1/*/result.json',
]
ok=0; total=0
for pat in patterns:
 for r in glob.glob(pat):
  try:d=json.load(open(r))
  except Exception:continue
  total+=1
  if d.get('final',{}).get('success') is True:ok+=1
print(ok,total)
PY
}

write_status(){
  local ok total elapsed
  read -r ok total <<<"$(count_success)"
  elapsed=$(( $(date +%s) - START ))
  cat > "$STATUS" <<EOF
{"target_success": $TARGET_SUCCESS, "success": $ok, "completed": $total, "elapsed_seconds": $elapsed, "gpu": $GPU, "updated_epoch": $(date +%s)}
EOF
}

write_status
batch=0
while true; do
  ok=0; total=0; elapsed=0
  read -r ok total <<<"$(count_success)"
  elapsed=$(( $(date +%s) - START ))
  if (( ok >= TARGET_SUCCESS )); then
    echo "target reached: success=$ok total=$total"
    break
  fi
  if (( elapsed >= MAX_SECONDS )); then
    echo "time limit reached: success=$ok total=$total"
    break
  fi
  out="runs/cont_b1_$(printf '%03d' "$batch")"
  rm -rf "$out"
  seeds=()
  for ((i=0; i<BATCH; i++)); do
    seeds+=("$((SEED_BASE + batch*BATCH + i))")
  done
  echo "batch $batch gpu $GPU seeds ${seeds[0]}..${seeds[-1]} $(date -Is)"
  env B1_VARIANT_PROFILE=yaw_only python run_benchmark.py \
    --tasks B1 --seeds "${seeds[@]}" \
    --model "$ROOT/policies/b1_expert_variants.py:act" \
    --model-name "b1-continuation" --output "$out" --gpus "$GPU" \
    --control-hz 5 --seconds 130 --decisions 650 --settle-seconds 1.0 \
    >> /tmp/cont_b1_collect.log 2>&1 || echo "batch $batch exited nonzero"
  batch=$((batch+1))
  write_status
  sleep 2
done
write_status
echo "continuation collection finished $(date -Is)"
