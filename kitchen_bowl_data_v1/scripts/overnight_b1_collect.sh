#!/usr/bin/env bash
# Overnight B1 data generation: three GPU workers, unique seed ranges,
# success-filtered episodes retained for later conversion.
set -u -o pipefail
ROOT=/workspace/navigation/kitchen_bowl_data_v1
cd "$ROOT" || exit 1
source /home/ubuntu/isaaclab3-sim62.env >/dev/null 2>&1

TARGET_SUCCESS="${TARGET_SUCCESS:-500}"
MAX_SECONDS="${MAX_SECONDS:-32400}"   # 9 hours
BATCH="${BATCH:-20}"
START=$(date +%s)
STATUS="$ROOT/overnight_status.json"

count_success(){
  python3 - "$ROOT" <<'PY'
import glob, json, sys
root=sys.argv[1]
ok=0; total=0
for r in glob.glob(root+'/runs/overnight_*/episodes/B1/*/result.json'):
    try:
        d=json.load(open(r))
    except Exception:
        continue
    total += 1
    if d.get('final',{}).get('success') is True:
        ok += 1
print(ok, total)
PY
}

write_status(){
  local ok total elapsed
  read -r ok total <<<"$(count_success)"
  elapsed=$(( $(date +%s) - START ))
  cat > "$STATUS" <<EOF
{"target_success": $TARGET_SUCCESS, "success": $ok, "completed": $total, "elapsed_seconds": $elapsed, "updated_epoch": $(date +%s)}
EOF
}

worker(){
  local name=$1 gpu=$2 seed_base=$3 batch=0
  while true; do
    local ok total elapsed
    read -r ok total <<<"$(count_success)"
    elapsed=$(( $(date +%s) - START ))
    if (( ok >= TARGET_SUCCESS || elapsed >= MAX_SECONDS )); then
      echo "[$name] stopping: success=$ok total=$total elapsed=${elapsed}s"
      return 0
    fi
    local out="runs/overnight_${name}_$(printf '%03d' "$batch")"
    rm -rf "$out"
    local seeds=()
    local i
    for ((i=0; i<BATCH; i++)); do
      seeds+=("$((seed_base + batch*BATCH + i))")
    done
    echo "[$name] batch $batch gpu $gpu seeds ${seeds[0]}..${seeds[-1]} $(date -Is)"
    env B1_VARIANT_PROFILE=yaw_only python run_benchmark.py \
      --tasks B1 --seeds "${seeds[@]}" \
      --model "$ROOT/policies/b1_expert_variants.py:act" \
      --model-name "b1-overnight-$name" --output "$out" --gpus "$gpu" \
      --control-hz 5 --seconds 130 --decisions 650 --settle-seconds 1.0 \
      >> "/tmp/overnight_${name}.log" 2>&1 || echo "[$name] batch $batch exited nonzero"
    batch=$((batch+1))
    write_status
    sleep 2
  done
}

write_status
worker a 3 100000 &
worker b 6 200000 &
worker c 1 300000 &
wait
write_status
echo "overnight collection finished $(date -Is)"
