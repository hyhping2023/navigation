#!/usr/bin/env bash
set -eu -o pipefail
gpu="$1"; attempt="$2"; shift 2
cd "$(dirname "$0")/.."
dir="runs/$attempt"
mkdir "$dir"
printf '%q ' "$gpu" "$@" > "$dir/worker-command.txt"
printf '\n' >> "$dir/worker-command.txt"
export BENCH_OUTPUT="$dir"
nohup bash -c 'set +e; bash runtime/on_gpu.sh "$@"; ec=$?; echo "$ec" > "$BENCH_OUTPUT/exit.code"; exit "$ec"' -- "$gpu" "$@" >"$dir/worker.log" 2>&1 </dev/null &
echo "$!" > "$dir/worker.pid"
echo "$dir $!"
