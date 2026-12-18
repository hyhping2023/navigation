#!/usr/bin/env bash
# Start the collector on fyp and forward its loopback web interface to this machine.
set -euo pipefail
port="${KITCHEN_TELEOP_PORT:-8767}"
case "$port" in ''|*[!0-9]*) echo 'KITCHEN_TELEOP_PORT must be a number' >&2; exit 2;; esac
if (( port < 1024 || port > 65535 )); then echo 'Choose a port between 1024 and 65535' >&2; exit 2; fi
if [[ -f /home/ubuntu/isaaclab3-sim62.env ]]; then
    cd /workspace/navigation/kitchen_bowl_staging
    source /home/ubuntu/isaaclab3-sim62.env
    if python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:$port/state', timeout=2)" 2>/dev/null; then
        echo "键盘采集服务已在运行，复用端口 $port。"
        exec sleep infinity
    fi
    exec python -Bu -m kitchen_eval.teleop --port "$port"
fi
echo "浏览器打开 http://127.0.0.1:${port}，Ctrl+C 关闭服务。"
exec ssh -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
    -L "127.0.0.1:$port:127.0.0.1:$port" fyp \
    "cd /workspace/navigation/kitchen_bowl_staging && source /home/ubuntu/isaaclab3-sim62.env && if python -c \"from urllib.request import urlopen; urlopen('http://127.0.0.1:$port/state', timeout=2)\" 2>/dev/null; then echo '复用已运行的键盘采集服务'; exec sleep infinity; else exec python -Bu -m kitchen_eval.teleop --port $port; fi"
