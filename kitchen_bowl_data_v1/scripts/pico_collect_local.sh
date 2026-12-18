#!/usr/bin/env bash
# Expose the Pico WebXR collector to the headset through the laptop's LAN and SSH tunnel.
set -euo pipefail
local_port="${PICO_HTTPS_PORT:-8768}"
tunnel_port="${KITCHEN_TELEOP_PORT:-8767}"
case "$local_port:$tunnel_port" in *[!0-9:]*) echo 'Ports must be numeric' >&2; exit 2;; esac
if (( local_port < 1024 || local_port > 65535 || tunnel_port < 1024 || tunnel_port > 65535 )); then echo 'Ports must be between 1024 and 65535' >&2; exit 2; fi
lan_ip="$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)"
if [[ -z "$lan_ip" ]]; then echo 'Connect this computer to Wi-Fi or Ethernet first' >&2; exit 2; fi
cert_dir="${TMPDIR:-/tmp}/kitchen-pico-tls"
mkdir -p "$cert_dir"
openssl req -x509 -newkey rsa:2048 -sha256 -nodes -days 14 \
  -keyout "$cert_dir/server.key" -out "$cert_dir/server.crt" \
  -subj "/CN=$lan_ip" -addext "subjectAltName=IP:$lan_ip" >/dev/null 2>&1
chmod 600 "$cert_dir/server.key"
ssh_pid=''
cleanup(){ [[ -z "$ssh_pid" ]] || kill "$ssh_pid" 2>/dev/null || true; }
trap cleanup EXIT INT TERM
# keyboard_collect.sh may already be forwarding this port. Reuse it to avoid
# colliding with a second SSH local-forward listener.
if ! curl -fsS --max-time 1 "http://127.0.0.1:$tunnel_port/tasks" >/dev/null 2>&1; then
  ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
    -L "127.0.0.1:$tunnel_port:127.0.0.1:$tunnel_port" fyp &
  ssh_pid=$!
  for _ in {1..40}; do
    if curl -fsS --max-time 1 "http://127.0.0.1:$tunnel_port/tasks" >/dev/null 2>&1; then break; fi
    if ! kill -0 "$ssh_pid" 2>/dev/null; then echo 'SSH tunnel failed; check the fyp connection' >&2; exit 1; fi
    sleep .25
  done
fi
curl -fsS --max-time 2 "http://127.0.0.1:$tunnel_port/tasks" >/dev/null || { echo 'Collector is unavailable through SSH. Start it with scripts/keyboard_collect.sh first.' >&2; exit 1; }
echo "Pico Browser 打开 https://$lan_ip:$local_port/pico"
echo '电脑与头显需连接同一局域网。首次访问请在 Pico Browser 确认临时自签名证书。'
python3 scripts/pico_proxy.py --host 0.0.0.0 --port "$local_port" \
  --upstream "http://127.0.0.1:$tunnel_port" --cert "$cert_dir/server.crt" --key "$cert_dir/server.key"
