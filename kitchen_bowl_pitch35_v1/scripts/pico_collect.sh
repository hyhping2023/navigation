#!/usr/bin/env bash
# Launch the Pico WebXR page over the lab LAN using an ephemeral self-signed TLS cert.
set -euo pipefail
port="${PICO_TELEOP_PORT:-8768}"
case "$port" in ''|*[!0-9]*) echo 'PICO_TELEOP_PORT must be a number' >&2; exit 2;; esac
if (( port < 1024 || port > 65535 )); then echo 'Choose a port between 1024 and 65535' >&2; exit 2; fi
cd /workspace/navigation/kitchen_bowl_staging
source /home/ubuntu/isaaclab3-sim62.env
ip="$(hostname -I | awk '{print $1}')"
if [[ -z "$ip" ]]; then echo 'Could not determine the server LAN address' >&2; exit 2; fi
cert_dir="/tmp/kitchen-pico-tls-$(id -u)"
mkdir -p "$cert_dir"
openssl req -x509 -newkey rsa:2048 -sha256 -nodes -days 14 \
  -keyout "$cert_dir/server.key" -out "$cert_dir/server.crt" \
  -subj "/CN=$ip" -addext "subjectAltName=IP:$ip"
chmod 600 "$cert_dir/server.key"
echo "Pico 4 Ultra 浏览器打开 https://$ip:$port/pico"
echo '首次访问需在 Pico Browser 中确认这个临时自签名证书。头显和服务器需处于同一局域网。'
exec python -Bu -m kitchen_eval.teleop --host 0.0.0.0 --port "$port" \
  --tls-cert "$cert_dir/server.crt" --tls-key "$cert_dir/server.key"
