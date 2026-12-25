#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PORT=${PORT:-5050}
export BIOBRAIN_BIN=${BIOBRAIN_BIN:-$PWD/build/biobrain}
export BIO_SOUL=${BIO_SOUL:-$PWD/soul}
export BIO_FEED=${BIO_FEED:-$PWD/data/feed}
export BIO_VOICE=${BIO_VOICE:-$PWD/static/reply.wav}
mkdir -p static
if [ -z "${BIO_ACCESS_TOKEN:-}" ]; then
  BIO_ACCESS_TOKEN=$(python3 -c "import secrets; print(secrets.token_urlsafe(24))")
fi
export BIO_ACCESS_TOKEN
pkill -f colab_chat_server.py 2>/dev/null || true
nohup python3 scripts/colab_chat_server.py > server.log 2>&1 &
sleep 2
curl -s "http://127.0.0.1:$PORT/health" || true
echo
if ! command -v cloudflared >/dev/null 2>&1; then
  (wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared) 2>/dev/null || \
  (curl -sL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -o /usr/local/bin/cloudflared && chmod +x /usr/local/bin/cloudflared) 2>/dev/null || true
fi
if command -v cloudflared >/dev/null 2>&1; then
  pkill -f "cloudflared tunnel" 2>/dev/null || true
  nohup cloudflared tunnel --url "http://localhost:$PORT" --no-autoupdate > tunnel.log 2>&1 &
  for i in $(seq 1 30); do
    URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' tunnel.log | head -1 || true)
    if [ -n "${URL:-}" ]; then echo "PUBLIC_URL=$URL/?key=$BIO_ACCESS_TOKEN"; exit 0; fi
    sleep 1
  done
  echo "tunnel did not report a URL; see tunnel.log"
  tail -5 tunnel.log || true
fi
echo "no tunnel; open a local port forward or use the Colab proxy on port $PORT, then add ?key=$BIO_ACCESS_TOKEN"
