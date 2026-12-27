#!/usr/bin/env bash
# Reproducible launcher for TVWLA-Harness (offline vision service + sim.tools/1 WebSocket server).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${TVWLA_PYTHON:-python3}"
VISION_GPU="${TVWLA_VISION_GPU:-0}"
VISION_PORT="${TVWLA_VISION_PORT:-18983}"
WS_HOST="${TVWLA_WS_HOST:-127.0.0.1}"
WS_PORT="${TVWLA_WS_PORT:-8000}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TVWLA_VISION_URLS="http://127.0.0.1:${VISION_PORT}"

VISION_PID=""
cleanup() {
  if [[ -n "$VISION_PID" ]]; then
    kill "$VISION_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if ! curl -sf --noproxy '*' "http://127.0.0.1:${VISION_PORT}/health" >/dev/null 2>&1; then
  echo "[TVWLA-Harness] starting offline vision_server on GPU ${VISION_GPU} port ${VISION_PORT}..."
  CUDA_VISIBLE_DEVICES="${VISION_GPU}" "${PYTHON_BIN}" "${HERE}/vision_server.py" \
    --host 127.0.0.1 --port "${VISION_PORT}" &
  VISION_PID=$!
  for _ in $(seq 1 90); do
    if curl -sf --noproxy '*' "http://127.0.0.1:${VISION_PORT}/health" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  curl -sf --noproxy '*' "http://127.0.0.1:${VISION_PORT}/health" >/dev/null
fi

exec "${PYTHON_BIN}" "${HERE}/ws_server.py" --host "${WS_HOST}" --port "${WS_PORT}"
