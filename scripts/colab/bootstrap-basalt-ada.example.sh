#!/usr/bin/env bash
# Standalone Google Colab L4 bootstrap script for Basalt-Ada + Qwen4-35B-A3B NVFP4
# Usage (over `colab ssh -s <session> -- bash -s` or inside a Colab shell):
#   COLAB_API_KEY="your-random-key" bash bootstrap-basalt-ada.example.sh
set -euo pipefail

BASALT_ADA_URL="${BASALT_ADA_URL:-https://github.com/KurrynDev13/Basalt-Ada/releases/download/v0.10.0-ada.2/basalt-v0.10.0-ada.2-linux-x64.tar.gz}"
PACK_REPO="${PACK_REPO:-jesdga/Qwen4-35B-A3B-Basalt}"
PACK_FILE="${PACK_FILE:-Qwen4-35B-A3B-NVFP4.basalt}"
MODEL_ALIAS="${MODEL_ALIAS:-qwen4}"
BIND_PORT="${BIND_PORT:-18080}" # Note: Colab VM already uses 127.0.0.1:8080
EXPERT_PROFILE_SAVE="${EXPERT_PROFILE_SAVE:-/content/qwen4-l4.prof}"
COLAB_API_KEY="${COLAB_API_KEY:-}"

mkdir -p /content/basalt-ada /content/model-basalt

# 1. Install Basalt-Ada release archive
BASALT_BIN="$(find /content/basalt-ada -type f -name basalt -executable 2>/dev/null | head -n1 || true)"
if [ -z "$BASALT_BIN" ]; then
  curl -fsSL "$BASALT_ADA_URL" -o /content/basalt-ada.tar.gz
  tar -xzf /content/basalt-ada.tar.gz -C /content/basalt-ada
  rm -f /content/basalt-ada.tar.gz
  BASALT_BIN="$(find /content/basalt-ada -type f -name basalt -executable 2>/dev/null | head -n1 || true)"
fi
if [ -z "$BASALT_BIN" ] || [ ! -x "$BASALT_BIN" ]; then
  echo "ERROR: basalt binary not found after extraction" >&2
  exit 1
fi
BASALT_DIR="$(dirname "$(dirname "$BASALT_BIN")")"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader > /content/basalt.log 2>&1 || true
"$BASALT_BIN" --version >> /content/basalt.log 2>&1 || true

# 2. Download .basalt model pack via huggingface_hub if missing
PACK_PATH="/content/model-basalt/${PACK_FILE}"
if [ ! -s "$PACK_PATH" ]; then
  python3 - "$PACK_REPO" "$PACK_FILE" "/content/model-basalt" <<'PY'
import sys
from huggingface_hub import hf_hub_download
repo_id, filename, local_dir = sys.argv[1], sys.argv[2], sys.argv[3]
path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=local_dir)
print(f"Downloaded pack: {path}")
PY
fi

# 3. Write Basalt v2 config (tuned for L4 24GB VRAM / 53GB host RAM, no swap)
# WARNING: Do NOT raise conversation-cache-mib above 16384 on Colab L4 (OOM risk).
cat <<EOF > /content/basalt-colab.json
{
  "version": 2,
  "models": [
    {
      "model": "${PACK_PATH}",
      "alias": "${MODEL_ALIAS}",
      "gpu": 0,
      "kv": "nvfp4",
      "max-context": 262144,
      "max-running": 2,
      "drafter": "dflash2",
      "ple-io": "ram",
      "vision": "dynamic",
      "expert-profile-save": "${EXPERT_PROFILE_SAVE}",
      "conversation-cache-mib": 16384,
      "conversation-cache-slots": 24,
      "conversation-cache-min-tokens": 8192,
      "conversation-cache-eviction": "lru",
      "reasoning-budget-tokens": 8192,
      "reasoning-wrap-up": "bare",
      "thinking-max-codeblocks": 8,
      "fit-max-tokens": true
    }
  ],
  "server": {
    "host": "127.0.0.1",
    "port": ${BIND_PORT},
    "force-call-on-reopen": true
  }
}
EOF

# 4. Write API key file with 0600 permissions (avoid leaking secret in argv/ps)
EXTRA_ARGS=()
if [ -n "$COLAB_API_KEY" ]; then
  (
    umask 077
    printf '%s' "$COLAB_API_KEY" > /content/basalt-api-key
  )
  chmod 600 /content/basalt-api-key
  EXTRA_ARGS=(--api-key-file /content/basalt-api-key)
fi

# 5. Stop any prior instance cleanly
pkill -TERM -f '/content/basalt-ada/.*basalt' >/dev/null 2>&1 || true
for _ in $(seq 1 20); do
  pgrep -f '/content/basalt-ada/.*basalt' >/dev/null 2>&1 || break
  sleep 0.5
done
pkill -KILL -f '/content/basalt-ada/.*basalt' >/dev/null 2>&1 || true

# 6. Locate CUDA 13 cuBLAS libraries dynamically
CUDA13_LIB=""
for CAND in /usr/local/cuda-13.0/lib64 /usr/local/cuda-13*/lib64 /usr/local/cuda/lib64; do
  if [ -d "$CAND" ] && ls "$CAND"/libcublas.so.13* >/dev/null 2>&1; then
    CUDA13_LIB="$CAND"
    break
  fi
done
RUN_LD="${CUDA13_LIB:+${CUDA13_LIB}:}${LD_LIBRARY_PATH:-}"

# 7. Launch detached with setsid so exiting `colab ssh` does not kill the server
cd "$BASALT_DIR"
if command -v setsid >/dev/null 2>&1; then
  setsid nohup env LD_LIBRARY_PATH="$RUN_LD" "$BASALT_BIN" serve \
    --config /content/basalt-colab.json \
    "${EXTRA_ARGS[@]}" \
    >> /content/basalt.log 2>&1 < /dev/null &
else
  nohup env LD_LIBRARY_PATH="$RUN_LD" "$BASALT_BIN" serve \
    --config /content/basalt-colab.json \
    "${EXTRA_ARGS[@]}" \
    >> /content/basalt.log 2>&1 < /dev/null &
fi
echo "STARTED_PID=$!"
