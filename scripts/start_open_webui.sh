#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Start Open WebUI connected to the local vLLM API in a detached tmux session.

Usage:
  scripts/start_open_webui.sh

Environment overrides:
  OPEN_WEBUI_BIN        Open WebUI executable.
  HOST                  Listen host, default 0.0.0.0.
  PORT                  Listen port, default 6006.
  VLLM_BASE_URL         vLLM OpenAI-compatible base URL.
  VLLM_API_KEY          API key shared with vLLM.
  DATA_DIR              Persistent Open WebUI data directory.
  WEBUI_SECRET_KEY      Explicit session-signing secret.
  WEBUI_SECRET_KEY_FILE Persistent generated secret file.
  CORS_ALLOW_ORIGIN     Public WebUI origin; defaults to AutoDL's 6006 URL.
  SESSION_NAME          tmux session name, default open-webui.
EOF
}

if [[ ${1:-} == "-h" || ${1:-} == "--help" ]]; then
  usage
  exit 0
elif [[ $# -gt 0 ]]; then
  echo "unexpected argument: $1" >&2
  usage >&2
  exit 2
fi

OPEN_WEBUI_BIN=${OPEN_WEBUI_BIN:-/root/autodl-tmp/venvs/open-webui/bin/open-webui}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-6006}
VLLM_BASE_URL=${VLLM_BASE_URL:-http://127.0.0.1:8000/v1}
VLLM_API_KEY=${VLLM_API_KEY:-local-vllm-key}
DATA_DIR=${DATA_DIR:-/root/autodl-tmp/open-webui-data}
HF_HOME=${HF_HOME:-/root/autodl-tmp/hf-cache}
WEBUI_SECRET_KEY_FILE=${WEBUI_SECRET_KEY_FILE:-/root/autodl-tmp/open-webui-secret}
CORS_ALLOW_ORIGIN=${CORS_ALLOW_ORIGIN:-${AutoDLService6006URL:-*}}
SESSION_NAME=${SESSION_NAME:-open-webui}

if [[ ! -x $OPEN_WEBUI_BIN ]]; then
  echo "Open WebUI executable not found: $OPEN_WEBUI_BIN" >&2
  exit 1
fi
if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required" >&2
  exit 1
fi
if ! [[ $PORT =~ ^[0-9]+$ ]] || ((PORT < 1 || PORT > 65535)); then
  echo "invalid PORT: $PORT" >&2
  exit 1
fi
if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
  echo "tmux session already exists: $SESSION_NAME" >&2
  echo "attach with: tmux attach -t $SESSION_NAME" >&2
  exit 1
fi
if command -v ss >/dev/null 2>&1 && ss -ltnH "sport = :$PORT" | grep -q .; then
  echo "port is already in use: $PORT" >&2
  exit 1
fi

mkdir -p "$DATA_DIR" "$(dirname "$WEBUI_SECRET_KEY_FILE")"
if [[ -z ${WEBUI_SECRET_KEY:-} ]]; then
  if [[ ! -s $WEBUI_SECRET_KEY_FILE ]]; then
    if ! command -v openssl >/dev/null 2>&1; then
      echo "openssl is required to generate WEBUI_SECRET_KEY" >&2
      exit 1
    fi
    umask 077
    openssl rand -hex 32 -out "$WEBUI_SECRET_KEY_FILE"
  fi
  WEBUI_SECRET_KEY=$(<"$WEBUI_SECRET_KEY_FILE")
fi

OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
if ! [[ $OMP_NUM_THREADS =~ ^[1-9][0-9]*$ ]]; then
  OMP_NUM_THREADS=1
fi

# AutoDL defines HTTP(S) proxies. Local vLLM traffic must bypass them or model
# discovery fails with HTTP 502 before the request reaches port 8000.
LOCAL_NO_PROXY=127.0.0.1,localhost

command=(
  env
  "OMP_NUM_THREADS=$OMP_NUM_THREADS"
  "NO_PROXY=$LOCAL_NO_PROXY"
  "no_proxy=$LOCAL_NO_PROXY"
  "DATA_DIR=$DATA_DIR"
  "HF_HOME=$HF_HOME"
  "OPENAI_API_BASE_URLS=$VLLM_BASE_URL"
  "OPENAI_API_KEYS=$VLLM_API_KEY"
  "WEBUI_SECRET_KEY=$WEBUI_SECRET_KEY"
  WEBUI_AUTH=True
  ENABLE_SIGNUP=True
  ENABLE_OLLAMA_API=False
  "CORS_ALLOW_ORIGIN=$CORS_ALLOW_ORIGIN"
  "$OPEN_WEBUI_BIN" serve
  --host "$HOST"
  --port "$PORT"
)
printf -v tmux_command '%q ' "${command[@]}"

tmux new-session -d -s "$SESSION_NAME" "$tmux_command"

echo "Open WebUI is starting in tmux session: $SESSION_NAME"
echo "local URL: http://127.0.0.1:$PORT"
if [[ $CORS_ALLOW_ORIGIN != "*" ]]; then
  echo "public URL: $CORS_ALLOW_ORIGIN"
fi
echo "vLLM backend: $VLLM_BASE_URL"
echo "logs: tmux attach -t $SESSION_NAME"
echo "stop: tmux send-keys -t $SESSION_NAME C-c"
