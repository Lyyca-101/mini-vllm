#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Start the local GPTQ chat model with vLLM in a detached tmux session.

Usage:
  scripts/start_vllm_chat.sh

Environment overrides:
  VLLM_BIN              vLLM executable.
  MODEL                 Local model directory.
  HOST                  Listen host, default 127.0.0.1.
  PORT                  Listen port, default 8000.
  SERVED_MODEL_NAME     Model name exposed through the OpenAI API.
  VLLM_API_KEY          API key shared with Open WebUI.
  MAX_MODEL_LEN         Context limit, default 40960.
  MAX_NUM_SEQS          Maximum concurrent sequences, default 8.
  GPU_MEMORY_UTILIZATION  GPU memory fraction, default 0.90.
  HF_HOME               Hugging Face cache directory.
  SESSION_NAME          tmux session name, default vllm.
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

VLLM_BIN=${VLLM_BIN:-/root/autodl-tmp/venvs/qwen-vllm/bin/vllm}
MODEL=${MODEL:-/opt/models/Qwen3-30B-A3B-GPTQ-Int4}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-qwen3-30b-a3b-gptq-int4}
VLLM_API_KEY=${VLLM_API_KEY:-local-vllm-key}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-40960}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.90}
HF_HOME=${HF_HOME:-/root/autodl-tmp/hf-cache}
SESSION_NAME=${SESSION_NAME:-vllm}

if [[ ! -x $VLLM_BIN ]]; then
  echo "vLLM executable not found: $VLLM_BIN" >&2
  exit 1
fi
if [[ ! -d $MODEL ]]; then
  echo "model directory not found: $MODEL" >&2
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

OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
if ! [[ $OMP_NUM_THREADS =~ ^[1-9][0-9]*$ ]]; then
  OMP_NUM_THREADS=1
fi

command=(
  env
  "OMP_NUM_THREADS=$OMP_NUM_THREADS"
  "HF_HOME=$HF_HOME"
  "$VLLM_BIN" serve "$MODEL"
  --host "$HOST"
  --port "$PORT"
  --served-model-name "$SERVED_MODEL_NAME"
  --tensor-parallel-size 1
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --max-model-len "$MAX_MODEL_LEN"
  --max-num-seqs "$MAX_NUM_SEQS"
  --api-key "$VLLM_API_KEY"
  --enforce-eager
  --enable-auto-tool-choice
  --tool-call-parser hermes
)
printf -v tmux_command '%q ' "${command[@]}"

tmux new-session -d -s "$SESSION_NAME" "$tmux_command"

echo "vLLM is starting in tmux session: $SESSION_NAME"
echo "model: $SERVED_MODEL_NAME"
echo "API: http://$HOST:$PORT/v1"
echo "logs: tmux attach -t $SESSION_NAME"
echo "stop: tmux send-keys -t $SESSION_NAME C-c"

