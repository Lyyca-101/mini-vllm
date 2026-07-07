#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Run a GuideLLM streaming benchmark against the local nano-vLLM server.

Defaults are tuned for a 4GB RTX 3050 Laptop style environment:
  streams=1,2,4,8
  requests=32 per stream setting
  prompt_tokens=64
  output_tokens=16
  gpu_memory_utilization=0.65
  max_model_len=1024
  max_num_seqs=8

Usage:
  scripts/run_guidellm_streaming_bench.sh [options]

Options:
  --model PATH             HuggingFace model path
  --model-name NAME        Model name sent to /v1/completions
  --host HOST              Server host, default 127.0.0.1
  --port PORT              Server port, default 8000
  --out-dir DIR            Output directory, default guidellm-report
  --streams LIST           GuideLLM streams list, default 1,2,4,8
  --requests N             Requests per stream setting, default 32
  --prompt-tokens N        Synthetic prompt token target, default 64
  --output-tokens N        Synthetic output token target, default 16
  --gpu-memory-utilization FLOAT
                           Server GPU memory utilization, default 0.65
  --max-model-len N        Server max model length, default 1024
  --max-num-seqs N         Server max number of sequences, default 8
  --request-timeout-s N    Server request timeout, default 180
  --mixed-batch            Enable mixed prefill/decode scheduling, default
  --no-mixed-batch         Disable mixed prefill/decode scheduling
  --no-enforce-eager       Do not pass --enforce-eager to the server
  --start-server           Start and stop a local server, default
  --no-start-server        Reuse an already running server
  --log-requests           Enable Sanic request access logs
  --no-log-requests        Disable Sanic request access logs, default
  -h, --help               Show this help

Environment overrides:
  PYTHON, GUIDELLM, MODEL, MODEL_NAME, HOST, PORT, OUT_DIR, STREAMS,
  REQUESTS, PROMPT_TOKENS, OUTPUT_TOKENS, GPU_MEMORY_UTILIZATION,
  MAX_MODEL_LEN, MAX_NUM_SEQS, REQUEST_TIMEOUT_S, MIXED_BATCH,
  ENFORCE_EAGER, START_SERVER, LOG_REQUESTS, HEALTH_TIMEOUT_S.
EOF
}

truthy() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

PYTHON=${PYTHON:-/usr/bin/python3}
GUIDELLM=${GUIDELLM:-guidellm}
MODEL=${MODEL:-/home/lee-101/huggingface/Qwen3-0.6B}
MODEL_NAME=${MODEL_NAME:-$(basename "$MODEL")}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
OUT_DIR=${OUT_DIR:-guidellm-report}
STREAMS=${STREAMS:-1,2,4,8}
REQUESTS=${REQUESTS:-32}
PROMPT_TOKENS=${PROMPT_TOKENS:-64}
OUTPUT_TOKENS=${OUTPUT_TOKENS:-16}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.65}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1024}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-8}
REQUEST_TIMEOUT_S=${REQUEST_TIMEOUT_S:-180}
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-1}
MIXED_BATCH=${MIXED_BATCH:-1}
ENFORCE_EAGER=${ENFORCE_EAGER:-1}
START_SERVER=${START_SERVER:-1}
LOG_REQUESTS=${LOG_REQUESTS:-0}
HEALTH_TIMEOUT_S=${HEALTH_TIMEOUT_S:-180}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)
      MODEL=$2
      shift 2
      ;;
    --model-name)
      MODEL_NAME=$2
      shift 2
      ;;
    --host)
      HOST=$2
      shift 2
      ;;
    --port)
      PORT=$2
      shift 2
      ;;
    --out-dir)
      OUT_DIR=$2
      shift 2
      ;;
    --streams)
      STREAMS=$2
      shift 2
      ;;
    --requests)
      REQUESTS=$2
      shift 2
      ;;
    --prompt-tokens)
      PROMPT_TOKENS=$2
      shift 2
      ;;
    --output-tokens)
      OUTPUT_TOKENS=$2
      shift 2
      ;;
    --gpu-memory-utilization)
      GPU_MEMORY_UTILIZATION=$2
      shift 2
      ;;
    --max-model-len)
      MAX_MODEL_LEN=$2
      shift 2
      ;;
    --max-num-seqs)
      MAX_NUM_SEQS=$2
      shift 2
      ;;
    --request-timeout-s)
      REQUEST_TIMEOUT_S=$2
      shift 2
      ;;
    --mixed-batch)
      MIXED_BATCH=1
      shift
      ;;
    --no-mixed-batch)
      MIXED_BATCH=0
      shift
      ;;
    --no-enforce-eager)
      ENFORCE_EAGER=0
      shift
      ;;
    --start-server)
      START_SERVER=1
      shift
      ;;
    --no-start-server)
      START_SERVER=0
      shift
      ;;
    --log-requests)
      LOG_REQUESTS=1
      shift
      ;;
    --no-log-requests)
      LOG_REQUESTS=0
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

TARGET="http://${HOST}:${PORT}"
BENCHMARKS_JSON="${OUT_DIR}/benchmarks.json"
BENCHMARKS_CSV="${OUT_DIR}/benchmarks.csv"
SUMMARY_MD="${OUT_DIR}/summary.md"
SUMMARY_CSV="${OUT_DIR}/summary.csv"
SERVER_LOG="${OUT_DIR}/server.log"
GUIDELLM_LOG="${OUT_DIR}/guidellm.log"

mkdir -p "$OUT_DIR"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "python executable not found: $PYTHON" >&2
  exit 1
fi

if ! command -v "$GUIDELLM" >/dev/null 2>&1; then
  echo "guidellm executable not found: $GUIDELLM" >&2
  exit 1
fi

SERVER_PID=""

cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" >/dev/null 2>&1; then
    echo "stopping nano-vLLM server pid=${SERVER_PID}"
    kill "$SERVER_PID" >/dev/null 2>&1 || true
    wait "$SERVER_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT INT TERM

wait_for_health() {
  local deadline=$((SECONDS + HEALTH_TIMEOUT_S))
  while true; do
    if env -u ALL_PROXY -u HTTPS_PROXY -u HTTP_PROXY -u http_proxy -u https_proxy -u all_proxy \
      curl -fsS --max-time 2 "${TARGET}/health" >/dev/null 2>&1; then
      return 0
    fi

    if [[ -n "$SERVER_PID" ]] && ! kill -0 "$SERVER_PID" >/dev/null 2>&1; then
      echo "server process exited before becoming healthy; tail of ${SERVER_LOG}:" >&2
      tail -80 "$SERVER_LOG" >&2 || true
      return 1
    fi

    if (( SECONDS >= deadline )); then
      echo "timed out waiting for ${TARGET}/health; tail of ${SERVER_LOG}:" >&2
      tail -80 "$SERVER_LOG" >&2 || true
      return 1
    fi
    sleep 2
  done
}

if truthy "$START_SERVER"; then
  server_cmd=(
    "$PYTHON" serve.py
    --model "$MODEL"
    --host "$HOST"
    --port "$PORT"
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
    --tensor-parallel-size "$TENSOR_PARALLEL_SIZE"
    --max-model-len "$MAX_MODEL_LEN"
    --max-num-seqs "$MAX_NUM_SEQS"
    --request-timeout-s "$REQUEST_TIMEOUT_S"
  )

  if truthy "$ENFORCE_EAGER"; then
    server_cmd+=(--enforce-eager)
  fi
  if truthy "$MIXED_BATCH"; then
    server_cmd+=(--mixed-batch)
  else
    server_cmd+=(--no-mixed-batch)
  fi
  if truthy "$LOG_REQUESTS"; then
    server_cmd+=(--log-requests)
  else
    server_cmd+=(--no-log-requests)
  fi

  echo "starting nano-vLLM server; log=${SERVER_LOG}"
  "${server_cmd[@]}" >"$SERVER_LOG" 2>&1 &
  SERVER_PID=$!
else
  echo "using existing nano-vLLM server at ${TARGET}"
fi

wait_for_health

echo "running GuideLLM streaming benchmark"
echo "  target=${TARGET}"
echo "  model=${MODEL_NAME}"
echo "  streams=${STREAMS}"
echo "  requests=${REQUESTS}"
echo "  prompt_tokens=${PROMPT_TOKENS}"
echo "  output_tokens=${OUTPUT_TOKENS}"

guidellm_cmd=(
  "$GUIDELLM" run
  --backend "kind=openai_http,target=${TARGET},model=${MODEL_NAME},request_format=/v1/completions"
  --tokenizer "kind=huggingface_auto,model=${MODEL}"
  --profile kind=concurrent
  --override profile.streams "$STREAMS"
  --constraint "kind=max_requests,count=${REQUESTS}"
  --data "kind=synthetic_text,prompt_tokens=${PROMPT_TOKENS},output_tokens=${OUTPUT_TOKENS}"
  --output "kind=json,path=${BENCHMARKS_JSON}"
  --output "kind=csv,path=${BENCHMARKS_CSV}"
)

env -u ALL_PROXY -u HTTPS_PROXY -u HTTP_PROXY -u http_proxy -u https_proxy -u all_proxy \
  "${guidellm_cmd[@]}" | tee "$GUIDELLM_LOG"

echo "summarizing benchmarks.json"
"$PYTHON" tools/summarize_guidellm_report.py \
  --json "$BENCHMARKS_JSON" \
  --markdown-out "$SUMMARY_MD" \
  --csv-out "$SUMMARY_CSV"

echo
echo "GuideLLM benchmark artifacts:"
echo "  ${BENCHMARKS_JSON}"
echo "  ${BENCHMARKS_CSV}"
echo "  ${SUMMARY_MD}"
echo "  ${SUMMARY_CSV}"
echo "  ${GUIDELLM_LOG}"
if truthy "$START_SERVER"; then
  echo "  ${SERVER_LOG}"
fi
