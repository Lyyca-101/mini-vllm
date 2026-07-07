#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Run a tiny nano-vLLM smoke test on an AutoDL instance.

The default path only runs an offline benchmark. Set RUN_GUIDELLM_SMOKE=1 to
also run a tiny streaming GuideLLM benchmark through serve.py.

Usage:
  scripts/autodl_smoke_test.sh [options]

Options:
  --python PATH              Python executable, default /usr/bin/python3
  --model PATH               Model directory, default /root/autodl-tmp/huggingface/Qwen3-0.6B
  --out-dir DIR              Output directory, default autodl-smoke-report
  --guidellm-smoke           Also run tiny GuideLLM streaming smoke
  --no-guidellm-smoke        Skip GuideLLM streaming smoke, default
  -h, --help                 Show this help

Environment overrides:
  PYTHON, MODEL, OUT_DIR, RUN_GUIDELLM_SMOKE.
EOF
}

truthy() {
  case "${1:-}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

PYTHON=${PYTHON:-/usr/bin/python3}
MODEL=${MODEL:-/root/autodl-tmp/huggingface/Qwen3-0.6B}
OUT_DIR=${OUT_DIR:-autodl-smoke-report}
RUN_GUIDELLM_SMOKE=${RUN_GUIDELLM_SMOKE:-0}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --python)
      PYTHON=$2
      shift 2
      ;;
    --model)
      MODEL=$2
      shift 2
      ;;
    --out-dir)
      OUT_DIR=$2
      shift 2
      ;;
    --guidellm-smoke)
      RUN_GUIDELLM_SMOKE=1
      shift
      ;;
    --no-guidellm-smoke)
      RUN_GUIDELLM_SMOKE=0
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

echo "== nano-vLLM AutoDL smoke test =="
echo "python: ${PYTHON}"
echo "model: ${MODEL}"
echo "out_dir: ${OUT_DIR}"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "python executable not found: ${PYTHON}" >&2
  exit 1
fi

if [[ ! -d "$MODEL" ]]; then
  echo "model directory not found: ${MODEL}" >&2
  echo "Run scripts/autodl_bootstrap.sh first, then place or download weights under the model path." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"

echo
echo "== offline benchmark smoke =="
"$PYTHON" bench.py \
  --model "$MODEL" \
  --num-seqs 2 \
  --input-len 32 \
  --output-len 4 \
  --max-model-len 512 \
  --enforce-eager \
  --json-out "$OUT_DIR/offline-smoke.json"

if truthy "$RUN_GUIDELLM_SMOKE"; then
  echo
  echo "== GuideLLM streaming smoke =="
  scripts/run_guidellm_streaming_bench.sh \
    --model "$MODEL" \
    --out-dir "$OUT_DIR/guidellm" \
    --streams 1 \
    --requests 2 \
    --prompt-tokens 32 \
    --output-tokens 4 \
    --gpu-memory-utilization 0.65 \
    --max-model-len 512 \
    --max-num-seqs 2
else
  echo
  echo "== skipping GuideLLM streaming smoke =="
  echo "Enable it with:"
  echo "  RUN_GUIDELLM_SMOKE=1 scripts/autodl_smoke_test.sh --model ${MODEL}"
fi

echo
echo "Smoke test artifacts:"
echo "  ${OUT_DIR}/offline-smoke.json"
if truthy "$RUN_GUIDELLM_SMOKE"; then
  echo "  ${OUT_DIR}/guidellm/"
fi
echo
echo "Smoke test completed."
