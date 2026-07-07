#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Prepare a nano-vLLM checkout for fast AutoDL pay-as-you-go runs.

This script is intentionally conservative: it installs project/runtime tools and
checks the model path, but it does not download model weights by default.

Usage:
  scripts/autodl_bootstrap.sh [options]

Options:
  --python PATH              Python executable, default /usr/bin/python3
  --model PATH               Model directory, default /root/autodl-tmp/huggingface/Qwen3-0.6B
  --hf-home PATH             HuggingFace cache root, default /root/autodl-tmp/hf-cache
  --install-project          Run pip install -e ".[server]", default
  --no-install-project       Skip project dependency installation
  --install-guidellm         Install GuideLLM if missing, default
  --no-install-guidellm      Skip GuideLLM installation
  --compile-check            Run py_compile checks, default
  --no-compile-check         Skip py_compile checks
  -h, --help                 Show this help

Environment overrides:
  PYTHON, MODEL, HF_HOME, INSTALL_PROJECT, INSTALL_GUIDELLM, RUN_COMPILE_CHECK.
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
HF_HOME=${HF_HOME:-/root/autodl-tmp/hf-cache}
INSTALL_PROJECT=${INSTALL_PROJECT:-1}
INSTALL_GUIDELLM=${INSTALL_GUIDELLM:-1}
RUN_COMPILE_CHECK=${RUN_COMPILE_CHECK:-1}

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
    --hf-home)
      HF_HOME=$2
      shift 2
      ;;
    --install-project)
      INSTALL_PROJECT=1
      shift
      ;;
    --no-install-project)
      INSTALL_PROJECT=0
      shift
      ;;
    --install-guidellm)
      INSTALL_GUIDELLM=1
      shift
      ;;
    --no-install-guidellm)
      INSTALL_GUIDELLM=0
      shift
      ;;
    --compile-check)
      RUN_COMPILE_CHECK=1
      shift
      ;;
    --no-compile-check)
      RUN_COMPILE_CHECK=0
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

echo "== nano-vLLM AutoDL bootstrap =="
echo "repo: $(pwd)"
echo "python: ${PYTHON}"
echo "model: ${MODEL}"
echo "HF_HOME: ${HF_HOME}"

export HF_HOME
mkdir -p "$HF_HOME"

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  echo "python executable not found: ${PYTHON}" >&2
  exit 1
fi

if ! "$PYTHON" -m pip --version >/dev/null 2>&1; then
  echo "pip is not available for ${PYTHON}" >&2
  exit 1
fi

echo
echo "== system info =="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
else
  echo "warning: nvidia-smi not found; GPU checks are skipped"
fi

"$PYTHON" --version
"$PYTHON" - <<'PY'
try:
    import torch
    print(f"torch: {torch.__version__}")
    print(f"cuda available: {torch.cuda.is_available()}")
    print(f"cuda version: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"device count: {torch.cuda.device_count()}")
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            total_gib = props.total_memory / 1024**3
            print(f"gpu {idx}: {props.name}, {total_gib:.2f} GiB")
except Exception as exc:
    print(f"torch check failed: {exc}")
PY

if command -v git >/dev/null 2>&1; then
  echo "git commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
fi

if truthy "$INSTALL_PROJECT"; then
  echo
  echo "== installing nano-vLLM project dependencies =="
  "$PYTHON" -m pip install -e ".[server]"
else
  echo
  echo "== skipping project dependency installation =="
fi

if truthy "$INSTALL_GUIDELLM"; then
  echo
  echo "== checking GuideLLM =="
  if command -v guidellm >/dev/null 2>&1; then
    guidellm --version 2>/dev/null || echo "guidellm is installed"
  else
    "$PYTHON" -m pip install guidellm
  fi
else
  echo
  echo "== skipping GuideLLM installation =="
fi

echo
echo "== model path check =="
if [[ -d "$MODEL" ]]; then
  echo "model directory exists: ${MODEL}"
else
  echo "model directory not found: ${MODEL}" >&2
  echo "bootstrap will not download weights automatically." >&2
  echo "Suggested command after confirming disk/cache policy:" >&2
  echo "  HF_HOME=${HF_HOME} huggingface-cli download Qwen/Qwen3-0.6B --local-dir ${MODEL}" >&2
fi

if truthy "$RUN_COMPILE_CHECK"; then
  echo
  echo "== py_compile check =="
  "$PYTHON" -m py_compile \
    serve.py \
    bench.py \
    bench_sweep.py \
    bench_mixed.py \
    tools/summarize_guidellm_report.py \
    tools/export_guidellm_report.py
else
  echo
  echo "== skipping py_compile check =="
fi

echo
echo "== next commands =="
echo "Smoke test:"
echo "  MODEL=${MODEL} scripts/autodl_smoke_test.sh"
echo
echo "GuideLLM streaming benchmark:"
echo "  scripts/run_guidellm_streaming_bench.sh \\"
echo "    --model ${MODEL} \\"
echo "    --out-dir guidellm-report \\"
echo "    --streams 1,2,4 \\"
echo "    --requests 8 \\"
echo "    --prompt-tokens 64 \\"
echo "    --output-tokens 16"
echo
echo "Reminder: AutoDL pay-as-you-go charges by instance uptime. Save artifacts, then shut down."
