#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export PYTHONUNBUFFERED=1

if [[ "${LORA_USE_API:-0}" == "1" ]]; then
  echo "[run.sh] API strategy advisor enabled" >&2
else
  echo "[run.sh] API strategy advisor disabled" >&2
fi

echo "[run.sh] ensuring correctness baseline exists" >&2
python3 main.py \
  --timeout-seconds "${LORA_TIMEOUT_SECONDS:-1500}" \
  --candidate-budget "${LORA_CANDIDATE_BUDGET:-8}" \
  --compile-timeout-seconds "${LORA_COMPILE_TIMEOUT_SECONDS:-420}" \
  --warmup "${LORA_WARMUP:-3}" \
  --iters "${LORA_ITERS:-7}" \
  --d-values "${LORA_D_VALUES:-3584,4096,4608}" || {
    status=$?
    echo "[run.sh] agent search failed with ${status}; preserving optimized_lora.cu if present" >&2
  }

if [[ ! -s optimized_lora.cu ]]; then
  echo "[run.sh] optimized_lora.cu missing after agent run; forcing baseline regeneration" >&2
  python3 main.py --skip-search --force-baseline
fi

if [[ ! -s optimized_lora.cu ]]; then
  echo "[run.sh] failed to produce optimized_lora.cu" >&2
  exit 1
fi

echo "[run.sh] optimized_lora.cu is ready" >&2
exit 0
