#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
  cat <<'EOH'
Reproduce the Llama-2-7B ordinary-affine Q-point vs FP-point control.

Environment variables:
  MODEL_PATH  Llama-2-7B path or Hugging Face id (required)
  OUT_DIR     output root (default: results/eval_point_llama2)
  RUN_ID      run id (default: LLAMA2-EVAL-POINT-3SPLIT)
  PYTHON      Python executable (default: python)

The frozen protocol uses fit indices 0/17/33, offsets 0/34816/67584,
Q/K scope, a shared legal pool, 16 relocations per layer, and 512 total.
Formal runs refuse synthetic data fallback.
EOH
  exit 0
fi

PYTHON_BIN="${PYTHON:-python}"
MODEL_PATH="${MODEL_PATH:?set MODEL_PATH to a Llama-2-7B directory or Hugging Face id}"
OUT_DIR="${OUT_DIR:-results/eval_point_llama2}"
RUN_ID="${RUN_ID:-LLAMA2-EVAL-POINT-3SPLIT}"

"${PYTHON_BIN}" examples/eval_point_llama2.py \
  --model "${MODEL_PATH}" \
  --run-id "${RUN_ID}" \
  --out-dir "${OUT_DIR}"
