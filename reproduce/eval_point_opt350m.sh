#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
  cat <<'EOH'
Reproduce the OPT-350M evaluation-point mechanism control: quantized-point vs full-precision-point task-gradient ranking.

Environment variables:
  MODEL_PATH      OPT-350M path or Hugging Face id (default: facebook/opt-350m)
  OUT_DIR         output root (default: results/eval_point_opt350m)
  RUN_ID          run id (default: OPT350M-EVAL-POINT)
  PYTHON          Python executable (default: python)

The default experiment keeps Q0, CPSR moves, task objective, and a 16-per-layer
384-relocation budget fixed; it changes only the gradient evaluation point.
Use --allocation global_greedy only for the explicitly labeled legacy control.
EOH
  exit 0
fi

PYTHON_BIN="${PYTHON:-python}"
MODEL_PATH="${MODEL_PATH:-facebook/opt-350m}"
OUT_DIR="${OUT_DIR:-results/eval_point_opt350m}"
RUN_ID="${RUN_ID:-OPT350M-EVAL-POINT}"

"${PYTHON_BIN}" examples/eval_point_opt350m.py \
  --model "${MODEL_PATH}" \
  --run-id "${RUN_ID}" \
  --out-dir "${OUT_DIR}"
