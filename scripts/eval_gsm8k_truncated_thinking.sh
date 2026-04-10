#!/usr/bin/env bash
# GSM8K eval with forced early </redacted_thinking> after N inner thinking tokens (default 5).
#
# Example:
#   MODEL_PATH=artifacts/sweeps/twostage_correctness_weight/run_twostage_correctness1/checkpoints/permanent/checkpoint-stage1-boundary-epoch-1p0-step-1868 \
#   bash scripts/eval_gsm8k_truncated_thinking.sh
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/conda_env.sh"
set -u

BASE_CONFIG="${BASE_CONFIG:-configs/grpo_llama32_3b_bf16.yaml}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-configs/accelerate_ddp_4gpu.yaml}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"
MODEL_PATH="${MODEL_PATH:?Set MODEL_PATH to your checkpoint directory}"
THINK_INNER_TOKEN_LIMIT="${THINK_INNER_TOKEN_LIMIT:-5}"
MAX_SAMPLES="${MAX_SAMPLES:--1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
OUTPUT_PATH="${OUTPUT_PATH:-}"

export PYTHONPATH="${REPO_ROOT}/src"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-0}"

CMD_ENV=(
  PYTHONPATH="${REPO_ROOT}/src"
  BASE_CONFIG="${BASE_CONFIG}"
  MODEL_PATH="${MODEL_PATH}"
  THINK_INNER_TOKEN_LIMIT="${THINK_INNER_TOKEN_LIMIT}"
  MAX_SAMPLES="${MAX_SAMPLES}"
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS}"
)
if [[ -n "${OUTPUT_PATH}" ]]; then
  CMD_ENV+=(OUTPUT_PATH="${OUTPUT_PATH}")
fi

env "${CMD_ENV[@]}" accelerate launch \
  --config_file "${ACCELERATE_CONFIG}" \
  --num_processes "${NUM_PROCESSES}" \
  src/eval_gsm8k_truncated_thinking.py \
  --config "${BASE_CONFIG}" \
  --model_path "${MODEL_PATH}" \
  --think_inner_token_limit "${THINK_INNER_TOKEN_LIMIT}" \
  --max_samples "${MAX_SAMPLES}" \
  --max_new_tokens "${MAX_NEW_TOKENS}"

echo "Done."
