#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/conda_env.sh"
set -u

REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src"

BASE_CONFIG="${BASE_CONFIG:-configs/grpo_llama32_3b_bf16.yaml}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-configs/accelerate_ddp_4gpu.yaml}"
NUM_PROCESSES="${NUM_PROCESSES:-2}"
OUT_ROOT="${OUT_ROOT:-artifacts/ablation_length_penalty}"

# Update these if your model dirs differ.
MODEL_LEN_ON="${MODEL_LEN_ON:-${OUT_ROOT}/run_len_on}"
MODEL_LEN_OFF="${MODEL_LEN_OFF:-${OUT_ROOT}/run_len_off}"

EVAL_MAX_SAMPLES="${EVAL_MAX_SAMPLES:-200}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-4}"

export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

BASE_CONFIG="${BASE_CONFIG}" \
OUT_ROOT="${OUT_ROOT}" \
MODEL_LEN_ON="${MODEL_LEN_ON}" \
MODEL_LEN_OFF="${MODEL_LEN_OFF}" \
EVAL_MAX_SAMPLES="${EVAL_MAX_SAMPLES}" \
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE}" \
accelerate launch \
  --config_file "${ACCELERATE_CONFIG}" \
  --num_processes "${NUM_PROCESSES}" \
  src/eval_length_penalty_ablation.py
