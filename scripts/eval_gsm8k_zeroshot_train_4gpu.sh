#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/conda_env.sh"
set -u


ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

BASE_CONFIG="${BASE_CONFIG:-configs/grpo_llama32_3b_bf16.yaml}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-configs/accelerate_ddp_4gpu.yaml}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"

MODEL_PATH="${MODEL_PATH:-}"
if [[ -z "${MODEL_PATH}" ]]; then
  echo "Missing MODEL_PATH."
  echo "Example:"
  echo "  MODEL_PATH=/path/to/checkpoint OUTPUT_PATH=artifacts/eval/gsm8k_train_zeroshot/results.jsonl ./scripts/eval_gsm8k_zeroshot_train_4gpu.sh"
  exit 1
fi

# Train split, entire dataset by default.
GSM8K_SPLIT="${GSM8K_SPLIT:-train}"
MAX_SAMPLES="${MAX_SAMPLES:--1}"
OUTPUT_PATH="${OUTPUT_PATH:-artifacts/eval/gsm8k_train_zeroshot/results.jsonl}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-1024}"

export PYTHONPATH="${ROOT}/src"
export BASE_CONFIG
export MODEL_PATH
export GSM8K_SPLIT
export MAX_SAMPLES
export OUTPUT_PATH
export BATCH_SIZE
export MAX_NEW_TOKENS
export MAX_PROMPT_LENGTH

# Optional override for prompt behavior.
# export SYSTEM_PROMPT="..."

export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

accelerate launch \
  --config_file "${ACCELERATE_CONFIG}" \
  --num_processes "${NUM_PROCESSES}" \
  src/eval_gsm8k_zeroshot.py
