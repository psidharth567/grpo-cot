#!/usr/bin/env bash
# Zero-shot GSM-8K eval: system prompt asks for answer only in \\boxed{}; chat template via tokenizer.
# Usage:
#   MODEL_PATH=/path/to/checkpoint OUTPUT_PATH=out.jsonl ./scripts/eval_gsm8k_zeroshot_4gpu.sh
# Or with base YAML (uses model.name if MODEL_PATH unset):
#   BASE_CONFIG=configs/grpo_llama32_3b_bf16.yaml OUTPUT_PATH=out.jsonl ./scripts/eval_gsm8k_zeroshot_4gpu.sh
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/conda_env.sh"
set -u

ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${ROOT}"

BASE_CONFIG="${BASE_CONFIG:-configs/grpo_llama32_3b_bf16.yaml}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-configs/accelerate_ddp_4gpu.yaml}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"
OUTPUT_PATH="${OUTPUT_PATH:-artifacts/eval/gsm8k_zeroshot_answers.jsonl}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
MAX_SAMPLES="${MAX_SAMPLES:--1}"

export PYTHONPATH="${ROOT}/src"
export BASE_CONFIG
export OUTPUT_PATH
export BATCH_SIZE
export MAX_NEW_TOKENS
export MAX_SAMPLES
# Optional: MODEL_PATH, SYSTEM_PROMPT, GSM8K_SPLIT, MAX_PROMPT_LENGTH, LOCAL_FILES_ONLY=1

accelerate launch \
  --config_file "${ACCELERATE_CONFIG}" \
  --num_processes "${NUM_PROCESSES}" \
  src/eval_gsm8k_zeroshot.py
