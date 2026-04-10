#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/conda_env.sh"
set -u


# Evaluate every checkpoint under two run-local checkpoints/permanent dirs (cw=1 and cw=5 runs).
# Uses 4 GPUs. Writes rollouts, full JSONL outputs, CSV/JSON summary, step line charts,
# and accuracy_vs_avg_cot_words.svg (scatter: accuracy vs mean CoT length).

BASE_CONFIG="${BASE_CONFIG:-configs/grpo_llama32_3b_bf16.yaml}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-configs/accelerate_ddp_4gpu.yaml}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"

PERMANENT_CW1="${PERMANENT_CW1:-artifacts/sweeps/twostage_correctness_weight/run_twostage_correctness1/checkpoints/permanent}"
PERMANENT_CW5="${PERMANENT_CW5:-artifacts/sweeps/twostage_correctness_weight/run_twostage_correctness5/checkpoints/permanent}"

OUT_ROOT="${OUT_ROOT:-artifacts/sweeps/twostage_correctness_weight/eval_permanent_checkpoints}"
EVAL_MAX_SAMPLES="${EVAL_MAX_SAMPLES:-200}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-4}"
ROLLOUT_SAMPLES="${ROLLOUT_SAMPLES:-8}"

export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

PYTHONPATH="${REPO_ROOT}/src" \
BASE_CONFIG="${BASE_CONFIG}" \
PERMANENT_CW1="${PERMANENT_CW1}" \
PERMANENT_CW5="${PERMANENT_CW5}" \
OUT_ROOT="${OUT_ROOT}" \
EVAL_MAX_SAMPLES="${EVAL_MAX_SAMPLES}" \
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE}" \
ROLLOUT_SAMPLES="${ROLLOUT_SAMPLES}" \
accelerate launch \
  --config_file "${ACCELERATE_CONFIG}" \
  --num_processes "${NUM_PROCESSES}" \
  src/eval_permanent_checkpoints.py

echo "Done. Results under: ${OUT_ROOT}"
