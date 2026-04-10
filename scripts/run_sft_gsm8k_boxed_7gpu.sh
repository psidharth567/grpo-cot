#!/usr/bin/env bash
# SFT on GSM8K: assistant target is only \boxed{answer} (no thinking). DDP on 7 GPUs, then GSM8K test eval on GPU 0.
#
# Usage:
#   ./scripts/run_sft_gsm8k_boxed_7gpu.sh
#   MODEL_PATH=/path/to/model HF_DATASETS_OFFLINE=0 ./scripts/run_sft_gsm8k_boxed_7gpu.sh
#   NUM_TRAIN_EPOCHS=3 ./scripts/run_sft_gsm8k_boxed_7gpu.sh
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/conda_env.sh"
set -u

cd "${REPO_ROOT}"

ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-configs/accelerate_ddp_7gpu.yaml}"
NUM_PROCESSES="${NUM_PROCESSES:-7}"
MODEL_PATH="${MODEL_PATH:-${REPO_ROOT}/cache/models/models--unsloth--Llama-3.2-3B-Instruct}"
# Unsloth hub cache snapshots often lack config.json / model_type; SFT pulls config from this id (HF token if gated).
HUB_MODEL_ID="${HUB_MODEL_ID:-meta-llama/Llama-3.2-3B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/runs/sft_gsm8k_boxed}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-1}"

if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
  export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
fi

export PYTHONPATH="${REPO_ROOT}/src"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-0}"

# Everything after src/sft_gsm8k_boxed.py is passed to Python, not to accelerate.
accelerate launch \
  --config_file "${ACCELERATE_CONFIG}" \
  --num_processes "${NUM_PROCESSES}" \
  src/sft_gsm8k_boxed.py \
  --model_path "${MODEL_PATH}" \
  --hub_model_id "${HUB_MODEL_ID}" \
  --output_dir "${OUTPUT_DIR}" \
  --num_train_epochs "${NUM_TRAIN_EPOCHS}"

echo "Done. Weights: ${OUTPUT_DIR}/final_model  metrics: ${OUTPUT_DIR}/gsm8k_test_metrics.json"
