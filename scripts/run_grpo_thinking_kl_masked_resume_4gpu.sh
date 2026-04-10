#!/usr/bin/env bash
# Defer `set -u` until after conda: nvidia/conda hooks use unset vars during activate.
set -eo pipefail

# Fine-tune from a stage-1 checkpoint with KL *disabled* on tokens inside
# <redacted_thinking>...</redacted_thinking> (inner body only). KL still applies
# to tags, \\boxed{...}, and any text outside the inner thinking span.
#
# Conda env: sidharth (override with CONDA_ENV=...).
#
# Defaults: online Hugging Face / datasets (fetch if missing). Override with
#   HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
#
# Effective microbatch for GRPO: 4 GPUs × per_device_batch × grad_accum.
# Matches configs/grpo_llama32_3b_bf16.yaml baseline: per_device=1, grad_accum=8 -> 32.
#
# Overrides (defaults tuned for this launcher):
#   LENGTH_PENALTY_LAMBDA=0.5
#   PERMANENT_CHECKPOINT_STEPS=300  (set to 0 to disable extra copies under permanent_checkpoint_dir)
#   PERMANENT_CHECKPOINT_DIR=checkpoints/permanent

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/conda_env.sh"
set -u

cd "${REPO_ROOT}"

# DeepSpeed is imported by some TRL/Accelerate stacks even when using plain DDP. Its import path
# calls installed_cuda_version() and requires CUDA_HOME if CUDA ops are probed. PyTorch GPU builds
# often work without nvcc, but DeepSpeed does not — set CUDA_HOME from nvcc when unset, or run:
#   pip uninstall deepspeed
if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
  export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
fi

BASE_CONFIG="${BASE_CONFIG:-configs/grpo_llama32_3b_bf16.yaml}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-configs/accelerate_ddp_4gpu.yaml}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"
PYTHON_BIN="${PYTHON_BIN:-python}"

CHECKPOINT="${CHECKPOINT:-${REPO_ROOT}/cache/artifacts/sweeps/twostage_correctness_weight/run_twostage_correctness1/checkpoints/permanent/checkpoint-stage1-boundary-epoch-1p0-step-1868}"

# 4 × 1 × 8 = 32 (same as base YAML; override with GRAD_ACCUM=...)
GRAD_ACCUM="${GRAD_ACCUM:-8}"
LENGTH_PENALTY_LAMBDA="${LENGTH_PENALTY_LAMBDA:-0.5}"
PERMANENT_CHECKPOINT_STEPS="${PERMANENT_CHECKPOINT_STEPS:-300}"
PERMANENT_CHECKPOINT_DIR="${PERMANENT_CHECKPOINT_DIR:-checkpoints/permanent}"

OUT_ROOT="${OUT_ROOT:-artifacts/runs/grpo_thinking_kl_masked_from_stage1_4gpu}"
RUN_NAME="${RUN_NAME:-grpo-think-kl0-resume-stage1-4gpu}"
export THINKING_INNER_KL_WEIGHT="${THINKING_INNER_KL_WEIGHT:-0.0}"

export WANDB_MODE="${WANDB_MODE:-online}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-0}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-0}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-0}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export PYTHONPATH="${REPO_ROOT}/src"

mkdir -p "${OUT_ROOT}"
TMP_DIR="$(mktemp -d "${OUT_ROOT}/tmp_cfgs.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT
CFG_PATH="${TMP_DIR}/grpo_thinking_kl_4gpu.yaml"

BASE_CONFIG="${BASE_CONFIG}" \
OUT_ROOT="${OUT_ROOT}" \
RUN_NAME="${RUN_NAME}" \
GRAD_ACCUM="${GRAD_ACCUM}" \
THINKING_INNER_KL_WEIGHT="${THINKING_INNER_KL_WEIGHT}" \
LENGTH_PENALTY_LAMBDA="${LENGTH_PENALTY_LAMBDA}" \
PERMANENT_CHECKPOINT_STEPS="${PERMANENT_CHECKPOINT_STEPS}" \
PERMANENT_CHECKPOINT_DIR="${PERMANENT_CHECKPOINT_DIR}" \
CFG_PATH="${CFG_PATH}" \
"${PYTHON_BIN}" - <<'PY'
import copy
import os
from pathlib import Path

import yaml

base = Path(os.environ["BASE_CONFIG"])
out_root = Path(os.environ["OUT_ROOT"])
run_name = os.environ["RUN_NAME"]
grad_accum = int(os.environ["GRAD_ACCUM"])
cfg_path = Path(os.environ["CFG_PATH"])

with base.open("r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

cfg = copy.deepcopy(cfg)
cfg.setdefault("model", {})
# Local Unsloth-touched checkpoints often need this when loading with Transformers.
cfg["model"]["trust_remote_code"] = True
cfg.setdefault("trainer", {})
cfg["trainer"]["gradient_accumulation_steps"] = grad_accum
cfg["trainer"]["run_name"] = run_name
cfg["trainer"]["output_dir"] = str(out_root)
cfg["trainer"]["permanent_checkpoint_steps"] = int(os.environ["PERMANENT_CHECKPOINT_STEPS"])
cfg["trainer"]["permanent_checkpoint_dir"] = os.environ["PERMANENT_CHECKPOINT_DIR"]

cfg.setdefault("objective", {}).setdefault("kwargs", {})
cfg["objective"]["kwargs"]["length_penalty_lambda"] = float(os.environ["LENGTH_PENALTY_LAMBDA"])

cfg.setdefault("thinking_kl", {})
# 0.0 = no KL on inner <redacted_thinking>...</redacted_thinking> body; override with THINKING_INNER_KL_WEIGHT=1
cfg["thinking_kl"]["inner_kl_weight"] = float(os.environ.get("THINKING_INNER_KL_WEIGHT", "0.0"))

cfg.setdefault("grpo", {})
cfg["grpo"]["use_liger_kernel"] = False
# Ensure KL term exists so masking is meaningful (raise beta in YAML if you use 0 today)
if cfg["grpo"].get("beta", 0) == 0:
    cfg["grpo"]["beta"] = 0.001

with cfg_path.open("w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

print("Wrote", cfg_path)
print("output_dir:", cfg["trainer"]["output_dir"])
print("thinking_kl.inner_kl_weight:", cfg["thinking_kl"]["inner_kl_weight"])
print("trainer.gradient_accumulation_steps:", cfg["trainer"]["gradient_accumulation_steps"])
print("objective.kwargs.length_penalty_lambda:", cfg["objective"]["kwargs"]["length_penalty_lambda"])
print("trainer.permanent_checkpoint_steps:", cfg["trainer"]["permanent_checkpoint_steps"])
print("trainer.permanent_checkpoint_dir:", cfg["trainer"]["permanent_checkpoint_dir"])
PY

echo "Checkpoint: ${CHECKPOINT}"
echo "Config: ${CFG_PATH}"
echo "Launching ${NUM_PROCESSES} processes (online HF/datasets unless overridden)..."

accelerate launch \
  --config_file "${ACCELERATE_CONFIG}" \
  --num_processes "${NUM_PROCESSES}" \
  src/train_grpo.py \
  --config "${CFG_PATH}" \
  --model_path "${CHECKPOINT}"

echo "Done."
