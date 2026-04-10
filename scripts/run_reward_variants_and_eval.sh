#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/conda_env.sh"
set -u

REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/src"

# Train 3 reward variants sequentially, then evaluate all and save outputs+plot.
#
# Variants (all lambda=0.75):
# 1) existing_gate:
#    total = r_correctness + lambda*(r_correctness*r_length) + r_format
#    strict_format_gate = true
# 2) mult_nogate:
#    total = r_correctness + lambda*(r_correctness*r_length*r_format) + r_format
#    strict_format_gate = false
# 3) mult_gate:
#    total = r_correctness + lambda*(r_correctness*r_length*r_format) + r_format
#    strict_format_gate = true

BASE_CONFIG="${BASE_CONFIG:-configs/grpo_llama32_3b_bf16.yaml}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-configs/accelerate_ddp_4gpu.yaml}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"
PYTHON_BIN="${PYTHON_BIN:-python}"
LAMBDA="${LAMBDA:-0.75}"

SWEEP_ROOT="${SWEEP_ROOT:-artifacts/sweeps/reward_variants_lambda_0p75}"
EVAL_OUT_ROOT="${EVAL_OUT_ROOT:-${SWEEP_ROOT}/eval_results}"
EVAL_MAX_SAMPLES="${EVAL_MAX_SAMPLES:-200}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-4}"

export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export ACCELERATE_LOG_LEVEL="${ACCELERATE_LOG_LEVEL:-info}"

mkdir -p "${SWEEP_ROOT}"
LOG_PATH="${LOG_PATH:-${SWEEP_ROOT}/run_reward_variants_and_eval_$(date +%Y%m%d_%H%M%S).log}"
exec > >(tee -a "${LOG_PATH}") 2>&1

TMP_DIR="$(mktemp -d "${SWEEP_ROOT}/tmp_cfgs.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

VARIANTS=("existing_gate" "mult_nogate" "mult_gate")

echo "Starting 3-variant reward sweep..."
echo "Base config: ${BASE_CONFIG}"
echo "Sweep root: ${SWEEP_ROOT}"
echo "Lambda: ${LAMBDA}"
echo "Num processes (GPUs): ${NUM_PROCESSES}"
echo "Accelerate config: ${ACCELERATE_CONFIG}"
echo "Live+saved log path: ${LOG_PATH}"

for VARIANT in "${VARIANTS[@]}"; do
  echo
  echo "=== Training variant: ${VARIANT} ==="
  CFG_PATH="${TMP_DIR}/grpo_${VARIANT}.yaml"

  BASE_CONFIG="${BASE_CONFIG}" \
  SWEEP_ROOT="${SWEEP_ROOT}" \
  CFG_PATH="${CFG_PATH}" \
  VARIANT="${VARIANT}" \
  LAMBDA="${LAMBDA}" \
  "${PYTHON_BIN}" - <<'PY'
import copy
import os
from pathlib import Path

import yaml

base_config = Path(os.environ["BASE_CONFIG"])
sweep_root = Path(os.environ["SWEEP_ROOT"])
cfg_path = Path(os.environ["CFG_PATH"])
variant = os.environ["VARIANT"]
lam = float(os.environ["LAMBDA"])

with base_config.open("r", encoding="utf-8") as handle:
    cfg = yaml.safe_load(handle)

cfg = copy.deepcopy(cfg)
cfg.setdefault("objective", {})
cfg["objective"].setdefault("kwargs", {})
obj = cfg["objective"]["kwargs"]

obj["enable_length_penalty"] = True
obj["reward_mode"] = "weighted_length_penalty"
obj["length_penalty_lambda"] = lam
obj["non_strict_penalty"] = -1.0

if variant == "existing_gate":
    obj["length_penalty_interaction"] = "correctness_length"
    obj["strict_format_gate"] = True
elif variant == "mult_nogate":
    obj["length_penalty_interaction"] = "correctness_length_format"
    obj["strict_format_gate"] = False
elif variant == "mult_gate":
    obj["length_penalty_interaction"] = "correctness_length_format"
    obj["strict_format_gate"] = True
else:
    raise ValueError(f"Unknown variant: {variant}")

cfg.setdefault("trainer", {})
base_run_name = cfg["trainer"].get("run_name", "grpo")
cfg["trainer"]["run_name"] = f"{base_run_name}-{variant}"
cfg["trainer"]["output_dir"] = str(sweep_root / f"run_lambda_0p75_{variant}")

with cfg_path.open("w", encoding="utf-8") as handle:
    yaml.safe_dump(cfg, handle, sort_keys=False)

print(f"Wrote {cfg_path}")
print(f"Run dir: {cfg['trainer']['output_dir']}")
PY

  accelerate launch \
    --config_file "${ACCELERATE_CONFIG}" \
    --num_processes "${NUM_PROCESSES}" \
    src/train_grpo.py \
    --config "${CFG_PATH}"
done

echo
echo "=== Running sweep evaluation on all trained variants ==="
BASE_CONFIG="${BASE_CONFIG}" \
SWEEP_ROOT="${SWEEP_ROOT}" \
OUT_ROOT="${EVAL_OUT_ROOT}" \
EVAL_MAX_SAMPLES="${EVAL_MAX_SAMPLES}" \
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE}" \
accelerate launch \
  --config_file "${ACCELERATE_CONFIG}" \
  --num_processes "${NUM_PROCESSES}" \
  src/eval_sweep_models.py

echo
echo "All done."
echo "Train runs: ${SWEEP_ROOT}/run_lambda_0p75_*"
echo "Eval summary JSON: ${EVAL_OUT_ROOT}/sweep_eval_summary.json"
echo "Eval summary CSV:  ${EVAL_OUT_ROOT}/sweep_eval_summary.csv"
echo "Eval outputs:      ${EVAL_OUT_ROOT}/outputs/"
echo "Accuracy plot:     ${EVAL_OUT_ROOT}/sweep_eval_accuracy.svg"
