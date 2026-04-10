# Repository Map

## What Lives Where

- `src/train_grpo.py`: launches GRPO training from a YAML experiment config.
- `src/sft_gsm8k_boxed.py`: supervised fine-tuning entrypoint for boxed-answer GSM8K.
- `src/eval_sweep_models.py`: evaluates every `run_*` directory in a sweep root on GSM8K.
- `src/eval_permanent_checkpoints.py`: evaluates a run's permanent checkpoints and writes summaries and plots.
- `src/eval_gsm8k_zeroshot.py`: single-checkpoint GSM8K evaluation.
- `src/eval_gsm8k_truncated_thinking.py`: GSM8K eval with forced truncation of the thinking span.
- `src/eval_math_level1_thinking_zeroshot.py`: MATH level-1 zero-shot thinking-format evaluation.

## `src/hackable/`

- `config.py`: experiment dataclasses and YAML loading.
- `paths.py`: canonical runtime storage layout and path resolution.
- `registry.py`: plugin registration and construction for objectives, rewards, and data providers.
- `interfaces.py`: shared sample and protocol types.
- `data_plugins.py`: GSM8K, MATH, and curriculum data providers.
- `reward_plugins.py`: format, correctness, length, and token-utilization rewards.
- `objectives.py`: objective classes and reward-combination strategies.
- `backends.py`: model-loading helpers and backend selection.
- `thinking_kl_grpo_trainer.py`: custom GRPO trainer with masked thinking-KL handling.
- `thinking_kl_mask.py`: token masking logic for inner-thinking KL control.
- `permanent_checkpoint_callback.py`: periodic permanent checkpoint export.
- `utils.py`: repository-relative import and path utilities.

## Config And Launch Surface

- `configs/grpo_llama32_3b_bf16.yaml`: baseline experiment config.
- `configs/accelerate_ddp_*.yaml`: multi-GPU Accelerate launch configs.
- `scripts/run_grpo*.sh`: baseline training launchers.
- `scripts/run_twostage_*.sh`: two-stage experiments.
- `scripts/sweep_length_penalty_lambda.sh`: lambda sweep generator.
- `scripts/run_reward_variants_and_eval.sh`: reward variant sweep plus evaluation.
- `scripts/eval_*.sh`: distributed evaluation wrappers.

## Runtime Storage

All generated assets should live under `cache/`:

- `cache/datasets/`: dataset downloads and prepared data.
- `cache/models/`: Hugging Face model cache and local model roots.
- `cache/hf/`: extra Hugging Face cache state.
- `cache/artifacts/runs/`: one-off runs.
- `cache/artifacts/sweeps/`: grouped experiments.
- `cache/artifacts/eval/`: evaluation outputs.
- `cache/logs/wandb/`: W&B logs.

Relative paths like `artifacts/runs/foo` are intentionally interpreted relative to `storage.cache_dir`, so they land at `cache/artifacts/runs/foo` by default.
