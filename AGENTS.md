# AGENTS.md

## Purpose

This repo is a GRPO-style math-reasoning training workspace. Agents should preserve a clean split between tracked source code and untracked runtime artifacts.

## Canonical Layout

Tracked code and docs:

- `src/`: Python entrypoints and the `hackable` library.
- `configs/`: Accelerate and experiment YAMLs.
- `scripts/`: launchers and workflow helpers.
- `docs/`: durable repo documentation.
- `README.md`: user-facing overview.

Runtime storage under `cache/`:

- `cache/datasets/`: Hugging Face dataset cache and prepared dataset assets.
- `cache/models/`: local model weights, checkpoint loads, tokenizer cache.
- `cache/hf/`: extra Hugging Face runtime cache.
- `cache/artifacts/runs/`: single training or SFT runs.
- `cache/artifacts/sweeps/`: parameter sweeps and multi-run experiments.
- `cache/artifacts/eval/`: evaluation outputs, JSONL, CSV, plots.
- `cache/logs/wandb/`: W&B offline or online run logs.

Within a run directory, use:

- `checkpoint-*`: rotating trainer checkpoints.
- `checkpoints/permanent/`: non-rotating full-model snapshots saved by the callback.
- run-local analysis files only when they belong to that run.

## Path Rules

- Treat `storage.cache_dir` as the runtime root. Relative runtime paths such as `artifacts/runs/foo` resolve under that root.
- Do not introduce new top-level folders for datasets, checkpoints, models, or logs.
- Prefer `hackable.paths.resolve_storage_path()` and `hackable.paths.storage_layout()` over manual string concatenation.
- Keep tracked docs and code out of `cache/`. Keep large generated outputs out of `src/`, `scripts/`, and the repo root.

## Code Map

- `src/train_grpo.py`: main GRPO training entrypoint.
- `src/sft_gsm8k_boxed.py`: SFT baseline for boxed-only GSM8K.
- `src/eval_*.py`: evaluation entrypoints (GSM8K sweep/zeroshot, math Level 1, permanent checkpoints, truncated thinking).
- `src/hackable/config.py`: YAML dataclasses.
- `src/hackable/paths.py`: canonical storage layout helpers.
- `src/hackable/data_plugins.py`: dataset providers; HF split loading and GSM8K cache repair helpers.
- `src/hackable/reward_plugins.py`: reward functions.
- `src/hackable/objectives.py`: reward combination logic (e.g. token GRPO, length-penalty schedules).
- `src/hackable/permanent_checkpoint_callback.py`: permanent checkpoint writer.
- `src/hackable/thinking_kl_grpo_trainer.py`: `GRPOTrainer` subclass that scales the reference-policy KL term on completion tokens (see `thinking_kl_mask`).
- `src/hackable/thinking_kl_mask.py`: per-token KL multiplier from `thinking_inner_kl_weight` on tokens whose character span overlaps the **inner body only** between `<redacted_thinking>` and `</redacted_thinking>` (the XML-style tags themselves are not included in that span).

## Thinking KL tags

Prompts and completions use the exact markers **`<redacted_thinking>`** … **`</redacted_thinking>`** (substring `redacted_thinking`, not a shorter tag). Optional KL masking scales KL on tokens overlapping the inner reasoning text only; everywhere else KL uses weight `1.0`. Configure via `thinking_kl.inner_kl_weight` in experiment YAML (`1.0` = default TRL behavior).
- `src/hackable/attn_utils.py`: default attention (FlashAttention vs eager), optional cuDNN SDPA disable for stability.
- `src/hackable/utils.py`: repo path helpers, `configure_causal_lm_tokenizer` (left padding for decoder-only generation).
- `src/hackable/backends.py`: optional Liger + Transformers model/tokenizer loading.
- `src/hackable/registry.py` / `src/hackable/interfaces.py`: plugin registration for data/rewards/objectives.

## Working Agreement

- Before changing structure, inspect existing path assumptions in both `src/` and `scripts/`.
- When adding a new workflow, document it in `README.md` or `docs/repository-map.md`.
- Preserve user changes already present in the worktree unless explicitly asked to rewrite them.
