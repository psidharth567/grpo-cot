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
- `src/eval_*.py`: evaluation entrypoints.
- `src/hackable/config.py`: YAML dataclasses.
- `src/hackable/paths.py`: canonical storage layout helpers.
- `src/hackable/data_plugins.py`: dataset providers.
- `src/hackable/reward_plugins.py`: reward functions.
- `src/hackable/objectives.py`: reward combination logic.
- `src/hackable/permanent_checkpoint_callback.py`: permanent checkpoint writer.

## Working Agreement

- Before changing structure, inspect existing path assumptions in both `src/` and `scripts/`.
- When adding a new workflow, document it in `README.md` or `docs/repository-map.md`.
- Preserve user changes already present in the worktree unless explicitly asked to rewrite them.
