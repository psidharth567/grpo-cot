"""GSM8K zero-shot eval for a single checkpoint (same pipeline as eval_sweep_models)."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

from eval_sweep_models import (
    _init_distributed,
    _load_yaml,
    _resolve_local_model_dir,
    _summarize,
    evaluate_one_model,
)
from hackable.utils import resolve_repo_path


def _model_dir_from_env() -> str:
    for key in ("MODEL_PATH", "MODEL_DIR"):
        v = os.environ.get(key)
        if v:
            return v
    raise SystemExit(
        "Set MODEL_PATH or MODEL_DIR to the checkpoint directory "
        "(e.g. artifacts/sweeps/kl_0/run_foo/checkpoints/permanent/checkpoint-1871)."
    )


def _eval_max_samples() -> int:
    if "EVAL_MAX_SAMPLES" in os.environ:
        return int(os.environ["EVAL_MAX_SAMPLES"])
    if "MAX_SAMPLES" in os.environ:
        return int(os.environ["MAX_SAMPLES"])
    return -1


def main() -> None:
    rank, _, _ = _init_distributed()
    base_cfg_path = str(resolve_repo_path(os.environ.get("BASE_CONFIG", "configs/grpo_llama32_3b_bf16.yaml")))
    base_cfg = copy.deepcopy(_load_yaml(base_cfg_path))
    gen = base_cfg.setdefault("generation", {})
    if os.environ.get("MAX_NEW_TOKENS"):
        gen["max_completion_length"] = int(os.environ["MAX_NEW_TOKENS"])
    if os.environ.get("MAX_PROMPT_LENGTH"):
        gen["max_prompt_length"] = int(os.environ["MAX_PROMPT_LENGTH"])

    model_dir = _resolve_local_model_dir(base_cfg, _model_dir_from_env())
    eval_max = _eval_max_samples()
    batch_size = int(os.environ.get("BATCH_SIZE", "4"))

    records = evaluate_one_model(
        model_dir=model_dir,
        base_cfg=base_cfg,
        eval_max_samples=eval_max,
        batch_size=batch_size,
    )

    if rank != 0:
        return

    out = resolve_repo_path(os.environ.get("OUTPUT_PATH", "artifacts/eval/gsm8k_zeroshot_answers.jsonl"))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in records:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")

    summary = _summarize(records, str(model_dir))
    summary["outputs_jsonl"] = str(out.resolve())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
