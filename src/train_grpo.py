from __future__ import annotations

import argparse
import inspect
import os
from pathlib import Path

import torch
import transformers
from accelerate.utils import set_seed
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig

import hackable  # noqa: F401
from hackable.attn_utils import maybe_disable_cudnn_sdp, resolve_attn_implementation
from hackable.config import ExperimentConfig, load_config
from hackable.paths import ensure_storage_layout, resolve_storage_path
from hackable.registry import build_data_provider, build_objective, build_reward
from hackable.permanent_checkpoint_callback import PermanentCheckpointCallback
from hackable.thinking_kl_grpo_trainer import ThinkingKLMaskedGRPOTrainer
from hackable.utils import configure_causal_lm_tokenizer, import_from_path, resolve_repo_path


def _resolve_model_reference(exp_model_name: str, model_path_override: str | None) -> str:
    if model_path_override:
        return str(resolve_repo_path(model_path_override))
    candidate = Path(exp_model_name)
    if candidate.is_absolute():
        return str(candidate.resolve())
    local = resolve_repo_path(exp_model_name)
    if local.exists():
        return str(local)
    return exp_model_name


def _resolve_output_dir(exp: ExperimentConfig) -> Path:
    out = resolve_storage_path(exp.trainer.output_dir, exp.storage.cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    return out


def _build_grpo_config(exp: ExperimentConfig) -> GRPOConfig:
    t = exp.trainer
    g = exp.generation
    out_dir = _resolve_output_dir(exp)

    kwargs: dict = {
        "output_dir": str(out_dir),
        "run_name": t.run_name,
        "num_train_epochs": t.num_train_epochs,
        "max_steps": t.max_steps,
        "per_device_train_batch_size": t.per_device_train_batch_size,
        "gradient_accumulation_steps": t.gradient_accumulation_steps,
        "learning_rate": t.learning_rate,
        "logging_steps": t.logging_steps,
        "save_steps": t.save_steps,
        "save_total_limit": t.save_total_limit,
        "bf16": t.bf16,
        "seed": t.seed,
        "report_to": t.report_to,
        "optim": t.optim,
        "gradient_checkpointing": t.gradient_checkpointing,
        "max_grad_norm": t.max_grad_norm,
        "lr_scheduler_type": t.lr_scheduler_type,
        "warmup_steps": t.warmup_steps,
        "lr_scheduler_kwargs": t.lr_scheduler_kwargs or {},
        "num_generations": g.num_generations,
        "max_completion_length": g.max_completion_length,
        "temperature": g.temperature,
        "top_p": g.top_p,
        "shuffle_dataset": t.shuffle_dataset,
        "remove_unused_columns": False,
    }
    kwargs.update(exp.grpo)
    if kwargs.get("max_steps", 0) == -1:
        kwargs["max_steps"] = -1
    return GRPOConfig(**kwargs)


def _truncate_prompt_text(text: str, tokenizer: transformers.PreTrainedTokenizerBase, max_length: int) -> str:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_length:
        return text
    cut = ids[-max_length:]
    return tokenizer.decode(cut, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Override experiment model.name / load weights from this checkpoint directory.",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Resume trainer state from this checkpoint directory or pass 'latest'.",
    )
    args = parser.parse_args()

    exp = load_config(args.config)
    set_seed(exp.trainer.seed)
    maybe_disable_cudnn_sdp()
    layout = ensure_storage_layout(exp.storage.cache_dir)
    cache_root = layout.root
    datasets_cache = layout.datasets
    os.environ.setdefault("WANDB_DIR", str(layout.wandb))

    provider = build_data_provider(exp.data.provider)
    samples = provider.load(
        split=exp.data.split,
        max_samples=exp.data.max_samples,
        cache_dir=str(datasets_cache),
    )
    model_ref = _resolve_model_reference(exp.model.name, args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        model_ref,
        trust_remote_code=exp.model.trust_remote_code,
        cache_dir=str(layout.models),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    configure_causal_lm_tokenizer(tokenizer)

    max_prompt_len = exp.generation.max_prompt_length
    rows = []
    for sample in samples:
        prompt = _truncate_prompt_text(sample.prompt, tokenizer, max_prompt_len)
        meta = dict(sample.metadata)
        rows.append({"prompt": prompt, "target": sample.target, "metadata": meta})
    train_ds = Dataset.from_list(rows)

    dtype = torch.bfloat16 if exp.trainer.bf16 else torch.float16
    attn_impl = resolve_attn_implementation(exp.model.attn_implementation)
    model = AutoModelForCausalLM.from_pretrained(
        model_ref,
        trust_remote_code=exp.model.trust_remote_code,
        cache_dir=str(layout.models),
        torch_dtype=dtype,
        attn_implementation=attn_impl,
    )

    if exp.objective.class_path:
        objective = import_from_path(exp.objective.class_path)(**exp.objective.kwargs)
    else:
        objective = build_objective(exp.objective.name, **exp.objective.kwargs)

    reward_kw = dict(exp.rewards.kwargs)
    if "length_penalty_reward" in objective.reward_names():
        lp_kw = reward_kw.setdefault("length_penalty_reward", {})
        lp_kw.setdefault("group_size", exp.generation.num_generations)
        lp_kw.setdefault("tokenizer_name", model_ref)
        lp_kw.setdefault("cache_dir", str(layout.models))

    reward_fns = {
        name: build_reward(name, **reward_kw.get(name, {})) for name in objective.reward_names()
    }

    combine_sig = inspect.signature(objective.combine_rewards)
    combine_accepts_step = "global_step" in combine_sig.parameters
    combine_accepts_trainer_state = "trainer_state" in combine_sig.parameters
    eff_sig = (
        inspect.signature(objective.effective_length_penalty_lambda)
        if hasattr(objective, "effective_length_penalty_lambda")
        else None
    )
    effective_accepts_trainer_state = (
        eff_sig is not None and "trainer_state" in eff_sig.parameters
    )

    def combined_reward(prompts: list[str], completions: list[str], **kwargs):
        targets = kwargs["target"]
        metas = kwargs["metadata"]
        reward_outputs = {}
        for name, fn in reward_fns.items():
            reward_outputs[name] = fn(
                prompts=prompts,
                completions=completions,
                references=targets,
                metadata=metas,
            )
        zeros = [0.0] * len(prompts)
        state = kwargs.get("trainer_state")
        gs = getattr(state, "global_step", None) if state is not None else None
        if combine_accepts_step and combine_accepts_trainer_state:
            totals = objective.combine_rewards(
                reward_outputs, zeros, global_step=gs, trainer_state=state
            )
        elif combine_accepts_step:
            totals = objective.combine_rewards(reward_outputs, zeros, global_step=gs)
        else:
            totals = objective.combine_rewards(reward_outputs, zeros)
        log_metric = kwargs.get("log_metric")
        if log_metric is not None and hasattr(objective, "effective_length_penalty_lambda"):
            if effective_accepts_trainer_state:
                lam_val = objective.effective_length_penalty_lambda(gs, trainer_state=state)
            else:
                lam_val = objective.effective_length_penalty_lambda(gs)
            log_metric("objective/length_penalty_lambda", float(lam_val))
        return totals

    grpo_args = _build_grpo_config(exp)
    # GRPOTrainer builds ref_model via TRL create_model_from_path(..., **model_init_kwargs) only.
    # Always align with the trainable model: TRL defaults + YAML grpo.model_init_kwargs can leave SDPA on,
    # which then hits cuDNN SDPA bugs even when the policy uses flash_attention_2.
    ref_mk = dict(grpo_args.model_init_kwargs or {})
    ref_mk["attn_implementation"] = attn_impl
    ref_mk.setdefault("dtype", "bfloat16" if exp.trainer.bf16 else "float16")
    ref_mk.setdefault("trust_remote_code", exp.model.trust_remote_code)
    ref_mk.setdefault("cache_dir", str(layout.models))
    grpo_args.model_init_kwargs = ref_mk

    inner_kl_w = float(exp.thinking_kl.inner_kl_weight)
    use_masked = inner_kl_w != 1.0 and float(getattr(grpo_args, "beta", 0.0) or 0.0) != 0.0
    if use_masked:
        grpo_args.use_liger_kernel = False

    trainer_cls = ThinkingKLMaskedGRPOTrainer
    perm_steps = int(exp.trainer.permanent_checkpoint_steps)
    perm_dir = str(exp.trainer.permanent_checkpoint_dir)
    callbacks = (
        [PermanentCheckpointCallback(perm_steps, perm_dir)]
        if perm_steps > 0
        else None
    )
    trainer = trainer_cls(
        model=model,
        reward_funcs=combined_reward,
        args=grpo_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    if callbacks:
        for cb in callbacks:
            if isinstance(cb, PermanentCheckpointCallback):
                cb.bind_trainer(trainer)
    trainer.thinking_inner_kl_weight = inner_kl_w
    trainer.thinking_kl_tokenizer = tokenizer

    resume_from_checkpoint = args.resume_from_checkpoint
    if resume_from_checkpoint and resume_from_checkpoint != "latest":
        resume_from_checkpoint = str(resolve_repo_path(resume_from_checkpoint))

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)


if __name__ == "__main__":
    main()
