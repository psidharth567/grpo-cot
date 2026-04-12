"""
GSM8K eval with the same short ``<think>...</think>`` tags as ``data_plugins.PROMPT_PREFIX``.

The inner span is truncated to at most ``--think_inner_token_limit`` tokenizer tokens (a close tag
is forced if the model would exceed that, including when it closes late). Then greedy generation
continues for the boxed answer.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

import hackable  # noqa: F401
from hackable.attn_utils import maybe_disable_cudnn_sdp, resolve_attn_implementation
from hackable.data_plugins import GSM8KProvider
from hackable.paths import resolve_storage_path, storage_layout
from hackable.reward_plugins import gsm8k_correctness_reward
from hackable.utils import configure_causal_lm_tokenizer, resolve_repo_path

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


def _greedy_generate_rest(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    cur: torch.Tensor,
    plen: int,
    max_new_tokens: int,
    device: torch.device,
) -> str:
    """Continue greedy from ``cur``; completion length (after prompt) is capped by ``max_new_tokens``."""
    generated = int(cur.shape[1]) - plen
    remaining = max_new_tokens - generated
    if remaining <= 0:
        return tokenizer.decode(cur[0, plen:], skip_special_tokens=False)
    attn = torch.ones_like(cur, device=device)
    rest = model.generate(
        cur,
        attention_mask=attn,
        max_new_tokens=remaining,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(rest[0, plen:], skip_special_tokens=False)


def _load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _model_dtype(cfg: dict) -> torch.dtype:
    return torch.bfloat16 if bool(cfg.get("trainer", {}).get("bf16", True)) else torch.float16


def _get_cache_paths(base_cfg: dict) -> tuple[Path, Path]:
    layout = storage_layout(base_cfg.get("storage", {}).get("cache_dir", "cache"))
    return layout.datasets, layout.models


def _dist_info() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return rank, world_size, local_rank


def _init_distributed() -> tuple[int, int, int]:
    rank, world_size, local_rank = _dist_info()
    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, init_method="env://")
    return rank, world_size, local_rank


def _resolve_local_model_dir(base_cfg: dict, model_dir: str) -> Path:
    candidate = Path(model_dir)
    if candidate.is_absolute() and candidate.exists():
        return candidate.resolve()
    repo_local = resolve_repo_path(model_dir)
    if repo_local.exists():
        return repo_local
    prefixed = resolve_storage_path(model_dir, base_cfg.get("storage", {}).get("cache_dir", "cache"))
    if prefixed.exists():
        return prefixed
    raise FileNotFoundError(f"Model directory not found: {model_dir}")


@torch.no_grad()
def generate_truncated_thinking(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompt: str,
    device: torch.device,
    inner_token_limit: int,
    max_new_tokens: int,
) -> str:
    """
    Inner reasoning is **always** at most ``inner_token_limit`` tokenizer tokens: we never keep a
    longer span. If the model emits ``</redacted_thinking>`` after more than that many inner tokens,
    we rewrite the prefix to the first ``inner_token_limit`` inner tokens, then ``</redacted_thinking>``,
    then greedy-decode the boxed answer. If there is no close tag yet but inner already has that many
    tokens, we force the close tag and decode.
    """
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096)
    input_ids = enc["input_ids"].to(device)
    plen = int(input_ids.shape[1])
    prompt_ids = input_ids.clone()

    cur = input_ids.clone()
    generated_count = 0

    def rewrite_and_continue(gen_text: str, after_open_idx: int, inner_text: str) -> str:
        inner_ids = tokenizer.encode(inner_text, add_special_tokens=False)
        inner_cut = inner_ids[:inner_token_limit]
        inner_str = tokenizer.decode(inner_cut, skip_special_tokens=False)
        fixed_comp = gen_text[:after_open_idx] + inner_str + THINK_CLOSE + "\n"
        comp_ids = tokenizer.encode(fixed_comp, add_special_tokens=False)
        comp_t = torch.tensor([comp_ids], dtype=torch.long, device=device)
        new_cur = torch.cat([prompt_ids, comp_t], dim=-1)
        return _greedy_generate_rest(model, tokenizer, new_cur, plen, max_new_tokens, device)

    while generated_count < max_new_tokens:
        out = model(cur)
        next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        cur = torch.cat([cur, next_id], dim=-1)
        generated_count += 1

        gen_text = tokenizer.decode(cur[0, plen:], skip_special_tokens=False)

        # If the model never opens thinking, fall back to normal greedy (much faster).
        if generated_count >= 128 and THINK_OPEN not in gen_text:
            return _greedy_generate_rest(model, tokenizer, cur, plen, max_new_tokens, device)

        if THINK_OPEN not in gen_text:
            continue

        after_open_idx = gen_text.find(THINK_OPEN) + len(THINK_OPEN)
        after_open = gen_text[after_open_idx:]

        if THINK_CLOSE in after_open:
            inner_part, _rest = after_open.split(THINK_CLOSE, 1)
            n_inner = len(tokenizer.encode(inner_part, add_special_tokens=False))
            if n_inner > inner_token_limit:
                return rewrite_and_continue(gen_text, after_open_idx, inner_part)
            return _greedy_generate_rest(model, tokenizer, cur, plen, max_new_tokens, device)

        inner_ids = tokenizer.encode(after_open, add_special_tokens=False)
        if len(inner_ids) >= inner_token_limit:
            inner_str = tokenizer.decode(inner_ids[:inner_token_limit], skip_special_tokens=False)
            fixed_comp = gen_text[:after_open_idx] + inner_str + THINK_CLOSE + "\n"
            comp_ids = tokenizer.encode(fixed_comp, add_special_tokens=False)
            comp_t = torch.tensor([comp_ids], dtype=torch.long, device=device)
            cur = torch.cat([prompt_ids, comp_t], dim=-1)
            return _greedy_generate_rest(model, tokenizer, cur, plen, max_new_tokens, device)

    return tokenizer.decode(cur[0, plen:], skip_special_tokens=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/grpo_llama32_3b_bf16.yaml")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Checkpoint directory (e.g. artifacts/.../checkpoints/permanent/checkpoint-...).",
    )
    parser.add_argument("--think_inner_token_limit", type=int, default=5)
    parser.add_argument("--max_samples", type=int, default=-1, help="GSM8K test examples; -1 = all.")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    rank, world_size, local_rank = _init_distributed()
    maybe_disable_cudnn_sdp()
    base_cfg = _load_yaml(str(resolve_repo_path(args.config)))
    model_dir = _resolve_local_model_dir(base_cfg, args.model_path)
    datasets_cache, models_cache = _get_cache_paths(base_cfg)
    dtype = _model_dtype(base_cfg)
    model_name_fallback = str(base_cfg["model"]["name"])
    model_cfg = base_cfg.get("model") or {}
    trust_remote_code = bool(model_cfg.get("trust_remote_code", True))
    attn_impl = resolve_attn_implementation(model_cfg.get("attn_implementation"))
    max_prompt_len = int(base_cfg.get("generation", {}).get("max_prompt_length", 512))

    local_files_only = os.environ.get("LOCAL_FILES_ONLY", "0").strip() in ("1", "true", "True")

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_dir),
            trust_remote_code=trust_remote_code,
            cache_dir=str(models_cache),
            local_files_only=local_files_only,
        )
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name_fallback,
            trust_remote_code=trust_remote_code,
            cache_dir=str(models_cache),
            local_files_only=local_files_only,
        )
    configure_causal_lm_tokenizer(tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        trust_remote_code=trust_remote_code,
        cache_dir=str(models_cache),
        torch_dtype=dtype,
        local_files_only=local_files_only,
        attn_implementation=attn_impl,
    )
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    model.to(device)
    model.eval()

    provider = GSM8KProvider()
    eval_max = None if args.max_samples < 0 else args.max_samples
    all_samples = provider.load(
        split="test",
        max_samples=eval_max,
        cache_dir=str(datasets_cache),
    )
    indices = list(range(rank, len(all_samples), world_size))
    local_samples = [all_samples[i] for i in indices]

    records: list[dict] = []
    for sample in local_samples:
        prompt = sample.prompt
        if len(tokenizer.encode(prompt)) > max_prompt_len:
            # Match eval_sweep style: truncate prompt text is complex; skip ultra-long for this script
            enc = tokenizer(prompt, truncation=True, max_length=max_prompt_len, return_tensors="pt")
            prompt = tokenizer.decode(enc["input_ids"][0], skip_special_tokens=False)

        completion = generate_truncated_thinking(
            model,
            tokenizer,
            prompt,
            device,
            inner_token_limit=args.think_inner_token_limit,
            max_new_tokens=args.max_new_tokens,
        )
        score = gsm8k_correctness_reward(
            prompts=[prompt],
            completions=[completion],
            references=[sample.target],
            metadata=[sample.metadata],
        )[0]
        records.append(
            {
                "sample_index": sample.metadata.get("sample_index", -1),
                "correctness": float(score),
                "prompt": prompt,
                "reference": sample.target,
                "completion": completion,
            }
        )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if dist.is_initialized():
        gathered: list[list[dict] | None] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, records)
        merged: list[dict] = []
        for part in gathered:
            if part:
                merged.extend(part)
    else:
        merged = records

    if rank != 0:
        return

    merged.sort(key=lambda r: int(r.get("sample_index", 0)))
    acc = sum(r["correctness"] for r in merged) / len(merged) if merged else 0.0
    summary = {
        "model_dir": str(model_dir),
        "think_inner_token_limit": args.think_inner_token_limit,
        "max_new_tokens": args.max_new_tokens,
        "num_examples": len(merged),
        "accuracy": float(acc),
    }
    print(json.dumps(summary, indent=2))

    out = os.environ.get("OUTPUT_PATH")
    if out:
        p = resolve_repo_path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as handle:
            for row in merged:
                handle.write(json.dumps(row, ensure_ascii=True) + "\n")
        meta_path = p.with_suffix(".summary.json")
        meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("Wrote", p, "and", meta_path)


if __name__ == "__main__":
    main()
