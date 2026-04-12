"""
Supervised fine-tune a causal LM on GSM8K with completion targets that are *only* ``\\boxed{answer}`` (no thinking).

Training uses TRL ``prompt``/``completion`` strings and ``completion_only_loss=True`` so we do not rely on chat
templates exposing ``{% generation %}`` (Unsloth templates often do not).

After training (main process only), runs GSM8K test eval with the same prompt format.

Launch with Accelerate DDP, e.g. 7 GPUs::

    accelerate launch --config_file configs/accelerate_ddp_7gpu.yaml --num_processes 7 \\
      src/sft_gsm8k_boxed.py --model_path ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from accelerate import Accelerator
from datasets import Dataset, load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

from hackable.attn_utils import maybe_disable_cudnn_sdp, resolve_attn_implementation
from hackable.paths import ensure_storage_layout
from hackable.reward_plugins import _extract_reference_answer_text, gsm8k_correctness_reward
from hackable.utils import configure_causal_lm_tokenizer, resolve_repo_path


USER_INSTRUCTION = (
    "Solve the problem. Reply with exactly one line of the form \\boxed{your_final_answer} "
    "and nothing else.\n\nProblem: "
)


def _resolve_local_model_dir(path: Path) -> Path:
    """Resolve HF hub cache layout or a plain checkpoint directory containing weights."""
    path = path.resolve()
    if (path / "config.json").is_file() or _has_weight_files(path):
        return path
    snap_root = path / "snapshots"
    if snap_root.is_dir():
        children = sorted(p for p in snap_root.iterdir() if p.is_dir())
        for child in reversed(children):
            if (child / "config.json").is_file() or _has_weight_files(child):
                return child.resolve()
        if children:
            return children[-1].resolve()
    raise FileNotFoundError(
        f"Could not resolve model directory under {path}. "
        "Pass a folder with config.json and weights, or .../models--org--name/ (hub cache)."
    )


def _has_weight_files(d: Path) -> bool:
    if not d.is_dir():
        return False
    if (d / "model.safetensors.index.json").is_file() or (d / "pytorch_model.bin.index.json").is_file():
        return True
    return any(d.glob("*.safetensors")) or (d / "pytorch_model.bin").is_file()


def _local_config_has_model_type(weights_dir: Path) -> bool:
    p = weights_dir / "config.json"
    if not p.is_file():
        return False
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(cfg.get("model_type"))


def _load_tokenizer(weights_dir: Path, hub_model_id: str) -> AutoTokenizer:
    tok: AutoTokenizer | None = None
    if (weights_dir / "tokenizer.json").is_file() or (weights_dir / "tokenizer_config.json").is_file():
        try:
            tok = AutoTokenizer.from_pretrained(str(weights_dir), trust_remote_code=True)
        except Exception:
            tok = None
    if tok is None:
        tok = AutoTokenizer.from_pretrained(hub_model_id, trust_remote_code=True)
    configure_causal_lm_tokenizer(tok)
    return tok


def _ensure_pad_token(tokenizer: AutoTokenizer) -> int:
    """
    TRL builds ``pad_token = args.pad_token or tokenizer.pad_token or tokenizer.eos_token`` and passes it to
    ``convert_tokens_to_ids``. Fast / partial caches often have ``eos_token`` and ``pad_token`` both ``None`` as
    *strings* while ``eos_token_id`` is set — so we sync IDs first, then strings, then add a dedicated pad if needed.

    Returns how many new vocabulary entries were added (caller must ``resize_token_embeddings`` if > 0).
    """
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if getattr(tokenizer, "pad_token_id", None) is None and eos_id is not None:
        tokenizer.pad_token_id = int(eos_id)

    if tokenizer.pad_token is None and tokenizer.pad_token_id is not None:
        piece = tokenizer.convert_ids_to_tokens(int(tokenizer.pad_token_id))
        if isinstance(piece, str) and piece:
            tokenizer.pad_token = piece
        elif isinstance(piece, list) and piece:
            tokenizer.pad_token = str(piece[0])

    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = str(tokenizer.eos_token)

    if tokenizer.pad_token is None:
        for literal in ("<|eot_id|>", "</s>", "<|end_of_text|>", "<|eos|>"):
            try:
                tid = tokenizer.convert_tokens_to_ids(literal)
            except (TypeError, ValueError, KeyError):
                continue
            unk = getattr(tokenizer, "unk_token_id", None)
            if tid is None or int(tid) < 0:
                continue
            if unk is not None and int(tid) == int(unk):
                continue
            tokenizer.pad_token = literal
            break

    added = 0
    if tokenizer.pad_token is None:
        added = int(
            tokenizer.add_special_tokens({"pad_token": "<|reserved_neuralese_pad|>"})
        )

    if tokenizer.pad_token is not None:
        tokenizer.pad_token = str(tokenizer.pad_token)

    if tokenizer.pad_token is None or tokenizer.pad_token_id is None:
        raise ValueError(
            "Could not configure pad_token for this tokenizer. Use --hub_model_id with a complete tokenizer."
        )
    return added


def _ensure_eos_token_string(tokenizer: AutoTokenizer) -> None:
    """
    TRL's ``add_eos`` does ``completion.endswith(eos_token)`` with ``processing_class.eos_token``.
    Partial caches can have ``eos_token_id`` set but ``eos_token`` still ``None``.
    """
    if tokenizer.eos_token is not None:
        tokenizer.eos_token = str(tokenizer.eos_token)
        return
    eid = getattr(tokenizer, "eos_token_id", None)
    if eid is not None:
        piece = tokenizer.convert_ids_to_tokens(int(eid))
        if isinstance(piece, str) and piece:
            tokenizer.eos_token = piece
            return
        if isinstance(piece, list) and piece:
            tokenizer.eos_token = str(piece[0])
            return
    for literal in ("<|eot_id|>", "</s>", "<|end_of_text|>", "<|eos|>"):
        try:
            tid = tokenizer.convert_tokens_to_ids(literal)
        except (TypeError, ValueError, KeyError):
            continue
        unk = getattr(tokenizer, "unk_token_id", None)
        if tid is None or int(tid) < 0:
            continue
        if unk is not None and int(tid) == int(unk):
            continue
        tokenizer.eos_token = literal
        return
    if tokenizer.pad_token is not None:
        tokenizer.eos_token = str(tokenizer.pad_token)
        return
    raise ValueError(
        "Could not set eos_token string (needed for TRL add_eos). Use --hub_model_id with a full tokenizer."
    )


def _load_causal_lm_for_sft(
    weights_dir: Path,
    hub_model_id: str,
    torch_dtype: torch.dtype,
    attn_implementation: str,
) -> AutoModelForCausalLM:
    """
    Unsloth / partial hub-cache snapshots often omit ``config.json`` or ``model_type``.
    In that case load ``AutoConfig`` from ``hub_model_id`` and weights from disk.
    """
    local = str(weights_dir)
    kwargs = {
        "torch_dtype": torch_dtype,
        "attn_implementation": attn_implementation,
        "trust_remote_code": True,
    }
    if _local_config_has_model_type(weights_dir):
        return AutoModelForCausalLM.from_pretrained(local, **kwargs)
    config = AutoConfig.from_pretrained(hub_model_id, trust_remote_code=True)
    return AutoModelForCausalLM.from_pretrained(local, config=config, **kwargs)


def _build_prompt_completion_dataset(
    split: str,
    dataset_cache: str | None,
    max_samples: int | None,
    tokenizer: AutoTokenizer,
) -> Dataset:
    """
    Plain-string ``prompt`` / ``completion`` rows so TRL uses ``completion_mask`` (loss on completion only).

    Unsloth/Llama chat templates in the wild often lack HuggingFace's ``{% generation %}`` markers; with
    ``messages`` + ``assistant_only_loss=True``, ``return_assistant_tokens_mask`` then yields no assistant
    tokens and TRL raises.
    """
    raw = load_dataset("openai/gsm8k", "main", split=split, cache_dir=dataset_cache)
    if max_samples is not None and max_samples > 0:
        raw = raw.select(range(min(max_samples, len(raw))))

    prompts: list[str] = []
    completions: list[str] = []
    for row in raw:
        q = str(row["question"])
        ref = _extract_reference_answer_text(str(row["answer"]))
        if not ref:
            continue
        user_turn = [{"role": "user", "content": USER_INSTRUCTION + q}]
        prompt = tokenizer.apply_chat_template(
            user_turn,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(prompt)
        completions.append(f"\\boxed{{{ref}}}")

    return Dataset.from_dict({"prompt": prompts, "completion": completions})


@torch.no_grad()
def _eval_gsm8k_boxed(
    model_dir: Path,
    tokenizer: AutoTokenizer,
    hub_model_id: str,
    n_pad_added: int,
    dataset_cache: str | None,
    max_samples: int,
    batch_size: int,
    device: torch.device,
) -> dict:
    model = _load_causal_lm_for_sft(
        model_dir,
        hub_model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation=resolve_attn_implementation(None),
    )
    if n_pad_added > 0:
        model.resize_token_embeddings(len(tokenizer))
    model.to(device)
    model.eval()
    configure_causal_lm_tokenizer(tokenizer)

    raw = load_dataset("openai/gsm8k", "main", split="test", cache_dir=dataset_cache)
    n = len(raw) if max_samples < 0 else min(max_samples, len(raw))
    raw = raw.select(range(n))

    prompts: list[str] = []
    refs: list[str] = []
    metas: list[dict] = []
    for i in range(len(raw)):
        q = str(raw[i]["question"])
        user_msg = USER_INSTRUCTION + q
        messages = [{"role": "user", "content": user_msg}]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        prompts.append(prompt)
        refs.append(str(raw[i]["answer"]))
        metas.append({"sample_index": i})

    completions: list[str] = []
    max_prompt_len = 512
    max_new = 64
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        enc = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_len,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        plens = enc["attention_mask"].sum(dim=1).tolist()
        for bi in range(out.size(0)):
            gen_ids = out[bi, int(plens[bi]) :]
            completions.append(tokenizer.decode(gen_ids, skip_special_tokens=True))

    scores = gsm8k_correctness_reward(
        prompts=prompts,
        completions=completions,
        references=refs,
        metadata=metas,
    )
    acc = sum(scores) / len(scores) if scores else 0.0
    return {
        "accuracy": float(acc),
        "num_examples": len(scores),
        "split": "test",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    layout = ensure_storage_layout()
    parser.add_argument(
        "--model_path",
        type=str,
        default=str(layout.models / "models--unsloth--Llama-3.2-3B-Instruct"),
        help="HF cache repo dir or snapshot (weights); config may be incomplete for Unsloth caches.",
    )
    parser.add_argument(
        "--hub_model_id",
        type=str,
        default="meta-llama/Llama-3.2-3B-Instruct",
        help="Used for AutoConfig (and tokenizer fallback) when the local snapshot has no valid config.json / model_type.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(layout.runs / "sft_gsm8k_boxed"),
    )
    parser.add_argument("--dataset_cache_dir", type=str, default=str(layout.datasets))
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_train_samples", type=int, default=-1, help="<=0 means all train examples.")
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_max_samples", type=int, default=500, help="GSM8K test examples after training; -1 = all.")
    parser.add_argument("--eval_batch_size", type=int, default=4)
    args = parser.parse_args()

    set_seed(args.seed)
    maybe_disable_cudnn_sdp()
    model_path = _resolve_local_model_dir(Path(args.model_path))
    output_dir = resolve_repo_path(args.output_dir)
    dataset_cache = str(resolve_repo_path(args.dataset_cache_dir))
    Path(dataset_cache).mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    accelerator = Accelerator()
    is_main = accelerator.is_main_process

    max_train = None if args.max_train_samples <= 0 else args.max_train_samples
    disk_name = "train_prompt_completion_dataset"
    if is_main:
        build_tok = _load_tokenizer(model_path, args.hub_model_id)
        try:
            _ensure_pad_token(build_tok)
        except ValueError:
            build_tok = AutoTokenizer.from_pretrained(args.hub_model_id, trust_remote_code=True)
            configure_causal_lm_tokenizer(build_tok)
            _ensure_pad_token(build_tok)
        _ensure_eos_token_string(build_tok)
        train_ds = _build_prompt_completion_dataset("train", dataset_cache, max_train, build_tok)
        train_ds.save_to_disk(str(output_dir / disk_name))
    accelerator.wait_for_everyone()
    from datasets import load_from_disk

    train_ds = load_from_disk(str(output_dir / disk_name))

    tokenizer = _load_tokenizer(model_path, args.hub_model_id)
    try:
        n_pad_added = _ensure_pad_token(tokenizer)
    except ValueError:
        tokenizer = AutoTokenizer.from_pretrained(args.hub_model_id, trust_remote_code=True)
        configure_causal_lm_tokenizer(tokenizer)
        n_pad_added = _ensure_pad_token(tokenizer)
    _ensure_eos_token_string(tokenizer)

    torch_dtype = torch.bfloat16
    model = _load_causal_lm_for_sft(
        model_path,
        args.hub_model_id,
        torch_dtype=torch_dtype,
        attn_implementation=resolve_attn_implementation(None),
    )
    if n_pad_added > 0:
        model.resize_token_embeddings(len(tokenizer))

    training_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=True,
        max_length=args.max_length,
        assistant_only_loss=False,
        completion_only_loss=True,
        packing=False,
        dataset_num_proc=1,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
        pad_token=str(tokenizer.pad_token),
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(output_dir / "final_model"))
    if is_main:
        tokenizer.save_pretrained(str(output_dir / "final_model"))

    accelerator.wait_for_everyone()

    if is_main:
        eval_root = output_dir / "final_model"
        eval_tok = _load_tokenizer(eval_root, args.hub_model_id)
        try:
            n_pad_eval = _ensure_pad_token(eval_tok)
        except ValueError:
            eval_tok = AutoTokenizer.from_pretrained(args.hub_model_id, trust_remote_code=True)
            configure_causal_lm_tokenizer(eval_tok)
            n_pad_eval = _ensure_pad_token(eval_tok)
        _ensure_eos_token_string(eval_tok)
        metrics = _eval_gsm8k_boxed(
            eval_root,
            eval_tok,
            args.hub_model_id,
            n_pad_eval,
            dataset_cache,
            args.eval_max_samples,
            args.eval_batch_size,
            torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
        )
        print("GSM8K test (boxed-only format):", metrics)
        (output_dir / "gsm8k_test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print("Wrote", output_dir / "gsm8k_test_metrics.json")


if __name__ == "__main__":
    main()
