"""Default attention backend for Transformers models (training, eval, backends)."""

from __future__ import annotations

import importlib.util
import os

import torch


def maybe_disable_cudnn_sdp() -> None:
    """
    PyTorch may route ``scaled_dot_product_attention`` through cuDNN; on some driver/GPU
    stacks that path fails with ``cuDNN Frontend error: No valid execution plans built``.
    FlashAttention2 is unaffected; this stabilizes SDPA / auto fallback paths.

    Set ``NEURALESE_DISABLE_CUDNN_SDPA=0`` to keep the default PyTorch cuDNN SDPA setting.
    """
    v = os.environ.get("NEURALESE_DISABLE_CUDNN_SDPA", "1")
    if str(v).strip().lower() in ("0", "false", "no", "off"):
        return
    if not torch.cuda.is_available():
        return
    try:
        torch.backends.cuda.enable_cudnn_sdp(False)
    except Exception:
        pass


def default_attn_implementation() -> str:
    """
    Prefer FlashAttention-2 when the package imports cleanly.
    If not, use ``eager`` (not ``sdpa``) to avoid cuDNN-backed SDPA failures on some stacks.
    """
    if importlib.util.find_spec("flash_attn") is not None:
        try:
            __import__("flash_attn")
            return "flash_attention_2"
        except Exception:
            pass
    return "eager"


def resolve_attn_implementation(raw: str | None) -> str:
    """Map YAML / CLI ``attn_implementation`` to a Transformers ``attn_implementation`` string."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default_attn_implementation()
    s = str(raw).strip().lower()
    if s in ("flash_attn", "flash", "flash_attention_2"):
        return "flash_attention_2"
    if s in ("sdpa", "eager"):
        return s
    raise ValueError(
        f"Unknown attn_implementation {raw!r}. "
        "Use flash_attention_2 (aliases: flash_attn, flash), sdpa, eager, or null for default."
    )
