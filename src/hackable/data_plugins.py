from __future__ import annotations

import os
import shutil
import warnings
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from .interfaces import TrainingSample
from .registry import register_data_provider


@contextmanager
def _serialized_hf_dataset_download():
    """
    Serialize Hugging Face ``datasets`` downloads/prepare across processes.

    Multi-GPU ``accelerate launch`` otherwise races on the same ``cache_dir`` and can
    leave a half-written tree (e.g. missing ``dataset_info.json``).
    """
    root = Path.home() / ".cache" / "neuralese"
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / "hf_dataset_download.lock"
    try:
        from filelock import FileLock

        with FileLock(str(lock_path), timeout=7200):
            yield
    except ImportError:
        yield


def _repair_incomplete_builder_cache(cache_dir: str) -> None:
    """
    Hugging Face ``datasets`` may expect a builder hash directory that has *.arrow files
    from an older download but no ``dataset_info.json``. A sibling hash can hold the
    metadata; copying it restores offline loads (common for ``openai/gsm8k``).
    """
    root = Path(cache_dir)
    if not root.is_dir():
        return
    for dataset_dir in root.iterdir():
        if not dataset_dir.is_dir() or not dataset_dir.name.endswith("___gsm8k"):
            continue
        main_dir = dataset_dir / "main"
        if not main_dir.is_dir():
            continue
        for version_dir in main_dir.iterdir():
            if not version_dir.is_dir():
                continue
            hash_dirs = [p for p in version_dir.iterdir() if p.is_dir()]
            if len(hash_dirs) < 2:
                continue
            complete: list[Path] = []
            incomplete: list[Path] = []
            for h in hash_dirs:
                info = h / "dataset_info.json"
                train_a = h / "gsm8k-train.arrow"
                test_a = h / "gsm8k-test.arrow"
                if train_a.is_file() and test_a.is_file() and info.is_file():
                    complete.append(h)
                elif train_a.is_file() and test_a.is_file() and not info.is_file():
                    incomplete.append(h)
            if not complete or not incomplete:
                continue
            src_info = complete[0] / "dataset_info.json"
            if not src_info.is_file():
                continue
            for inc in incomplete:
                dst = inc / "dataset_info.json"
                if dst.is_file():
                    continue
                try:
                    shutil.copy2(src_info, dst)
                    warnings.warn(
                        f"Copied dataset_info.json from {complete[0].name} into {inc.name} "
                        f"under {version_dir} so offline dataset loads succeed.",
                        UserWarning,
                        stacklevel=2,
                    )
                except OSError:
                    pass


def _load_hf_split(
    path: str,
    split: str,
    cache_dir: str | None,
    config_name: str | None = None,
):
    from datasets import load_dataset

    def _one(cache_root: str | None):
        if config_name is not None:
            return load_dataset(path, config_name, split=split, cache_dir=cache_root)
        return load_dataset(path, split=split, cache_dir=cache_root)

    extra = os.environ.get("HF_DATASETS_CACHE")
    ordered_roots: list[str | None] = []
    for root in (cache_dir, extra, None):
        if root is not None and str(root).strip() == "":
            continue
        if root in ordered_roots:
            continue
        ordered_roots.append(root)

    tried: list[str] = []
    last_exc: BaseException | None = None
    with _serialized_hf_dataset_download():
        for cache_root in ordered_roots:
            if cache_root is not None:
                _repair_incomplete_builder_cache(cache_root)
            else:
                try:
                    from datasets.config import HF_DATASETS_CACHE as _hf_ds_cache

                    _repair_incomplete_builder_cache(str(_hf_ds_cache))
                except Exception:
                    pass
            label = cache_root if cache_root is not None else "default_hf_datasets_cache"
            try:
                return _one(cache_root)
            except FileNotFoundError as exc:
                last_exc = exc
                tried.append(label)
                continue

    eg = (
        f"load_dataset({path!r}, {config_name!r}, split={split!r}, cache_dir={cache_dir!r})"
        if config_name is not None
        else f"load_dataset({path!r}, split={split!r}, cache_dir={cache_dir!r})"
    )
    hint = (
        f"Could not load Hugging Face dataset path={path!r} split={split!r}. "
        f"Tried cache roots: {tried}. "
        "Eval uses GSM8K split 'test' (training uses 'train'); ensure the 'test' split is cached. "
        "If a cache folder has *.arrow but is missing dataset_info.json for the builder hash your "
        "`datasets` version expects, re-download once with HF_DATASETS_OFFLINE=0 HF_HUB_OFFLINE=0, "
        "or copy dataset_info.json from a complete sibling hash directory under the same dataset. "
        f"Example: {eg}."
    )
    raise RuntimeError(hint) from last_exc


PROMPT_PREFIX = (
    "Solve the following math problem.\n"
    "Think step-by-step inside <think>...</think> tags.\n"
    "Then output only the final answer in LaTeX boxed format.\n"
    "Do not include any words or explanations outside the tags/boxed answer.\n"
    "Output format must be exactly:\n"
    "<think>your reasoning</think>\n"
    "\\boxed{your_final_answer}\n\n"
)


def _build_math_prompt(question: str) -> str:
    user_content = f"{PROMPT_PREFIX}Question: {question}"
    # Chat-style prefill so decoding starts after "assistant:".
    return f"user: {user_content}\nassistant:"


def _interleave_samples(
    left: list[TrainingSample], right: list[TrainingSample]
) -> list[TrainingSample]:
    output: list[TrainingSample] = []
    width = max(len(left), len(right))
    for idx in range(width):
        if idx < len(left):
            output.append(left[idx])
        if idx < len(right):
            output.append(right[idx])
    return output


def _slice_if_needed(
    samples: list[TrainingSample], max_samples: int | None
) -> list[TrainingSample]:
    if max_samples is None:
        return samples
    return samples[: max(0, max_samples)]


class _MathProviderBase:
    dataset_name = "EleutherAI/hendrycks_math"
    dataset_configs = (
        "algebra",
        "counting_and_probability",
        "geometry",
        "intermediate_algebra",
        "number_theory",
        "prealgebra",
        "precalculus",
    )

    def __init__(self, levels: tuple[str, ...]):
        self.levels = levels

    def load(
        self,
        split: str,
        max_samples: int | None = None,
        cache_dir: str | None = None,
    ) -> list[TrainingSample]:
        try:
            import datasets  # noqa: F401
        except Exception as exc:
            raise RuntimeError(
                "datasets is required for Hendrycks MATH providers. Install dependencies first."
            ) from exc

        level_set = {level.strip() for level in self.levels}

        output: list[TrainingSample] = []
        for config_name in self.dataset_configs:
            rows = _load_hf_split(
                self.dataset_name,
                split,
                cache_dir,
                config_name=config_name,
            )
            for row in rows:
                level = str(row.get("level", "")).strip()
                if level not in level_set:
                    continue
                question = str(row.get("problem", ""))
                target = str(row.get("solution", ""))
                output.append(
                    TrainingSample(
                        prompt=_build_math_prompt(question),
                        target=target,
                        metadata={
                            "dataset": "hendrycks_math",
                            "subject": config_name,
                            "level": level,
                        },
                    )
                )
                if max_samples is not None and len(output) >= max_samples:
                    return output
        return output


@register_data_provider("gsm8k")
class GSM8KProvider:
    def __init__(self, dataset_name: str = "openai/gsm8k", subset: str = "main"):
        self.dataset_name = dataset_name
        self.subset = subset

    def load(
        self,
        split: str,
        max_samples: int | None = None,
        cache_dir: str | None = None,
    ) -> list[TrainingSample]:
        try:
            import datasets  # noqa: F401
        except Exception as exc:
            raise RuntimeError(
                "datasets is required for GSM8K provider. Install dependencies first."
            ) from exc

        rows = _load_hf_split(
            self.dataset_name,
            split,
            cache_dir,
            config_name=self.subset,
        )
        if max_samples is not None:
            rows = rows.select(range(min(max_samples, len(rows))))

        output: list[TrainingSample] = []
        for sample_index, row in enumerate(rows):
            prompt = _build_math_prompt(str(row["question"]))
            output.append(
                TrainingSample(
                    prompt=prompt,
                    target=row["answer"],
                    metadata={
                        "dataset": "gsm8k",
                        "sample_index": int(sample_index),
                        "split": str(split),
                    },
                )
            )
        return output


@register_data_provider("math_level_1")
class MathLevel1Provider(_MathProviderBase):
    def __init__(self):
        super().__init__(levels=("Level 1",))


@register_data_provider("math_level_2")
class MathLevel2Provider(_MathProviderBase):
    def __init__(self):
        super().__init__(levels=("Level 2",))


@register_data_provider("math_level_3")
class MathLevel3Provider(_MathProviderBase):
    def __init__(self):
        super().__init__(levels=("Level 3",))


@register_data_provider("math_level_4")
class MathLevel4Provider(_MathProviderBase):
    def __init__(self):
        super().__init__(levels=("Level 4",))


@register_data_provider("math_level_5")
class MathLevel5Provider(_MathProviderBase):
    def __init__(self):
        super().__init__(levels=("Level 5",))


@register_data_provider("math_levels_12")
class MathLevels12Provider(_MathProviderBase):
    def __init__(self):
        super().__init__(levels=("Level 1", "Level 2"))


@register_data_provider("math_levels_345")
class MathLevels345Provider(_MathProviderBase):
    def __init__(self):
        super().__init__(levels=("Level 3", "Level 4", "Level 5"))


@register_data_provider("gsm8k_math_stage12")
class GSM8KMathStage12Provider:
    def load(
        self,
        split: str,
        max_samples: int | None = None,
        cache_dir: str | None = None,
    ) -> list[TrainingSample]:
        gsm = GSM8KProvider().load(split=split, max_samples=None, cache_dir=cache_dir)
        math12 = MathLevels12Provider().load(
            split=split, max_samples=None, cache_dir=cache_dir
        )
        mixed = _interleave_samples(gsm, math12)
        return _slice_if_needed(mixed, max_samples)


@register_data_provider("gsm8k_math_curriculum")
class GSM8KMathCurriculumProvider:
    def load(
        self,
        split: str,
        max_samples: int | None = None,
        cache_dir: str | None = None,
    ) -> list[TrainingSample]:
        if max_samples is None:
            stage12_budget = None
            stage345_budget = None
        else:
            stage12_budget = (max_samples + 1) // 2
            stage345_budget = max_samples // 2

        stage12 = GSM8KMathStage12Provider().load(
            split=split, max_samples=stage12_budget, cache_dir=cache_dir
        )
        stage345 = MathLevels345Provider().load(
            split=split, max_samples=stage345_budget, cache_dir=cache_dir
        )

        # Curriculum order: first easier mixed set, then harder levels.
        return stage12 + stage345


def to_dataset_rows(samples: list[TrainingSample]) -> list[dict]:
    return [asdict(sample) for sample in samples]
