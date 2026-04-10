#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import snapshot_download


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download a Hugging Face dataset repo snapshot to local disk."
    )
    parser.add_argument(
        "--repo-name",
        type=str,
        default="neuralese-move",
        help="HF dataset repo name under the username.",
    )
    parser.add_argument(
        "--username",
        type=str,
        default="psidharth567",
        help="HF username/org (default: psidharth567).",
    )
    parser.add_argument(
        "--local-dir",
        type=str,
        default="./neuralese",
        help="Where to download the repo snapshot locally.",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Optional branch/tag/commit to download.",
    )
    parser.add_argument(
        "--hf-token",
        type=str,
        default=os.environ.get("HF_TOKEN", ""),
        help="HF token (or set HF_TOKEN env var).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    token = args.hf_token.strip()
    if not token:
        raise RuntimeError("Missing HF token. Set HF_TOKEN or pass --hf-token.")

    repo_id = f"{args.username}/{args.repo_name}"
    local_dir = Path(args.local_dir).resolve()
    local_dir.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    snapshot_path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        revision=args.revision,
        token=token,
    )
    print(f"Downloaded snapshot to: {snapshot_path}")


if __name__ == "__main__":
    main()

