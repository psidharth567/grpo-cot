#!/usr/bin/env python3
from __future__ import annotations

import argparse
import inspect
import os
from pathlib import Path

from huggingface_hub import HfApi, create_repo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload a local folder to a Hugging Face dataset repo."
    )
    parser.add_argument(
        "--folder-path",
        type=str,
        default=".",
        help="Local folder to upload (default: current directory).",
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
        "--private",
        action="store_true",
        help="Create repo as private (default is public).",
    )
    parser.add_argument(
        "--path-in-repo",
        type=str,
        default=".",
        help="Destination path inside HF repo (default: repo root).",
    )
    parser.add_argument(
        "--commit-message",
        type=str,
        default="temporary cluster migration upload",
        help="Commit message for upload.",
    )
    parser.add_argument(
        "--ignore",
        type=str,
        nargs="*",
        default=[
            "**/.git/**",
            "**/__pycache__/**",
            "**/*.pyc",
            "**/*.pyo",
            "**/.DS_Store",
        ],
        help="Glob patterns to ignore during upload.",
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

    folder = Path(args.folder_path).resolve()
    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

    repo_id = f"{args.username}/{args.repo_name}"
    api = HfApi(token=token)

    # Create repo if needed; no-op if already exists.
    create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=bool(args.private),
        exist_ok=True,
        token=token,
    )

    large_sig = inspect.signature(api.upload_large_folder)
    large_params = set(large_sig.parameters.keys())
    upload_kwargs = {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "folder_path": str(folder),
        "ignore_patterns": args.ignore,
    }
    if "token" in large_params:
        upload_kwargs["token"] = token
    # Some huggingface_hub versions support path_in_repo for large uploads,
    # others do not. Pass it only when supported.
    if "path_in_repo" in large_params:
        upload_kwargs["path_in_repo"] = args.path_in_repo
    elif args.path_in_repo not in (".", "", "/"):
        print(
            "Warning: this huggingface_hub version does not support "
            "`path_in_repo` for upload_large_folder; uploading to repo root."
        )

    api.upload_large_folder(**upload_kwargs)

    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    print(f"Upload complete: https://huggingface.co/datasets/{repo_id}")
    print(f"Latest commit: {info.sha}")


if __name__ == "__main__":
    main()

