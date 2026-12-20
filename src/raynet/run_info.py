"""Seed, device name, and the git commit of a run."""

from __future__ import annotations

import random
import subprocess
from pathlib import Path

import numpy as np
import torch


def git_commit(repo: Path | None = None) -> str:
    """Short git hash, with `+dirty` when the tree has changes. `unknown` if git fails."""
    if repo is None:
        repo = Path.cwd()
    try:
        commit = _git(repo, ["rev-parse", "--short", "HEAD"])
        dirty = _git(repo, ["status", "--porcelain"])
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if dirty:
        return f"{commit}+dirty"
    return commit


def _git(repo: Path, args: list[str]) -> str:
    """Run one git command in `repo` and return its stdout."""
    out = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return out.stdout.strip()


def default_device() -> str:
    """cuda when this machine has a GPU, otherwise cpu."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def device_name(device: str) -> str:
    """GPU name, or `cpu` when the run is not on a GPU."""
    text = str(device)
    if text.startswith("cuda") and torch.cuda.is_available():
        index = int(text.split(":", 1)[1]) if ":" in text else 0
        return torch.cuda.get_device_name(index)
    return "cpu"


def set_seed(seed: int) -> None:
    """Seed `random`, numpy, and torch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
