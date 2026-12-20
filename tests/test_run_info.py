"""Seed, device name, and git commit."""

import re
from pathlib import Path

import numpy as np
import torch

from raynet.run_info import device_name, git_commit, set_seed


def test_set_seed_repeats():
    """The same seed gives the same numpy and torch draws."""
    set_seed(123)
    a_np = np.random.rand()
    a_th = torch.rand(1).item()
    set_seed(123)
    assert np.random.rand() == a_np
    assert torch.rand(1).item() == a_th


def test_device_name_cpu():
    """A CPU device is reported as cpu."""
    assert device_name("cpu") == "cpu"


def test_git_commit_failure(tmp_path, monkeypatch):
    """A broken git setup returns unknown."""
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "missing-git"))
    assert git_commit(tmp_path) == "unknown"


def test_git_commit_shape():
    """A real checkout returns a short hash, possibly marked dirty."""
    text = git_commit(Path.cwd())
    assert text == "unknown" or re.fullmatch(r"[0-9a-f]+(\+dirty)?", text)
