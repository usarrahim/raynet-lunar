"""Shared fixtures. Tests that need the lunar dataset skip when it is absent."""

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def data_root() -> Path:
    """Dataset root, or skip when this machine has no LunarRM copy."""
    for path in (REPO / "data" / "LunarRM", REPO / "data"):
        if (path / "metadata.json").is_file():
            return path
    pytest.skip("dataset not found (data/LunarRM/metadata.json)")
