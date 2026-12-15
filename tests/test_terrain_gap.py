"""Tests for raynet.terrain_gap and scripts/fetch_terrain.py (no network, no dataset)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from raynet.terrain import WINDOW, terrain_stats, write_geotiff
from raynet.terrain_gap import STAT_KEYS, report, sample_real_windows


def test_sample_real_windows_skips_no_data(tmp_path: Path) -> None:
    """Windows are 256 x 256 and never contain no-data pixels."""
    h = np.random.default_rng(0).random((200, 200), dtype=np.float32) * 50
    h[:60, :60] = np.nan  # a no-data corner
    write_geotiff(tmp_path / "dem.tif", h, 5.0, 0.0, 0.0)
    w = sample_real_windows(tmp_path / "dem.tif", 5, np.random.default_rng(1))
    assert w.shape == (5, WINDOW, WINDOW)
    assert np.isfinite(w).all()


def test_report_has_every_group_and_key() -> None:
    """The markdown table lists each group with all statistics."""
    flat = np.zeros((2, WINDOW, WINDOW), np.float32)
    stats = {"train": terrain_stats(flat), "SiteX": terrain_stats(flat + 1)}
    text = report(stats, 496.0, {"train": 0.0, "SiteX": 0.5})
    assert "| train | 2 |" in text and "| SiteX | 2 |" in text
    assert all(k in text for k in STAT_KEYS)
    assert "SiteX: 50.0% of windows" in text


def load_fetch_script():  # returns a module object
    """Import scripts/fetch_terrain.py as a module (scripts/ is not a package)."""
    path = Path(__file__).parents[1] / "scripts" / "fetch_terrain.py"
    spec = importlib.util.spec_from_file_location("fetch_terrain", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fetch_writes_manifest_and_detects_changes(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """Size and sha256 go to the manifest; a changed file stops the script."""
    mod = load_fetch_script()
    monkeypatch.setattr(mod, "download", lambda url, dest: dest.write_bytes(b"dem bytes"))
    man = mod.main(["--sites", "Site04", "--out", str(tmp_path)])
    assert man["Site04"]["bytes"] == 9 and man["Site04"]["name"] == "Shackleton rim"
    assert json.loads((tmp_path / "manifest.json").read_text())["Site04"]["sha256"]
    (tmp_path / man["Site04"]["file"]).write_bytes(b"other bytes")
    with pytest.raises(SystemExit):
        mod.main(["--sites", "Site04", "--out", str(tmp_path)])
