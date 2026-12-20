"""The Colab zip holds code and leaves data, weights, and the venv out."""

import importlib.util
import zipfile
from pathlib import Path


def _load():
    """Import scripts/make_bundle.py. pytest only puts src/ on the path."""
    path = Path(__file__).parents[1] / "scripts" / "make_bundle.py"
    spec = importlib.util.spec_from_file_location("make_bundle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bundle_keeps_code_and_drops_weights(tmp_path):
    """Code and BUNDLE_INFO.json are in the zip. data, .venv, .pt, and .npy are not."""
    root = tmp_path / "proj"
    (root / "src" / "raynet").mkdir(parents=True)
    (root / "src" / "raynet" / "x.py").write_text("x = 1\n", encoding="utf-8")
    (root / "src" / "weight.pt").write_bytes(b"pt")
    (root / "src" / "array.npy").write_bytes(b"np")
    (root / "data").mkdir()
    (root / "data" / "map.npy").write_bytes(b"map")
    (root / ".venv").mkdir()
    (root / ".venv" / "pyvenv.cfg").write_text("home = x\n", encoding="utf-8")
    (root / "src" / "raynet.egg-info").mkdir()
    (root / "src" / "raynet.egg-info" / "PKG-INFO").write_text("name\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname = 't'\n", encoding="utf-8")
    dest = tmp_path / "bundle.zip"
    _load().build_bundle(root, dest)
    with zipfile.ZipFile(dest) as archive:
        names = set(archive.namelist())
    assert "src/raynet/x.py" in names
    assert "pyproject.toml" in names
    assert "BUNDLE_INFO.json" in names
    assert not any(name.startswith("data/") or name == "data" for name in names)
    assert not any(".venv" in name for name in names)
    assert not any(name.endswith(".pt") or name.endswith(".npy") for name in names)
    assert not any(name.endswith(".egg-info") or ".egg-info/" in name for name in names)
