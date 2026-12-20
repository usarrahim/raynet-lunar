"""Config load, deep merge, and save."""

from raynet.config import load_config, save_config


def test_base_is_merged_and_removed(tmp_path):
    """A child file overrides the base and does not keep the base key."""
    (tmp_path / "base.yaml").write_text(
        "id: E3\nmodel:\n  kind: e3\n  width: 24\ntrain:\n  epochs: 16\n  batch_size: 16\n",
        encoding="utf-8",
    )
    (tmp_path / "child.yaml").write_text(
        "base: base.yaml\nid: E4\nmodel:\n  kind: e4\n",
        encoding="utf-8",
    )
    cfg = load_config(tmp_path / "child.yaml")
    assert "base" not in cfg
    assert cfg["id"] == "E4"
    assert cfg["model"] == {"kind": "e4", "width": 24}
    assert cfg["train"] == {"epochs": 16, "batch_size": 16}


def test_save_load_round_trip(tmp_path):
    """save_config then load_config returns the same dict."""
    cfg = {"id": "E4", "band": "58", "model": {"kind": "e4", "width": 24}}
    path = tmp_path / "cfg.yaml"
    save_config(cfg, path)
    assert load_config(path) == cfg


def test_nested_base(tmp_path):
    """A base file may itself have a base."""
    (tmp_path / "root.yaml").write_text("train:\n  epochs: 16\n  lr: 0.001\n", encoding="utf-8")
    (tmp_path / "mid.yaml").write_text("base: root.yaml\ntrain:\n  lr: 0.01\n", encoding="utf-8")
    (tmp_path / "top.yaml").write_text("base: mid.yaml\nid: E4\n", encoding="utf-8")
    cfg = load_config(tmp_path / "top.yaml")
    assert cfg["id"] == "E4"
    assert cfg["train"]["epochs"] == 16
    assert cfg["train"]["lr"] == 0.01
