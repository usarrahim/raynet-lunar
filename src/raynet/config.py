"""Load and save YAML configs. A child file can inherit another file with `base:`."""

from __future__ import annotations

from pathlib import Path

import yaml


def deep_merge(base: dict, child: dict) -> dict:
    """Copy `base` and put `child` on top. Nested dicts merge. Other values replace."""
    merged = dict(base)
    for key, value in child.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: Path | str) -> dict:
    """Read YAML. If it has `base: <file>`, load that file in the same folder first."""
    return _load(Path(path), [])


def _load(path: Path, stack: list[Path]) -> dict:
    """Load one YAML file and merge its `base:` file first, if it has one."""
    path = path.resolve()
    if path in stack:
        raise ValueError(f"config base loop at {path}")
    with path.open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path} must be a YAML mapping")
    base_name = cfg.pop("base", None)
    if base_name:
        parent = _load(path.parent / str(base_name), [*stack, path])
        cfg = deep_merge(parent, cfg)
    return cfg


def save_config(cfg: dict, path: Path | str) -> None:
    """Write a config dict as YAML."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, sort_keys=False)
