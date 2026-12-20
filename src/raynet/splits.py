"""Dev split: 5% of the training terrains, chosen inside each TX group."""

from __future__ import annotations

from pathlib import Path

import numpy as np

DEV_FRACTION, DEV_SEED = 0.05, 0
DEV_FILE = Path("splits") / "dev_terrains.txt"


def terrain_groups(rows) -> dict[str, str]:
    """terrain_id -> "multi" (more than 1 TX) or "single"."""
    counts: dict[str, int] = {}
    for row in rows:
        terrain_id = row["terrain_id"]
        counts[terrain_id] = counts.get(terrain_id, 0) + 1
    return {terrain_id: "multi" if n > 1 else "single" for terrain_id, n in counts.items()}


def make_dev_split(rows, fraction=DEV_FRACTION, seed=DEV_SEED) -> list[str]:
    """Pick `fraction` of the terrains of each group; return sorted ids."""
    groups = terrain_groups(rows)
    rng = np.random.default_rng(seed)
    dev = []
    for g in ("multi", "single"):
        ids = sorted(t for t, gg in groups.items() if gg == g)
        n = max(1, round(fraction * len(ids))) if ids else 0
        if n == 0:
            continue
        # size=1 can come back as one string. Iterating that string splits the id.
        picked = np.atleast_1d(rng.choice(ids, size=n, replace=False))
        dev += [str(t) for t in picked]
    return sorted(dev)


def save_terrains(path: Path | str, ids: list[str], header: str) -> None:
    """Write terrain ids, one per line, after comment lines from `header`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for line in header.splitlines():
        text = line.strip()
        if not text:
            continue
        if not text.startswith("#"):
            text = "# " + text
        lines.append(text)
    lines.extend(ids)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_terrains(path: Path | str) -> set[str]:
    """Read terrain ids. Skip empty lines and lines that start with `#`."""
    ids: set[str] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        ids.add(text)
    return ids
