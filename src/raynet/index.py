"""Read an index CSV and find the folder that holds metadata.json."""

from __future__ import annotations

import csv
from pathlib import Path


def read_index(path: Path | str) -> list[dict[str, str]]:
    """Read an index CSV. Every value stays a string, so terrain ids keep their zeros."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def find_data_root(path: Path | str) -> Path:
    """Return the folder that contains metadata.json.

    If `path` itself has the file, use it. Otherwise search sub-folders.
    A zip sometimes adds one extra folder level. When several files exist,
    the shallowest one wins.
    """
    path = Path(path)
    if (path / "metadata.json").is_file():
        return path
    found = sorted(path.rglob("metadata.json"), key=lambda item: (len(item.parts), str(item)))
    if not found:
        raise FileNotFoundError(
            f"metadata.json not found in {path} or its sub-folders. "
            "Point the path at the folder that contains metadata.json."
        )
    return found[0].parent
