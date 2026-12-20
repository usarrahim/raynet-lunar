"""Zip the Colab outputs the laptop needs. Checkpoints stay on Drive, out of the zip."""

from __future__ import annotations

import zipfile
from pathlib import Path

RUN_FILES = ("metrics.csv", "summary.json", "config.yaml")


def _skip(path: Path) -> bool:
    """Weights never go in the results zip."""
    return path.suffix.lower() == ".pt" or path.name.endswith(".onnx.data")


def build_results_zip(work: Path | str, dest: Path | str) -> Path:
    """Pack results, models, web assets, and the small run files."""
    work = Path(work)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for folder in ("results", "models", "web_assets"):
            base = work / folder
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*")):
                if path.is_file() and not _skip(path):
                    archive.write(path, path.relative_to(work).as_posix())
        runs = work / "runs"
        if runs.is_dir():
            for path in sorted(runs.glob("*/*")):
                if path.is_file() and path.name in RUN_FILES:
                    archive.write(path, path.relative_to(work).as_posix())
    return dest
