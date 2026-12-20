"""Zip the code that Colab needs. The zip never contains data, weights, or a venv."""

from __future__ import annotations

import argparse
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from raynet.run_info import git_commit

DIRS = ("src", "configs", "scripts", "notebooks", "tests")
FILES = ("pyproject.toml", "requirements.txt", "BUILD_PLAN.md", "README.md")
SKIP_DIRS = {".git", ".venv", "data", "runs", "__pycache__", "node_modules", "dist", "work_smoke"}
SKIP_SUFFIXES = {".pt", ".npy", ".pyc"}


def _skip(path: Path) -> bool:
    """True when this file must stay out of the bundle."""
    if path.suffix.lower() in SKIP_SUFFIXES:
        return True
    return any(part in SKIP_DIRS or part.endswith(".egg-info") for part in path.parts)


def collect_files(root: Path) -> list[Path]:
    """Files the plan names, minus weights, arrays, and virtualenvs."""
    chosen: list[Path] = []
    for name in DIRS:
        base = root / name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and not _skip(path):
                chosen.append(path)
    for name in FILES:
        path = root / name
        if path.is_file() and not _skip(path):
            chosen.append(path)
    splits = root / "splits"
    if splits.is_dir():
        for path in sorted(splits.rglob("*")):
            if path.is_file() and not _skip(path):
                chosen.append(path)
    coeffs = root / "results" / "e1b_coeffs.json"
    if coeffs.is_file():
        chosen.append(coeffs)
    return chosen


def build_bundle(root: Path | str, dest: Path | str) -> Path:
    """Write the zip and return its path."""
    root = Path(root)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    files = collect_files(root)
    names = [path.relative_to(root).as_posix() for path in files]
    info = {
        "commit": git_commit(root),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": sorted([*names, "BUNDLE_INFO.json"]),
    }
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path, name in zip(files, names, strict=True):
            archive.write(path, name)
        archive.writestr("BUNDLE_INFO.json", json.dumps(info, indent=2) + "\n")
    return dest


def main(argv: list[str] | None = None) -> int:
    """Write dist/raynet_bundle.zip and print its size."""
    parser = argparse.ArgumentParser(description="Build the Colab code bundle.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", default="dist/raynet_bundle.zip")
    args = parser.parse_args(argv)
    dest = build_bundle(args.root, args.out)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"wrote {dest} ({size_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
