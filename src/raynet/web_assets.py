"""Collect the files the website will ship. Missing pieces are listed, not invented."""

from __future__ import annotations

import json
import shutil
from pathlib import Path


def build_web_assets(work: Path | str, dest: Path | str | None = None) -> Path:
    """Copy ONNX, the model card, demos, and the results summary into work/web_assets."""
    work = Path(work)
    dest = Path(dest) if dest is not None else work / "web_assets"
    dest.mkdir(parents=True, exist_ok=True)
    copied = []
    missing = []
    models = work / "models"
    names = (
        "raynet_58.onnx",
        "raynet_415.onnx",
        "prior_58.onnx",
        "prior_415.onnx",
        "model_card.json",
    )
    for name in names:
        source = models / name
        if source.is_file():
            shutil.copy2(source, dest / name)
            copied.append(name)
        else:
            missing.append(name)
    for name in ("results.md", "hypotheses.md", "decision_dev.md"):
        source = work / "results" / name
        if source.is_file():
            shutil.copy2(source, dest / name)
            copied.append(name)
        else:
            missing.append(f"results/{name}")
    demos = sorted((work / "results").glob("*demo*.json")) if (work / "results").is_dir() else []
    demo_dir = dest / "demos"
    if demos:
        demo_dir.mkdir(exist_ok=True)
    for source in demos:
        shutil.copy2(source, demo_dir / source.name)
        copied.append(f"demos/{source.name}")
    regions = sorted((work / "results").glob("*.npz")) if (work / "results").is_dir() else []
    if regions:
        (dest / "regions").mkdir(exist_ok=True)
    for source in regions:
        shutil.copy2(source, dest / "regions" / source.name)
        copied.append(f"regions/{source.name}")
    golden = Path(__file__).resolve().parents[2] / "tests" / "golden" / "planner_cases.json"
    if golden.is_file():
        shutil.copy2(golden, dest / "planner_cases.json")
        copied.append("planner_cases.json")
    index = {"copied": copied, "missing": missing}
    (dest / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return dest
