"""Figures from summary JSON and per-map CSV. A missing series is left out, not drawn as zero."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from raynet.metrics import COVERAGE_DB, DIST_BINS, REGION_NAMES
from raynet.results_table import ROWS, load_summary

MODEL_COLOR = {
    "E0": "#4c78a8",
    "E1": "#f58518",
    "E1b": "#e45756",
    "E2": "#72b7b2",
    "E3": "#54a24b",
    "E4": "#b279a2",
    "E5a": "#ff9da6",
}
REGION_ORDER = ("E0_58_s0", "e1b_58", "E3_58_s0", "E5a_58_s0", "E4_58_s0")
DPI = 200


def family(name: str) -> str:
    """Colour key for a run folder name."""
    if name.startswith("e1b"):
        return "E1b"
    if name.startswith("e1"):
        return "E1"
    return name.split("_")[0]


def _write_csv(path: Path, rows: list[dict]) -> None:
    """Write the numbers that were plotted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save(fig, path: Path) -> None:
    """Save a PNG and close the figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_regions(eval_dir: Path, fig_dir: Path) -> bool:
    """Bar chart of region RMSE. False when no summary has region numbers."""
    rows = []
    for folder in REGION_ORDER:
        summary = load_summary(eval_dir, folder)
        if summary is None:
            continue
        for region in REGION_NAMES:
            value = (summary.get("regions") or {}).get(region, {}).get("rmse_db")
            if value is None:
                continue
            rows.append({"model": family(folder), "region": region, "rmse_db": value})
    if not rows:
        return False
    models = []
    for row in rows:
        if row["model"] not in models:
            models.append(row["model"])
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(REGION_NAMES))
    width = 0.15
    for index, model in enumerate(models):
        heights = []
        for region in REGION_NAMES:
            match = [
                row["rmse_db"]
                for row in rows
                if row["model"] == model and row["region"] == region
            ]
            heights.append(match[0] if match else float("nan"))
        offset = (index - (len(models) - 1) / 2) * width
        ax.bar(x + offset, heights, width, label=model, color=MODEL_COLOR.get(model))
    ax.set_xticks(x, list(REGION_NAMES))
    ax.set_ylabel("RMSE dB")
    ax.set_title("Val RMSE by region")
    ax.legend()
    fig.tight_layout()
    _save(fig, fig_dir / "rmse_by_region.png")
    _write_csv(fig_dir / "rmse_by_region.csv", rows)
    return True


def plot_distance(eval_dir: Path, fig_dir: Path) -> bool:
    """RMSE against distance bin for every summary that has bins."""
    names = [name for name, _lo, _hi in DIST_BINS]
    rows = []
    fig, ax = plt.subplots(figsize=(8, 4))
    drawn = False
    for folder, _label, _band in ROWS:
        summary = load_summary(eval_dir, folder)
        bins = None if summary is None else summary.get("distance_bins")
        if not bins:
            continue
        ys = []
        for name in names:
            value = (bins.get(name) or {}).get("rmse_db")
            ys.append(value)
            if value is not None:
                rows.append({"model": family(folder), "run": folder, "bin": name, "rmse_db": value})
        if not any(value is not None for value in ys):
            continue
        ax.plot(
            names,
            [value if value is not None else float("nan") for value in ys],
            marker="o",
            label=family(folder),
            color=MODEL_COLOR.get(family(folder)),
        )
        drawn = True
    if not drawn:
        plt.close(fig)
        return False
    ax.set_ylabel("RMSE dB")
    ax.set_title("Val RMSE by distance")
    ax.legend()
    fig.tight_layout()
    _save(fig, fig_dir / "rmse_by_distance.png")
    _write_csv(fig_dir / "rmse_by_distance.csv", rows)
    return True


def plot_coverage(eval_dir: Path, fig_dir: Path) -> bool:
    """Coverage accuracy against the threshold."""
    keys = [str(int(thr)) for thr in COVERAGE_DB]
    rows = []
    fig, ax = plt.subplots(figsize=(8, 4))
    drawn = False
    for folder, _label, _band in ROWS:
        summary = load_summary(eval_dir, folder)
        coverage = None if summary is None else summary.get("coverage")
        if not coverage:
            continue
        ys = []
        for key in keys:
            value = (coverage.get(key) or {}).get("accuracy")
            ys.append(value)
            if value is not None:
                rows.append(
                    {
                        "model": family(folder),
                        "run": folder,
                        "threshold_db": int(key),
                        "accuracy": value,
                    }
                )
        if not any(value is not None for value in ys):
            continue
        ax.plot(
            keys,
            [value if value is not None else float("nan") for value in ys],
            marker="o",
            label=family(folder),
            color=MODEL_COLOR.get(family(folder)),
        )
        drawn = True
    if not drawn:
        plt.close(fig)
        return False
    ax.set_ylabel("accuracy")
    ax.set_xlabel("threshold dB")
    ax.set_title("Coverage accuracy")
    ax.legend()
    fig.tight_layout()
    _save(fig, fig_dir / "coverage_by_threshold.png")
    _write_csv(fig_dir / "coverage_by_threshold.csv", rows)
    return True


def plot_curves(runs_dir: Path, fig_dir: Path) -> bool:
    """Dev RMSE from metrics.csv. Runs without that file are skipped."""
    rows = []
    fig, ax = plt.subplots(figsize=(8, 4))
    drawn = False
    if runs_dir.is_dir():
        for path in sorted(runs_dir.glob("*/metrics.csv")):
            with path.open(newline="", encoding="utf-8") as handle:
                file_rows = list(csv.DictReader(handle))
            xs, ys = [], []
            for row in file_rows:
                if not row.get("dev_rmse_db"):
                    continue
                xs.append(int(row["epoch"]))
                ys.append(float(row["dev_rmse_db"]))
                rows.append(
                    {
                        "run": path.parent.name,
                        "epoch": int(row["epoch"]),
                        "dev_rmse_db": float(row["dev_rmse_db"]),
                    }
                )
            if xs:
                name = path.parent.name
                ax.plot(xs, ys, marker="o", label=name, color=MODEL_COLOR.get(family(name)))
                drawn = True
    if not drawn:
        plt.close(fig)
        return False
    ax.set_xlabel("epoch")
    ax.set_ylabel("dev RMSE dB")
    ax.set_title("Training curves")
    ax.legend()
    fig.tight_layout()
    _save(fig, fig_dir / "training_curves.png")
    _write_csv(fig_dir / "training_curves.csv", rows)
    return True


def plot_scatter(eval_dir: Path, fig_dir: Path) -> bool:
    """Per-map RMSE of E3 against E4, matched by sample_id."""
    def load(folder: str) -> dict[str, float]:
        path = Path(eval_dir) / folder / "val_per_map.csv"
        if not path.is_file():
            return {}
        out = {}
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("rmse_all"):
                    out[row["sample_id"]] = float(row["rmse_all"])
        return out

    base, new = load("E3_58_s0"), load("E4_58_s0")
    shared = sorted(set(base) & set(new))
    if not shared:
        return False
    rows = [{"sample_id": key, "E3_rmse": base[key], "E4_rmse": new[key]} for key in shared]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter([base[key] for key in shared], [new[key] for key in shared], color=MODEL_COLOR["E4"])
    ax.set_xlabel("E3 RMSE dB")
    ax.set_ylabel("E4 RMSE dB")
    ax.set_title("Per-map RMSE")
    fig.tight_layout()
    _save(fig, fig_dir / "scatter_e3_e4.png")
    _write_csv(fig_dir / "scatter_e3_e4.csv", rows)
    return True


def write_figures(eval_dir: Path, fig_dir: Path, runs_dir: Path | None = None) -> list[str]:
    """Draw every figure that has data. Return the file names that were written."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    written = []
    if plot_regions(eval_dir, fig_dir):
        written.append("rmse_by_region.png")
    if plot_distance(eval_dir, fig_dir):
        written.append("rmse_by_distance.png")
    if plot_coverage(eval_dir, fig_dir):
        written.append("coverage_by_threshold.png")
    if runs_dir is not None and plot_curves(Path(runs_dir), fig_dir):
        written.append("training_curves.png")
    if plot_scatter(eval_dir, fig_dir):
        written.append("scatter_e3_e4.png")
    note = fig_dir / "figures.json"
    note.write_text(json.dumps({"written": written}, indent=2) + "\n", encoding="utf-8")
    return written
