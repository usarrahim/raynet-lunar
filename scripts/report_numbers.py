"""Collect every number of the report from result files. A missing result is written as TBD.

Run: python scripts/report_numbers.py
Reads data/colab_results (downloaded from Drive). Writes report/numbers.json and numbers.tex.
"""

from __future__ import annotations

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from raynet.data import true_position
from raynet.hypotheses import _region_share, compare, read_maps

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "colab_results"
OUT = ROOT / "report"
# macro prefix -> evaluation folder
MODELS = {
    "PriorRaw58": "e1_58", "PriorRaw415": "e1_415", "PriorOld58": "e1b_58",
    "PriorOld415": "e1b_415", "Unet58": "E0_58_s0", "ResOld58": "E3_58_s0",
    "NoScanOld58": "E5a_58_s0", "RayOld58": "E4_58_s0", "RayOld415": "E4_415_s0",
    "ResL58": "E3L_58_s0", "RayL58": "E4L_58_s0", "PriorTrue58": "e1b_true_58",
    "PriorTrue415": "e1b_true_415", "ResTrue58": "E3T_58_s0", "ResTrue415": "E3T_415_s0",
    "RayTrue58": "E4T_58_s0", "RayTrue415": "E4T_415_s0", "RayX58": "E4X_58_s0",
    "RayX415": "E4X_415_s0",
}
# macro prefix -> (base, new, dB target or None)
PAIRS = {
    "HOne": ("E3_58_s0", "E4_58_s0", 0.3), "HTwoB": ("E5a_58_s0", "E4_58_s0", None),
    "HFour": ("E4_58_s0", "E4L_58_s0", 0.3), "HFive": ("E3L_58_s0", "E4L_58_s0", None),
    "HSix": ("E4_58_s0", "E4T_58_s0", 0.5), "HSeven": ("E3T_58_s0", "E4T_58_s0", None),
    "HEight": ("E4T_58_s0", "E4X_58_s0", None), "RayLow": ("E3T_415_s0", "E4T_415_s0", None),
    "TxLow": ("E4_415_s0", "E4T_415_s0", None),
    "XLow": ("E4T_415_s0", "E4X_415_s0", None),
}


def find(model: str, name: str) -> Path | None:
    """A result file of one model, or None."""
    options = [
        RESULTS / "true" / f"{model}--{name}",
        RESULTS / "final" / "results" / "eval" / model / name,
        RESULTS / "large" / "results" / "eval" / model / name,
    ]
    return next((path for path in options if path.is_file()), None)


def pair_stats(item: tuple[str, tuple]) -> tuple[str, dict | None]:
    """Paired test of two models on val."""
    key, (base, new, target) = item
    left, right = find(base, "val_per_map.csv"), find(new, "val_per_map.csv")
    if left is None or right is None:
        return key, None
    a, b = read_maps(left), read_maps(right)
    return key, compare(a, b, target) | {"region": _region_share(a, b)}


def tx_check() -> dict:
    """TX heights, and the terrain gap at the index pixel and at the exact position."""
    root = ROOT / "data" / "LunarRM"
    agl, at_index, at_exact = [], [], []
    for split in ("train", "val"):
        height = np.load(root / f"{split}_hm.npy", mmap_mode="r")
        with (root / f"{split}_index.csv").open(encoding="utf-8") as handle:
            index = list(csv.DictReader(handle))
        with (root / f"{split}_tx_heights.csv").open(encoding="utf-8") as handle:
            truth = list(csv.DictReader(handle))
        for row, tx in zip(index, truth, strict=True):
            if row["sample_id"] != tx["sample_id"]:
                raise ValueError("index and TX height file are not in the same order")
            r, c = int(row["tx_row"]), int(row["tx_col"])
            y, x = true_position(r, c)
            i, j = min(int(y), 254), min(int(x), 254)
            cell = np.asarray(height[int(row["hm_row"]), i : i + 2, j : j + 2], dtype=np.float64)
            fy, fx = y - i, x - j
            ground = np.array([1 - fy, fy]) @ cell @ np.array([1 - fx, fx])
            antenna = float(tx["tx_z_m"])
            above = float(tx["tx_agl_m"])
            agl.append(above)
            at_exact.append(ground + above - antenna)
            at_index.append(float(height[int(row["hm_row"]), r, c]) + above - antenna)
    agl, at_index, at_exact = map(np.asarray, (agl, at_index, at_exact))
    return {
        "TxMin": agl.min(), "TxMean": agl.mean(), "TxMax": agl.max(), "TxMaps": len(agl),
        "ExactRmsCm": 100 * np.sqrt((at_exact**2).mean()), "ExactMaxCm": 100 * abs(at_exact).max(),
        "IndexRmsCm": 100 * np.sqrt((at_index**2).mean()), "IndexMaxCm": 100 * abs(at_index).max(),
    }


def fmt_p(value: float) -> str:
    """A p-value for LaTeX. Values below the float range print as a bound."""
    if value < 1e-300:
        return r"<10^{-300}"
    if value >= 0.001:
        return f"={value:.3f}"
    return rf"\approx 10^{{{int(np.floor(np.log10(value)))}}}"


def collect() -> dict[str, str]:
    """Macro name -> text."""
    out: dict[str, str] = {}
    summaries = {}
    for key, model in MODELS.items():
        path = find(model, "val_summary.json")
        s = json.loads(path.read_text(encoding="utf-8")) if path else None
        summaries[key] = s
        out[key] = f"{s['rmse_db']:.3f}" if s else "TBD"
        for name, region in (("Los", "los_core"), ("Nlos", "nlos_core"), ("Border", "border")):
            block = s["regions"][region] if s else None
            out[key + name] = f"{block['rmse_db']:.2f}" if s else "TBD"
            out[key + name + "Share"] = f"{100 * block['pixel_share']:.0f}" if s else "TBD"
        out[key + "Acc"] = f"{100 * s['coverage']['120']['accuracy']:.1f}" if s else "TBD"
        out[key + "Far"] = f"{s['distance_bins']['200-363']['rmse_db']:.2f}" if s else "TBD"
        out[key + "Params"] = f"{s['params'] / 1e6:.2f}" if s and s.get("params") else "TBD"
    for band in ("58", "415"):
        old, new = summaries[f"RayOld{band}"], summaries[f"RayTrue{band}"]
        out[f"Drop{band}"] = f"{100 * (1 - new['rmse_db'] / old['rmse_db']):.0f}"
    for prefix in ("RayTrue", "RayX"):
        a, b = summaries[prefix + "58"], summaries[prefix + "415"]
        out[prefix + "Mean"] = f"{(a['rmse_db'] + b['rmse_db']) / 2:.3f}" if a and b else "TBD"
    with ProcessPoolExecutor(3) as pool:
        for key, result in pool.map(pair_stats, PAIRS.items()):
            empty = result is None
            low, high = (None, None) if empty else result["bootstrap_ci95"]
            share = None if empty else result["region"]["sse_share"]
            out[key + "Delta"] = "TBD" if empty else f"{result['delta_rmse_db']:.3f}"
            out[key + "Ci"] = "TBD" if empty else f"{low:.2f} to {high:.2f}"
            out[key + "P"] = "=" + r"\text{TBD}" if empty else fmt_p(result["wilcoxon_map_p"])
            out[key + "Claim"] = "TBD" if empty else {"PASS": "passed", "FAIL": "failed"}[
                result["claim"]
            ]
            out[key + "Share"] = "TBD" if empty else f"{100 * share:.0f}"
    tx = tx_check()
    out |= {k: f"{v:,.0f}" if k == "TxMaps" else f"{v:.2f}" for k, v in tx.items()}
    timing = json.loads((RESULTS / "large/results/timing.json").read_text(encoding="utf-8"))
    run = timing["runs"]["E4_58_s0"]
    out["GpuMs"] = f"{1000 * run['torch_gpu_s']:.0f}"
    out["CpuMs"] = f"{1000 * run['onnx_cpu_s']:.0f}"
    out["ResGpuMs"] = f"{1000 * timing['runs']['E3_58_s0']['torch_gpu_s']:.0f}"
    decision = json.loads((RESULTS / "first/results/decision_dev.json").read_text(encoding="utf-8"))
    for key, name in (("RegHigh", "highest_ground"), ("RegPrior", "E1b"), ("RegRay", "E4_58_s0")):
        out[key] = f"{decision['120'][name]['mean_regret_pp']:.1f}"
    runs = list((RESULTS / "true").glob("*--run_summary.json"))
    runs += list((RESULTS / "large" / "runs").glob("*/summary.json"))
    hours = [json.loads(path.read_text(encoding="utf-8"))["train_hours"] for path in runs]
    out["TrainHours"], out["TrainRuns"] = f"{sum(hours):.0f}", str(len(hours))
    return out


def main() -> None:
    """Write numbers.json and numbers.tex."""
    OUT.mkdir(exist_ok=True)
    numbers = collect()
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=1), encoding="utf-8")
    lines = ["% Written by scripts/report_numbers.py. Do not edit."]
    lines += [rf"\expandafter\def\csname n@{k}\endcsname{{{v}}}" for k, v in numbers.items()]
    (OUT / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(len(numbers), "numbers,", sum(v.endswith("TBD") for v in numbers.values()), "TBD")


if __name__ == "__main__":
    main()
