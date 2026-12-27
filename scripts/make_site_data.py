"""Write the files of the website: terrains, ray-traced maps, models, and result numbers.

Run: python scripts/make_site_data.py --models data/web_build/models
Heights are uint16 steps between the minimum and the maximum of each terrain (about 1 mm).
float16 would be too coarse here, because a few centimetres can move a shadow edge.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "colab_results" / "true"
N_TERRAINS, N_TX = 12, 3
MODELS = (
    ("Physics only", "no neural network", "e1b_true_{}"),
    ("U-Net with physics", "RayNet without the ray branch", "E3T_{}_s0"),
    ("RayNet", "runs on this page", "E4T_{}_s0"),
    ("RayNet-X", "four times larger", "E4X_{}_s0"),
)


def exact_tx(index: float, axis: str) -> float:
    """True TX coordinate of a dataset pixel index (see DECISIONS.md)."""
    return index * 255.0 / 256.0 + (1.0 if axis == "row" else 0.0)


def read_rows(root: Path) -> dict[int, list[dict]]:
    """Val maps with their true TX, grouped by terrain."""
    groups = defaultdict(list)
    with (root / "val_index.csv").open(encoding="utf-8") as a, (
        root / "val_tx_heights.csv"
    ).open(encoding="utf-8") as b:
        for number, (row, tx) in enumerate(zip(csv.DictReader(a), csv.DictReader(b), strict=True)):
            groups[int(row["hm_row"])].append({
                "number": number,
                "id": row["sample_id"],
                "row": exact_tx(float(row["tx_row"]), "row"),
                "col": exact_tx(float(row["tx_col"]), "col"),
                "z": float(tx["tx_z_m"]),
                "agl": float(tx["tx_agl_m"]),
            })
    return groups


def far_apart(items: list[dict], count: int) -> list[dict]:
    """The first map, then each time the map whose TX is farthest from the chosen ones."""
    chosen = [items[0]]
    while len(chosen) < count:
        def gap(item: dict) -> float:
            return min(np.hypot(item["row"] - c["row"], item["col"] - c["col"]) for c in chosen)
        chosen.append(max(items, key=gap))
    return chosen


def write_terrains(root: Path, out: Path) -> None:
    """Terrains at equal steps of relief, so flat and rough ones are both there."""
    height = np.load(root / "val_hm.npy", mmap_mode="r")
    truth = {b: np.load(root / f"val_pl{b}.npy", mmap_mode="r") for b in ("58", "415")}
    mask = {b: np.load(root / f"val_mask{b}.npy", mmap_mode="r") for b in ("58", "415")}
    groups = {k: v for k, v in read_rows(root).items() if len(v) >= N_TX}
    order = sorted(groups, key=lambda k: float(np.ptp(height[k])))
    picks = [order[int((i + 0.5) * len(order) / N_TERRAINS)] for i in range(N_TERRAINS)]
    print(f"{len(groups)} val terrains have at least {N_TX} maps")
    scores = {}
    for band in ("58", "415"):
        with (RESULTS / f"E4T_{band}_s0--val_per_map.csv").open(encoding="utf-8") as handle:
            scores[band] = {r["sample_id"]: float(r["rmse_all"]) for r in csv.DictReader(handle)}
    index = []
    for terrain in picks:
        z = np.asarray(height[terrain], dtype=np.float64).reshape(256, 256)
        low, high = float(z.min()), float(z.max())
        name = groups[terrain][0]["id"].split("_")[0]
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        steps = np.round((z - low) / (high - low) * 65535).astype("<u2")
        (folder / "height.u16").write_bytes(steps.tobytes())
        spots = far_apart(groups[terrain], N_TX)
        for spot in spots:
            number = spot.pop("number")
            spot["rmse"] = {b: scores[b][spot["id"]] for b in scores}
            for band in ("58", "415"):
                pl = np.asarray(truth[band][number], dtype=np.float64).reshape(256, 256)
                ok = np.unpackbits(np.asarray(mask[band][number])).reshape(256, 256) > 0
                # 0 means "no ray-tracing result"; other values are dB * 100
                data = np.where(ok, np.round(pl * 100), 0).astype("<u2")
                (folder / f"{spot['id']}_{band}.u16").write_bytes(data.tobytes())
        index.append({"id": name, "min": low, "max": high, "spots": spots})
        print(name, f"relief {high - low:.1f} m", [s["id"] for s in spots])
    (out / "index.json").write_text(json.dumps(index), encoding="utf-8")


def write_results(out: Path) -> None:
    """Val RMSE of each model, copied from the summaries. Missing results stay null."""
    rows = []
    for name, note, pattern in MODELS:
        row = {"name": name, "note": note}
        for band in ("58", "415"):
            path = RESULTS / f"{pattern.format(band)}--val_summary.json"
            row[band] = json.loads(path.read_text("utf-8"))["rmse_db"] if path.is_file() else None
        rows.append(row)
    (out / "results.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


def main() -> int:
    """CLI."""
    parser = argparse.ArgumentParser(description="Write web/public data files.")
    parser.add_argument("--data-root", default="data/LunarRM")
    parser.add_argument("--models", required=True)
    parser.add_argument("--out", default="web/public")
    args = parser.parse_args()
    out = Path(args.out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    write_terrains(Path(args.data_root), out / "terrains")
    write_results(out)
    found = []
    for name in ("raynet_58", "raynet_415", "prior_58", "prior_415"):
        source = Path(args.models) / f"{name}.onnx"
        if source.is_file():
            shutil.copy2(source, out / "models" / source.name)
            found.append(name)
    (out / "models" / "index.json").write_text(json.dumps(found), encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and "ort" not in p.parts)
    print("models", found, f"total {size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
