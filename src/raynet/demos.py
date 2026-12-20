"""Site plans and relay demos. Tests call these with a small predictor."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from raynet.links import RelayPlan, plan_relays
from raynet.planner import LinkBudget, Plan, candidate_grid, search_sites
from raynet.terrain import Region, find_site, read_geotiff, region_from_raster, terrain_stats


def plan_region(
    region: Region,
    predictor,
    n_tx: int = 3,
    stride: int = 16,
    top_k: int = 8,
    budget: LinkBudget | None = None,
) -> Plan:
    """Greedy sites over the whole region."""
    aoi = np.ones(region.height.shape, dtype=bool)
    return search_sites(
        region,
        aoi,
        predictor,
        n_tx,
        budget=budget or LinkBudget(),
        stride=stride,
        top_k=top_k,
    )


def save_plan(path: Path | str, region: Region, plan: Plan) -> None:
    """JSON the website can read."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "region": region.name,
        "sites": np.asarray(plan.sites).tolist(),
        "gains": plan.gains,
        "coverage": plan.coverage,
        "aoi_pixels": plan.aoi_pixels,
        "screened": plan.screened,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def relay_region(
    region: Region,
    predictor,
    budget: LinkBudget | None = None,
    edge: int = 4,
    stride: int = 8,
) -> tuple[np.ndarray, np.ndarray, RelayPlan]:
    """A is the highest interior point. B is the lowest. Relays come from a coarse grid."""
    budget = budget or LinkBudget()
    height = np.asarray(region.height)
    inner = np.ones(height.shape, dtype=bool)
    inner[:edge, :] = False
    inner[-edge:, :] = False
    inner[:, :edge] = False
    inner[:, -edge:] = False
    if not np.any(inner):
        inner[:] = True
    high = np.where(inner, height, -1e9)
    low = np.where(inner, height, 1e9)
    a = np.array(np.unravel_index(int(np.argmax(high)), height.shape), dtype=np.float32)
    b = np.array(np.unravel_index(int(np.argmin(low)), height.shape), dtype=np.float32)
    candidates = candidate_grid(inner, stride)
    plan = plan_relays(predictor, region, a, b, candidates, budget)
    return a, b, plan


def save_relay(path: Path | str, region: Region, a, b, plan: RelayPlan) -> None:
    """JSON for one relay chain."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "region": region.name,
        "a": np.asarray(a).tolist(),
        "b": np.asarray(b).tolist(),
        "path": plan.path,
        "hop_margins_db": plan.hop_margins_db,
        "found": plan.found,
        "n_relays": len(plan.relays),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _crop(raster, site: str, row: int, col: int, size_m: float) -> Region:
    """1 m crop. row and col are source pixels."""
    rows = max(1, round(size_m / raster.pixel_m))
    cols = rows
    rows = min(rows, raster.height.shape[0] - row)
    cols = min(cols, raster.height.shape[1] - col)
    return region_from_raster(raster, site, row, col, rows, cols, source=site)


def write_terrain_outputs(
    folder: Path | str,
    out_dir: Path | str,
    data_root: Path | str | None = None,
    row: int = 200,
    col: int = 200,
    size_m: float = 2048,
    n_tx: int = 3,
    stride: int = 128,
    top_k: int = 16,
    device: str = "cpu",
) -> None:
    """Demo windows for Site01 and Site04, plus a terrain-gap note.

    The screen model is E1 (FSPL + J) on the full crop. A missing site is named in the report.
    """
    from raynet.engine import PriorNet, TorchPredictor

    folder = Path(folder)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# Terrain", ""]
    for site in ("Site01", "Site04"):
        path = find_site(folder, site)
        if path is None:
            lines.append(f"{site}: missing GeoTIFF in {folder}")
            continue
        raster = read_geotiff(path)
        region = _crop(raster, site, row, col, size_m)
        region.save(out_dir / f"{site.lower()}_demo.npz")
        side = int(region.height.shape[0])
        # Coefficients [0, 1, 1, 0, 0] are E1: free-space plus the knife-edge term.
        screen = TorchPredictor(
            PriorNet("58", [0.0, 1.0, 1.0, 0.0, 0.0], side),
            f"E1_{site}",
            "58",
            device,
            max_batch=1,
            size=side,
        )
        plan = plan_region(region, screen, n_tx=n_tx, stride=max(1, stride), top_k=top_k)
        save_plan(out_dir / f"p_{site.lower()}_demo.json", region, plan)
        edge = max(1, side // 64)
        hop = max(1, stride // 2)
        point_a, point_b, relays = relay_region(region, screen, edge=edge, stride=hop)
        save_relay(out_dir / f"relay_{site.lower()}_demo.json", region, point_a, point_b, relays)
        stats = terrain_stats(region.height)
        lines.append(
            f"{site}: {side} m window, coverage {plan.coverage:.3f}, "
            f"relays {len(relays.relays)}, median slope {stats['median_slope_deg']:.2f} deg"
        )
    lines.append("")
    lines.append(terrain_gap_text(folder, data_root))
    (out_dir / "terrain_gap.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def terrain_gap_text(
    folder: Path | str,
    data_root: Path | str | None,
    n_windows: int = 200,
    seed: int = 0,
) -> str:
    """Median slope and relief: random 256 m LOLA windows against random training maps."""
    if data_root is None or not (Path(data_root) / "train_hm.npy").is_file():
        return "Terrain gap: TBD (train_hm.npy is not next to the data root)."
    heightmaps = np.load(Path(data_root) / "train_hm.npy", mmap_mode="r")
    rng = np.random.default_rng(seed)
    count = min(n_windows, len(heightmaps))
    chosen = rng.choice(len(heightmaps), count, replace=False)
    train = [_stats_of(np.array(heightmaps[index], copy=True)) for index in chosen]
    train_slope = float(np.median([row["median_slope_deg"] for row in train]))
    train_relief = float(np.median([row["relief_m"] for row in train]))
    lines = ["## Terrain gap", "", f"Training windows: {count}."]
    for site in ("Site01", "Site04"):
        path = find_site(folder, site)
        if path is None:
            lines.append(f"{site}: missing")
            continue
        raster = read_geotiff(path)
        real = [_stats_of(window) for window in _random_windows(raster, count, rng)]
        slope = float(np.median([row["median_slope_deg"] for row in real]))
        relief = float(np.median([row["relief_m"] for row in real]))
        lines.append(
            f"{site}: median slope {slope:.2f} deg (train {train_slope:.2f}), "
            f"median relief {relief:.1f} m (train {train_relief:.1f})."
        )
    return "\n".join(lines)


def _stats_of(height: np.ndarray) -> dict:
    """terrain_stats under a short name for the list comprehensions above."""
    return terrain_stats(height)


def _random_windows(raster, count: int, rng) -> list[np.ndarray]:
    """256 m crops. The source window is 256 / pixel_m pixels, then resampled to 1 m."""
    need = max(2, int(np.ceil(256 / raster.pixel_m)))
    height, width = raster.height.shape
    if height <= need or width <= need:
        return [raster.height]
    windows = []
    for _ in range(count):
        row = int(rng.integers(0, height - need))
        col = int(rng.integers(0, width - need))
        windows.append(region_from_raster(raster, "sample", row, col, need, need).height)
    return windows
