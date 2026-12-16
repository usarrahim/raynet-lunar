"""Relay chain on a crop of a real LOLA DEM: base on the highest point, target in its shadow.

Usage:
  python scripts/relay_demo.py --dem data/terrain/Site04_final_adj_5mpp_surf.tif \
      --row 1300 --col 0 --size-m 2048 --stride 128 --out results/p55_site04_relay
The base A is the highest pixel at least --edge m inside the crop. The target B is the lowest pixel at least --edge m
inside the crop (for example a crater floor), or with --target nearest-shadow the pixel that A
does NOT reach and that is closest to A (at least --min-dist m away). Prior only (E1b) unless --run is given.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from raynet.engine import HybridPredictor, prior_predictor, run_predictor
from raynet.links import plan_relays
from raynet.planner import LinkBudget, candidate_grid, site_coverage
from raynet.run_info import device_name, git_commit
from raynet.terrain import read_geotiff, region_from_raster


def pick_target(covered: np.ndarray, a: tuple[int, int], min_dist: float) -> tuple[int, int]:
    """The not-covered pixel closest to a, at least min_dist away."""
    rr, cc = np.mgrid[0 : covered.shape[0], 0 : covered.shape[1]]
    d = np.hypot(rr - a[0], cc - a[1])
    d[covered | (d < min_dist)] = np.inf
    k = int(np.argmin(d))
    if not np.isfinite(d.flat[k]):
        raise SystemExit("A covers the whole crop; choose another crop")
    return int(rr.flat[k]), int(cc.flat[k])


def save_figure(height: np.ndarray, covered: np.ndarray, path: list, out: Path) -> None:
    """Height image, coverage of A, and the relay chain."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(height, cmap="gray")
    ax.imshow(np.ma.masked_where(~covered, covered), cmap="viridis", alpha=0.35, vmin=0, vmax=1)
    if path:
        ys, xs = zip(*path, strict=True)
        ax.plot(xs, ys, "-", color="orange", lw=2)
        ax.plot(xs[1:-1], ys[1:-1], "o", ms=9, mfc="orange", mec="k", label="relay")
    ax.plot(path[0][1] if path else 0, path[0][0] if path else 0, "*", ms=16, mfc="gold",
            mec="k", label="A (base)")
    if path:
        ax.plot(path[-1][1], path[-1][0], "X", ms=12, mfc="red", mec="k", label="B (target)")
    ax.legend(loc="upper right")
    ax.set(title="Relay chain (coloured: area A reaches)", xlabel="col (m)", ylabel="row (m)")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> dict:
    """Crop, choose A and B, plan the chain, save JSON and PNG."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dem", type=Path, required=True)
    p.add_argument("--row", type=int, required=True, help="top-left source pixel")
    p.add_argument("--col", type=int, required=True)
    p.add_argument("--size-m", type=int, default=2048)
    p.add_argument("--band", default="58", choices=["58", "415"])
    p.add_argument("--stride", type=int, default=128)
    p.add_argument("--target", choices=["lowest", "nearest-shadow"], default="lowest")
    p.add_argument("--min-dist", type=float, default=300.0)
    p.add_argument("--edge", type=int, default=200, help="keep A this far from the crop edge (m)")
    p.add_argument("--run", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True, help="output path without extension")
    args = p.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    raster = read_geotiff(args.dem)
    src = round(args.size_m / raster.pixel_m)
    region = region_from_raster(raster, args.dem.stem, args.row, args.col, src, src)
    far = min(region.shape)
    prior = prior_predictor(args.band, device=device, size=far)
    predictor = HybridPredictor(run_predictor(args.run, device), prior) if args.run else prior
    budget = LinkBudget()
    e = args.edge
    inner = region.height[e:-e, e:-e]
    k = int(np.argmax(inner))
    a = (k // inner.shape[1] + e, k % inner.shape[1] + e)
    cov_a = site_coverage(predictor, region, np.array([a]), budget)[0].in_region(region.shape)
    if args.target == "lowest":
        k = int(np.argmin(inner))
        b = (k // inner.shape[1] + e, k % inner.shape[1] + e)
    else:
        b = pick_target(cov_a, a, args.min_dist)
    cands = candidate_grid(np.ones(region.shape, bool), args.stride)
    t0 = time.perf_counter()
    plan = plan_relays(predictor, region, a, b, cands, budget)
    seconds = time.perf_counter() - t0
    result = {"dem": args.dem.name, "crop_px": [args.row, args.col, src, src],
              "region_shape": list(region.shape), "band": args.band, "predictor": predictor.name,
              "target_rule": args.target, "a": list(a), "b": list(b), "a_b_distance_m": float(np.hypot(a[0] - b[0], a[1] - b[1])),
              "a_covers_share": float(cov_a.mean()), "found": plan.found, "relays": plan.relays,
              "path": [list(x) for x in plan.path], "hop_margins_db": plan.hop_margins_db,
              "candidates": plan.candidates, "seconds": seconds, "device": device_name(device),
              "max_pl_db": budget.max_pl_db, "commit": git_commit()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    save_figure(region.height, cov_a, plan.path or [a, b], args.out.with_suffix(".png"))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
