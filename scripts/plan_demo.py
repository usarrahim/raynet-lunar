"""Run the planner on a crop of a real LOLA DEM and save the plan (JSON) and a figure.

Usage:
  python scripts/plan_demo.py --dem data/terrain/Site01_final_adj_5mpp_surf.tif \
      --row 1500 --col 1500 --size-m 2048 --far 1024 --n-tx 3 --stride 128 --top-k 16 \
      [--run runs/E4_58_s0] --out results/p53_site01_demo
Each TX is judged on a --far x --far window (E1b prior). With --run, the top K candidates are
rechecked with the hybrid predictor: the network in 256 m around the TX, the prior outside.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from raynet.engine import HybridPredictor, prior_predictor, run_predictor
from raynet.planner import LinkBudget, search_sites
from raynet.run_info import device_name, git_commit
from raynet.terrain import read_geotiff, region_from_raster


def save_figure(height: np.ndarray, covered: np.ndarray, sites: list, out: Path) -> None:
    """Hillshade-like height image, covered area in colour, chosen sites as stars."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(height, cmap="gray")
    ax.imshow(np.ma.masked_where(~covered, covered), cmap="viridis", alpha=0.45, vmin=0, vmax=1)
    for k, (r, c) in enumerate(sites):
        ax.plot(c, r, "*", ms=16, mec="k", mfc="gold")
        ax.annotate(str(k + 1), (c, r), xytext=(6, 6), textcoords="offset points", color="w")
    ax.set(title="Planned TX sites (gold) and covered area", xlabel="col (m)", ylabel="row (m)")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> dict:
    """Crop, plan, save."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dem", type=Path, required=True)
    p.add_argument("--row", type=int, required=True, help="top-left source pixel")
    p.add_argument("--col", type=int, required=True)
    p.add_argument("--size-m", type=int, default=1024)
    p.add_argument("--band", default="58", choices=["58", "415"])
    p.add_argument("--n-tx", type=int, default=3)
    p.add_argument("--stride", type=int, default=64)
    p.add_argument("--top-k", type=int, default=16)
    p.add_argument("--far", type=int, default=1024, help="window side per TX (m)")
    p.add_argument("--sensitivity", type=float, default=-100.0, help="RX sensitivity (dBm)")
    p.add_argument("--run", type=Path, default=None, help="trained run for the rerank step")
    p.add_argument("--out", type=Path, required=True, help="output path without extension")
    args = p.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    raster = read_geotiff(args.dem)
    src = round(args.size_m / raster.pixel_m)
    region = region_from_raster(raster, args.dem.stem, args.row, args.col, src, src)
    aoi = np.ones(region.shape, bool)
    screen = prior_predictor(args.band, device=device, size=args.far)
    rerank = HybridPredictor(run_predictor(args.run, device), screen) if args.run else None
    budget = LinkBudget(rx_sensitivity_dbm=args.sensitivity)
    t0 = time.perf_counter()
    plan = search_sites(region, aoi, screen, args.n_tx, rerank, budget, args.stride, args.top_k)
    seconds = time.perf_counter() - t0

    result = {"dem": args.dem.name, "crop_px": [args.row, args.col, src, src],
              "region_shape": list(region.shape), "band": args.band, "far_window": args.far, "sites": plan.sites,
              "gains_px": plan.gains, "coverage": plan.coverage, "aoi_px": plan.aoi_pixels,
              "screened": plan.screened, "reranked": plan.reranked, "seconds": seconds,
              "device": device_name(device), "commit": git_commit(), **plan.info}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    save_figure(region.height, plan.covered, plan.sites, args.out.with_suffix(".png"))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
