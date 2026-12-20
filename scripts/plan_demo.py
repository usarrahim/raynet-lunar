"""Plan a few TX sites on one LOLA crop. The heavy run belongs on Colab."""

from __future__ import annotations

import argparse
from pathlib import Path

from raynet.demos import plan_region, save_plan
from raynet.engine import PriorNet, TorchPredictor
from raynet.terrain import read_geotiff, region_from_raster


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser(description="TX plan for one LOLA window.")
    parser.add_argument("--dem", required=True)
    parser.add_argument("--row", type=int, default=200)
    parser.add_argument("--col", type=int, default=200)
    parser.add_argument("--size-m", type=float, default=2048)
    parser.add_argument("--n-tx", type=int, default=3)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--out", default="results/p_site01_demo.json")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    raster = read_geotiff(args.dem)
    rows = max(1, round(args.size_m / raster.pixel_m))
    name = Path(args.dem).stem
    region = region_from_raster(raster, name, args.row, args.col, rows, rows, args.dem)
    side = int(region.height.shape[0])
    screen = TorchPredictor(
        PriorNet("58", [0.0, 1.0, 1.0, 0.0, 0.0], side),
        "E1",
        "58",
        args.device,
        max_batch=1,
        size=side,
    )
    plan = plan_region(region, screen, n_tx=args.n_tx, stride=args.stride, top_k=args.top_k)
    save_plan(args.out, region, plan)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
