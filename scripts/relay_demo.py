"""Relay chain between the high and low points of a LOLA crop."""

from __future__ import annotations

import argparse
from pathlib import Path

from raynet.demos import relay_region, save_relay
from raynet.engine import PriorNet, TorchPredictor
from raynet.terrain import read_geotiff, region_from_raster


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser(description="Relay chain on one LOLA window.")
    parser.add_argument("--dem", required=True)
    parser.add_argument("--row", type=int, default=200)
    parser.add_argument("--col", type=int, default=200)
    parser.add_argument("--size-m", type=float, default=2048)
    parser.add_argument("--edge", type=float, default=50)
    parser.add_argument("--out", default="results/relay_site01_demo.json")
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
    edge = max(1, round(args.edge))
    point_a, point_b, plan = relay_region(region, screen, edge=edge, stride=max(1, side // 16))
    save_relay(args.out, region, point_a, point_b, plan)
    print(f"wrote {args.out} found={plan.found}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
