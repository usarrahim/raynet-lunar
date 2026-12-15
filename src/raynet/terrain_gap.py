"""How different is real lunar terrain from the training terrains? (P5.2, docs/10_PRODUCT_PLAN.md §6)

Usage:  python -m raynet.terrain_gap --data-root data/LunarRM --dem data/terrain/*.tif
Writes results/terrain_gap.md and results/figures/terrain_gap.png.
Real windows: random 256 m x 256 m crops of each DEM, resampled to 1 m/px.
Training windows: one heightmap per random training terrain (dev terrains excluded).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from raynet.data import make_datasets
from raynet.terrain import WINDOW, read_geotiff, region_from_raster, terrain_stats

STAT_KEYS = ("slope_p50_deg", "slope_p90_deg", "slope_p99_deg", "rough_p50_m", "rough_p90_m",
             "rough_p99_m", "relief_p50_m", "relief_p90_m", "relief_p99_m")


def sample_real_windows(dem: Path, n: int, rng: np.random.Generator) -> np.ndarray:
    """n random 256 x 256 windows at 1 m/px from one DEM (only crops without no-data)."""
    raster = read_geotiff(dem)
    src = int(np.ceil(WINDOW / raster.pixel_m)) + 1  # source pixels that cover 256 m
    out: list[np.ndarray] = []
    tries = 0
    while len(out) < n:
        tries += 1
        if tries > 20 * n:
            raise RuntimeError(f"{dem.name}: too many no-data crops")
        r = int(rng.integers(0, raster.height.shape[0] - src))
        c = int(rng.integers(0, raster.height.shape[1] - src))
        try:
            reg = region_from_raster(raster, dem.stem, r, c, src, src)
        except ValueError:
            continue
        out.append(reg.height[:WINDOW, :WINDOW])
    return np.stack(out)


def sample_train_windows(root: Path, n: int, rng: np.random.Generator) -> np.ndarray:
    """Heightmaps of n different random training terrains (dev terrains excluded)."""
    ds = make_datasets(root, "58", augment=False)["train"]
    first: dict[str, int] = {}
    for i, (_, row) in enumerate(ds.items):
        first.setdefault(row["terrain_id"], i)
    ids = sorted(first)
    pick = rng.choice(len(ids), size=min(n, len(ids)), replace=False)
    return np.stack([ds[first[ids[k]]]["height"][0].numpy() for k in pick])


def max_height_range(root: Path) -> float:
    """Upper end of the training height range (metadata.json), used for normalization."""
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    return float(meta["heightmap_range_m"][1])


def plot(groups: dict[str, np.ndarray], out: Path) -> None:
    """Histograms of slope and relief for each group."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from raynet.terrain import slope_deg

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, w in groups.items():
        s = np.concatenate([slope_deg(x).ravel() for x in w])
        axes[0].hist(s, bins=np.linspace(0, 60, 61), density=True, histtype="step", label=name)
        axes[1].hist([x.max() - x.min() for x in w], bins=30, density=True, histtype="step",
                     label=name)
    axes[0].set(xlabel="slope (degrees)", ylabel="density", title="Slope at 1 m/px")
    axes[1].set(xlabel="relief in a 256 m window (m)", title="Relief per window")
    axes[0].legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def report(stats: dict[str, dict[str, float]], h_max: float, over: dict[str, float]) -> str:
    """Markdown table of the statistics (all numbers come from `stats`)."""
    lines = ["# Terrain gap: real lunar DEMs vs training terrains (P5.2)", "",
             "Made by `python -m raynet.terrain_gap`. Windows are 256 m x 256 m at 1 m/px.",
             "Real DEMs are 5 m/px and resampled to 1 m/px (bilinear), so they are smoother",
             "than the 1 m training terrains by construction.", "",
             "| group | windows | " + " | ".join(STAT_KEYS) + " |",
             "|---|---|" + "---|" * len(STAT_KEYS)]
    for name, s in stats.items():
        vals = " | ".join(f"{s[k]:.2f}" for k in STAT_KEYS)
        lines.append(f"| {name} | {int(s['n_windows'])} | {vals} |")
    lines += ["", f"Training height range (metadata.json): 0 to {h_max:.0f} m.", ""]
    lines += [f"- {name}: {100 * v:.1f}% of windows have relief above {h_max:.0f} m"
              for name, v in over.items()]
    lines += ["", "![terrain gap](figures/terrain_gap.png)", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> dict[str, dict[str, float]]:
    """Sample windows, compute statistics, write the report and the figure."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--dem", type=Path, nargs="+", required=True)
    p.add_argument("--n", type=int, default=200, help="windows per group")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results/terrain_gap.md"))
    args = p.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    groups = {"train (synthetic)": sample_train_windows(args.data_root, args.n, rng)}
    for dem in args.dem:
        groups[dem.stem.split("_")[0]] = sample_real_windows(dem, args.n, rng)
    stats = {name: terrain_stats(w) for name, w in groups.items()}
    h_max = max_height_range(args.data_root)
    over = {name: float(np.mean([x.max() - x.min() > h_max for x in w]))
            for name, w in groups.items()}
    plot(groups, args.out.parent / "figures" / "terrain_gap.png")
    args.out.write_text(report(stats, h_max, over), encoding="utf-8")
    print(args.out.read_text(encoding="utf-8"))
    return stats


if __name__ == "__main__":
    main()
