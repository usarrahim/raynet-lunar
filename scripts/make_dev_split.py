"""Write the dev terrain list from the training index."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from raynet.index import find_data_root, read_index
from raynet.splits import DEV_FRACTION, DEV_SEED, make_dev_split, save_terrains, terrain_groups


def main(argv: list[str] | None = None) -> None:
    """Read train_index.csv and write splits/dev_terrains.txt."""
    parser = argparse.ArgumentParser(description="Make the dev terrain split.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", type=Path, default=Path("splits") / "dev_terrains.txt")
    args = parser.parse_args(argv)
    root = find_data_root(args.data_root)
    rows = read_index(root / "train_index.csv")
    ids = make_dev_split(rows)
    groups = terrain_groups(rows)
    counts = Counter(row["terrain_id"] for row in rows)
    lines = [f"Dev split: fraction {DEV_FRACTION}, seed {DEV_SEED}."]
    total_maps = 0
    for name in ("multi", "single"):
        chosen = [terrain_id for terrain_id in ids if groups[terrain_id] == name]
        maps = sum(counts[terrain_id] for terrain_id in chosen)
        total_maps += maps
        lines.append(f"{name}: {len(chosen)} terrains, {maps} maps")
    lines.append(f"maps per band: {total_maps}")
    save_terrains(args.out, ids, "\n".join(lines))
    print("\n".join("# " + line for line in lines))
    print(f"wrote {args.out} ({len(ids)} terrains, {total_maps} maps per band)")


if __name__ == "__main__":
    main()
