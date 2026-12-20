"""200 random LOLA windows against 200 random training maps."""

from __future__ import annotations

import argparse
from pathlib import Path

from raynet.demos import terrain_gap_text


def main(argv: list[str] | None = None) -> int:
    """CLI. Writes results/terrain_gap.md."""
    parser = argparse.ArgumentParser(description="Compare LOLA windows with training height maps.")
    parser.add_argument("--terrain", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", default="results/terrain_gap.md")
    parser.add_argument("--windows", type=int, default=200)
    args = parser.parse_args(argv)
    text = terrain_gap_text(args.terrain, args.data_root, n_windows=args.windows)
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
