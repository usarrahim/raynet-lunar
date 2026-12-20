"""Copy the files the website will publish into work/web_assets."""

from __future__ import annotations

import argparse

from raynet.web_assets import build_web_assets


def main(argv: list[str] | None = None) -> int:
    """CLI."""
    parser = argparse.ArgumentParser(description="Collect web assets from a work folder.")
    parser.add_argument("--work", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    dest = build_web_assets(args.work, args.out)
    print(f"wrote {dest / 'index.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
