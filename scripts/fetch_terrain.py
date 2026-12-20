"""Download LOLA 5 m GeoTIFFs. Do not run this from the unit tests.

Source: https://pgda.gsfc.nasa.gov/data/LOLA_5mpp/ (Barker et al. 2021, PSS 203, 105119).
A file whose sha256 no longer matches the manifest is refused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

SITES = ("Site01", "Site04", "Site07", "Site11", "Site20", "Site23")
CITATION = "Barker et al. 2021, Planetary and Space Science 203, 105119"


def site_url(site: str) -> str:
    """PDS file name for one landing site."""
    name = f"{site}_final_adj_5mpp_surf.tif"
    return f"https://pgda.gsfc.nasa.gov/data/LOLA_5mpp/{site}/{name}"


def fetch(site: str, dest_dir: Path) -> Path:
    """Download one site next to a .part file, then rename it. Stop if the hash changed."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = site_url(site)
    name = url.rsplit("/", 1)[-1]
    dest = dest_dir / name
    partial = dest_dir / f"{name}.part"
    manifest_path = dest_dir / "manifest.json"
    known = {}
    if manifest_path.is_file():
        known = json.loads(manifest_path.read_text(encoding="utf-8"))
    with urlopen(url, timeout=120) as response, partial.open("wb") as handle:
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
    digest = hashlib.sha256(partial.read_bytes()).hexdigest()
    previous = known.get(name, {}).get("sha256")
    if previous and previous != digest:
        partial.unlink(missing_ok=True)
        message = f"{name} sha256 changed ({previous} -> {digest}). Left the old file in place."
        raise SystemExit(message)
    partial.replace(dest)
    known[name] = {
        "url": url,
        "bytes": dest.stat().st_size,
        "sha256": digest,
        "citation": CITATION,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    manifest_path.write_text(json.dumps(known, indent=2) + "\n", encoding="utf-8")
    return dest


def main(argv: list[str] | None = None) -> int:
    """CLI. Default sites are the two the pipeline demos use."""
    parser = argparse.ArgumentParser(description="Download LOLA 5 m/px GeoTIFFs.")
    parser.add_argument("--sites", nargs="+", default=["Site01", "Site04"])
    parser.add_argument("--out", default="data/terrain")
    args = parser.parse_args(argv)
    for site in args.sites:
        if site not in SITES:
            raise SystemExit(f"unknown site {site}")
        path = fetch(site, Path(args.out))
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
