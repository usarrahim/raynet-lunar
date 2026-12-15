"""Download public lunar DEMs (fixed URLs) to data/terrain/ and write a manifest.

Usage:  python scripts/fetch_terrain.py [--sites Site01 Site04] [--out data/terrain]

The manifest (data/terrain/manifest.json) stores URL, size and sha256 of each file, so a later
run can check that the files did not change. Files that already exist are not downloaded again.
Data: NASA PGDA, LOLA 5 m/px south pole site DEMs (Barker et al. 2021, PSS 203, 105119).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

LOLA_URL = "https://pgda.gsfc.nasa.gov/data/LOLA_5mpp/{site}/{site}_final_adj_5mpp_surf.tif"
# site id -> short description (PGDA product 78; site numbers from Mazarico et al. 2011)
LOLA_SITES = {
    "Site01": "Connecting ridge",
    "Site04": "Shackleton rim",
    "Site07": "Peak near Shackleton",
    "Site11": "de Gerlache rim",
    "Site20": "Leibnitz beta plateau",
    "Site23": "Malapert massif",
}
CITATION = ("Barker, M.K. et al. (2021). Improved LOLA elevation maps for south pole landing "
            "sites. Planetary and Space Science 203, 105119. doi:10.1016/j.pss.2020.105119")


def sha256(path: Path) -> str:
    """SHA-256 of a file, read in 1 MB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    """Download to a .part file first, then rename (no half files on errors)."""
    part = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    part.replace(dest)


def main(argv: list[str] | None = None) -> dict:
    """Fetch the chosen LOLA sites and update the manifest."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sites", nargs="+", default=["Site01", "Site04"], choices=list(LOLA_SITES))
    p.add_argument("--out", type=Path, default=Path("data/terrain"))
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    for site in args.sites:
        url = LOLA_URL.format(site=site)
        dest = args.out / Path(url).name
        if not dest.exists():
            print(f"downloading {site} ({LOLA_SITES[site]}) ...")
            download(url, dest)
        digest = sha256(dest)
        old = manifest.get(site, {}).get("sha256")
        if old and old != digest:
            raise SystemExit(f"{dest.name}: sha256 changed since the last run")
        manifest[site] = {"name": LOLA_SITES[site], "url": url, "file": dest.name,
                          "bytes": dest.stat().st_size, "sha256": digest,
                          "pixel_m": 5.0, "source": "NASA PGDA LOLA 5 m/px", "citation": CITATION}
        print(f"{site}: {dest.stat().st_size:,} bytes, sha256 {digest[:12]}...")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    main()
