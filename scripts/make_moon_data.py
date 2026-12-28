"""Files of the Moon view: a small global picture and two measured south-pole regions.

Run: python scripts/make_moon_data.py   (needs data/terrain/ from fetch_terrain.py)
Picture: LRO WAC mosaic, NASA Moon Trek. Heights: LOLA 5 m, Barker et al. 2021.
"""

from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import tifffile
from PIL import Image

MOON_R = 1737400.0
OUT = Path("web/public/moon")
TILES = "https://trek.nasa.gov/tiles/Moon/EQ/LRO_WAC_Mosaic_Global_303ppd_v02/1.0.0/default/default028mm"
SITES = (
    ("Site01", "Connecting ridge", -89.45, 222.69),
    ("Site04", "Shackleton rim", -89.78, 204.27),
)
CELLS = 1000  # 5 km


def stereo(lat: float, lon: float) -> tuple[float, float]:
    """South polar stereographic x, y in metres."""
    rho = 2 * MOON_R * np.tan(np.radians(90 + lat) / 2)
    return rho * np.sin(np.radians(lon)), rho * np.cos(np.radians(lon))


def picture() -> None:
    """The whole Moon as one 4096 x 2048 JPEG. The page shows it until sharper tiles arrive."""
    def tile(key: tuple[int, int]) -> Image.Image:
        with urlopen(f"{TILES}/3/{key[0]}/{key[1]}.jpg", timeout=60) as answer:
            return Image.open(io.BytesIO(answer.read())).convert("L")
    keys = [(r, c) for r in range(8) for c in range(16)]
    image = Image.new("L", (4096, 2048))
    with ThreadPoolExecutor(8) as pool:
        for (r, c), part in zip(keys, pool.map(tile, keys), strict=True):
            image.paste(part, (c * 256, r * 256))
    image.save(OUT / "moon.jpg", quality=80, optimize=True)


def main() -> int:
    """Write everything to web/public/moon."""
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    for code, name, lat, lon in SITES:
        with tifffile.TiffFile(f"data/terrain/{code}_final_adj_5mpp_surf.tif") as tif:
            page = tif.pages[0]
            z = page.asarray()
            left, top = page.tags[33922].value[3:5]
        x, y = stereo(lat, lon)
        # x0, y0: the centre of the first pixel
        row = round((top - y) / 5 - 0.5) - CELLS // 2
        col = round((x - left) / 5 - 0.5) - CELLS // 2
        crop = z[row : row + CELLS, col : col + CELLS].astype("<f4")
        assert crop.shape == (CELLS, CELLS) and np.isfinite(crop).all()
        (OUT / f"{code}.f32").write_bytes(crop.tobytes())
        index.append({"id": code, "name": name, "lat": lat, "lon": lon, "cells": CELLS,
                      "x0": left + 5 * (col + 0.5), "y0": top - 5 * (row + 0.5), "step": 5})
        print(name, f"{crop.min():.0f} to {crop.max():.0f} m, centre {crop[500, 500]:.0f} m")
    (OUT / "sites.json").write_text(json.dumps(index), encoding="utf-8")
    picture()
    print({p.name: p.stat().st_size for p in OUT.iterdir()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
