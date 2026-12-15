"""Real terrain for the planner: read a DEM, resample to 1 m/px, cut model windows (P5.2).

Conventions (CLAUDE.md): metres, (row, col) = (y, x), pixel centres are integer coordinates.
A `Region` is a large height grid at 1 m per pixel. The model sees one 256 x 256 window of it.
Geo position: the centre of pixel (0, 0) is at projected (x0, y0); x grows with col and y
shrinks with row (north-up raster in a polar stereographic map).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage

WINDOW = 256  # model window size in pixels (1 m each)
TAG_PIXEL_SCALE = 33550  # GeoTIFF ModelPixelScaleTag
TAG_TIEPOINT = 33922  # GeoTIFF ModelTiepointTag


@dataclass(frozen=True)
class Raster:
    """A DEM as read from a GeoTIFF: heights in metres plus the georeference."""

    height: np.ndarray  # (H, W) float32 metres
    pixel_m: float
    x0: float  # projected x of the CENTRE of pixel (0, 0)
    y0: float  # projected y of the CENTRE of pixel (0, 0)


@dataclass
class Region:
    """Heights at 1 m per pixel for planning, with where they came from."""

    name: str
    height: np.ndarray  # (H, W) float32 metres
    x0: float = 0.0
    y0: float = 0.0
    pixel_m: float = 1.0
    source: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        """(rows, cols)."""
        return self.height.shape  # type: ignore[return-value]

    def save(self, path: Path | str) -> None:
        """Save as .npz (height) + metadata in the same file."""
        meta = {"name": self.name, "x0": self.x0, "y0": self.y0, "pixel_m": self.pixel_m,
                "source": self.source}
        np.savez_compressed(path, height=self.height.astype(np.float32), meta=json.dumps(meta))

    @classmethod
    def load(cls, path: Path | str) -> Region:
        """Inverse of `save`."""
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            return cls(meta["name"], z["height"].astype(np.float32), meta["x0"], meta["y0"],
                       meta["pixel_m"], meta["source"])


def read_geotiff(path: Path | str) -> Raster:
    """Read a single-band GeoTIFF DEM (pixel-registered, as the PGDA LOLA files)."""
    import tifffile

    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        height = page.asarray().astype(np.float32)
        scale = page.tags[TAG_PIXEL_SCALE].value
        tie = page.tags[TAG_TIEPOINT].value
    if height.ndim != 2:
        raise ValueError(f"expected one band, got shape {height.shape}")
    if abs(scale[0] - scale[1]) > 1e-9:
        raise ValueError(f"pixels are not square: {scale[:2]}")
    if tie[0] != 0 or tie[1] != 0:
        raise ValueError(f"tie point must be at raster (0, 0), got {tie[:2]}")
    px = float(scale[0])
    # the tie point is the outer corner of pixel (0, 0); move half a pixel to its centre
    return Raster(height, px, float(tie[3]) + px / 2, float(tie[4]) - px / 2)


def write_geotiff(path: Path | str, height: np.ndarray, pixel_m: float, x_corner: float,
                  y_corner: float) -> None:
    """Write a float32 DEM with the two georeference tags `read_geotiff` uses (outer corner)."""
    import tifffile

    tifffile.imwrite(path, np.asarray(height, dtype=np.float32), extratags=[
        (TAG_PIXEL_SCALE, "d", 3, (pixel_m, pixel_m, 0.0), True),
        (TAG_TIEPOINT, "d", 6, (0.0, 0.0, 0.0, x_corner, y_corner, 0.0), True),
    ])


def resample(height: np.ndarray, src_m: float, dst_m: float = 1.0) -> np.ndarray:
    """Bilinear resampling so that pixel centres stay where they are on the ground."""
    rows = int(height.shape[0] * src_m / dst_m)
    cols = int(height.shape[1] * src_m / dst_m)
    # dst pixel j has its centre (j + 0.5) * dst from the outer edge -> src index below
    r = (np.arange(rows) + 0.5) * dst_m / src_m - 0.5
    c = (np.arange(cols) + 0.5) * dst_m / src_m - 0.5
    rr, cc = np.meshgrid(r, c, indexing="ij")
    out = ndimage.map_coordinates(height.astype(np.float64), [rr, cc], order=1, mode="nearest")
    return out.astype(np.float32)


def region_from_raster(raster: Raster, name: str, row: int, col: int, rows: int, cols: int,
                       source: dict | None = None) -> Region:
    """Crop raster pixels [row:row+rows, col:col+cols], then resample them to 1 m/px."""
    if row < 0 or col < 0 or row + rows > raster.height.shape[0] \
            or col + cols > raster.height.shape[1]:
        raise ValueError("crop is outside the raster")
    crop = raster.height[row : row + rows, col : col + cols]
    if not np.isfinite(crop).all():
        raise ValueError("crop has NaN (no data) pixels; choose another area")
    px = raster.pixel_m
    # centre of the first 1 m pixel: outer corner of the crop + 0.5 m
    x0 = raster.x0 - px / 2 + col * px + 0.5
    y0 = raster.y0 + px / 2 - row * px - 0.5
    return Region(name, resample(crop, px, 1.0), x0, y0, 1.0, dict(source or {}))


def window_origin(shape: tuple[int, int], tx: tuple[float, float],
                  size: int = WINDOW) -> tuple[int, int]:
    """Top-left (row, col) of the size x size window around a TX, kept inside the region."""
    def axis(n: int, t: float) -> int:
        start = round(t) - size // 2
        return int(min(max(start, 0), max(n - size, 0)))
    return axis(shape[0], tx[0]), axis(shape[1], tx[1])


def model_window(region: Region, tx: tuple[float, float],
                 size: int = WINDOW) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """(height size x size, tx in window coordinates, window origin) for a TX in the region.

    The window is centred on the TX when possible and shifted at the region edge, so it never
    contains made-up terrain. Only a region smaller than the window is padded (edge values).
    """
    r, c = tx
    if not (0 <= r <= region.shape[0] - 1 and 0 <= c <= region.shape[1] - 1):
        raise ValueError(f"tx {tx} is outside the region {region.shape}")
    r0, c0 = window_origin(region.shape, tx, size)
    win = region.height[r0 : r0 + size, c0 : c0 + size]
    pad = ((0, size - win.shape[0]), (0, size - win.shape[1]))
    if pad[0][1] or pad[1][1]:
        win = np.pad(win, pad, mode="edge")
    return win.astype(np.float32), np.array([r - r0, c - c0], dtype=np.float32), (r0, c0)


def slope_deg(height: np.ndarray, pixel_m: float = 1.0) -> np.ndarray:
    """Surface slope in degrees from central differences."""
    gy, gx = np.gradient(height.astype(np.float64), pixel_m)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)


def roughness_m(height: np.ndarray, size: int = 9) -> np.ndarray:
    """Small-scale roughness: |height - local mean over size x size pixels| in metres."""
    h = height.astype(np.float64)
    return np.abs(h - ndimage.uniform_filter(h, size=size, mode="nearest")).astype(np.float32)


def terrain_stats(windows: np.ndarray) -> dict[str, float]:
    """Summary numbers for a stack of 256 x 256 windows (N, 256, 256) at 1 m/px."""
    slopes = np.concatenate([slope_deg(w).ravel() for w in windows])
    rough = np.concatenate([roughness_m(w).ravel() for w in windows])
    relief = np.array([w.max() - w.min() for w in windows])
    q = (50, 90, 99)
    out = {"n_windows": float(len(windows))}
    out.update({f"slope_p{k}_deg": float(np.percentile(slopes, k)) for k in q})
    out.update({f"rough_p{k}_m": float(np.percentile(rough, k)) for k in q})
    out.update({f"relief_p{k}_m": float(np.percentile(relief, k)) for k in q})
    return out
