"""Real lunar terrain: GeoTIFF in, 1 m windows out."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates, uniform_filter

PIXEL_SCALE_TAG = 33550
TIEPOINT_TAG = 33922


@dataclass
class Raster:
    """A height grid and where its first pixel centre sits in the world."""

    height: np.ndarray
    pixel_m: float
    x0: float
    y0: float


@dataclass
class Region:
    """A 1 m/px crop that models and the planner can share."""

    name: str
    height: np.ndarray
    x0: float
    y0: float
    pixel_m: float = 1.0
    source: str = ""

    def save(self, path: Path | str) -> None:
        """Write the crop as a compressed npz."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            height=self.height.astype(np.float32),
            x0=self.x0,
            y0=self.y0,
            pixel_m=self.pixel_m,
            name=self.name,
            source=self.source,
        )

    @classmethod
    def load(cls, path: Path | str) -> Region:
        """Read a crop written by save."""
        with np.load(path) as payload:
            return cls(
                str(payload["name"]),
                payload["height"],
                float(payload["x0"]),
                float(payload["y0"]),
                float(payload["pixel_m"]),
                str(payload["source"]),
            )


def read_geotiff(path: Path | str) -> Raster:
    """Read a LOLA GeoTIFF. Pixel (0, 0) is centred half a pixel inside the tiepoint."""
    with tifffile.TiffFile(path) as handle:
        page = handle.pages[0]
        height = np.asarray(page.asarray(), dtype=np.float32)
        scale = page.tags[PIXEL_SCALE_TAG].value
        tie = page.tags[TIEPOINT_TAG].value
    pixel_m = float(scale[0])
    tie_x, tie_y = float(tie[3]), float(tie[4])
    return Raster(height, pixel_m, tie_x + pixel_m / 2, tie_y - pixel_m / 2)


def write_geotiff(
    path: Path | str,
    height: np.ndarray,
    pixel_m: float,
    x0: float,
    y0: float,
) -> None:
    """Write a grid that read_geotiff turns back into the same centres."""
    tie_x = float(x0) - pixel_m / 2
    tie_y = float(y0) + pixel_m / 2
    tifffile.imwrite(
        path,
        np.asarray(height, dtype=np.float32),
        extratags=[
            (PIXEL_SCALE_TAG, "d", 3, (float(pixel_m), float(pixel_m), 0.0)),
            (TIEPOINT_TAG, "d", 6, (0.0, 0.0, 0.0, tie_x, tie_y, 0.0)),
        ],
    )


def resample(
    raster: Raster,
    row0: int,
    col0: int,
    rows: int,
    cols: int,
    target_m: float = 1.0,
) -> Raster:
    """Bilinear crop. Output pixel centres land on the same world points as the source."""
    out_rows = round(rows * raster.pixel_m / target_m)
    out_cols = round(cols * raster.pixel_m / target_m)
    src_rows = row0 + (np.arange(out_rows) + 0.5) * target_m / raster.pixel_m - 0.5
    src_cols = col0 + (np.arange(out_cols) + 0.5) * target_m / raster.pixel_m - 0.5
    grid_r, grid_c = np.meshgrid(src_rows, src_cols, indexing="ij")
    sampled = map_coordinates(raster.height, [grid_r, grid_c], order=1, mode="nearest")
    x_left = raster.x0 + col0 * raster.pixel_m - raster.pixel_m / 2
    y_top = raster.y0 - row0 * raster.pixel_m + raster.pixel_m / 2
    return Raster(
        sampled.astype(np.float32),
        target_m,
        x_left + 0.5 * target_m,
        y_top - 0.5 * target_m,
    )


def region_from_raster(
    raster: Raster,
    name: str,
    row0: int,
    col0: int,
    rows: int,
    cols: int,
    source: str = "",
) -> Region:
    """Resample one window to 1 m/px and wrap it as a Region."""
    grid = resample(raster, row0, col0, rows, cols, target_m=1.0)
    return Region(name, grid.height, grid.x0, grid.y0, grid.pixel_m, source)


def window_origin(shape: tuple[int, int], tx, size: int = 256) -> tuple[int, int]:
    """Top-left of a window centred on the TX, shifted inside the region at the edge."""
    height, width = shape
    if height < size or width < size:
        return 0, 0
    row = round(float(tx[0])) - size // 2
    col = round(float(tx[1])) - size // 2
    row = min(max(row, 0), height - size)
    col = min(max(col, 0), width - size)
    return row, col


def model_window(region: Region, tx, size: int = 256):
    """Window height, TX in that window, and the window origin.

    A region smaller than the window is edge-padded. Larger regions are never padded.
    """
    height = np.asarray(region.height, dtype=np.float32)
    site = np.asarray(tx, dtype=np.float32)
    rows, cols = height.shape
    if rows < size or cols < size:
        padded = np.pad(
            height,
            ((0, max(0, size - rows)), (0, max(0, size - cols))),
            mode="edge",
        )
        return padded[:size, :size], site, (0, 0)
    origin = window_origin((rows, cols), site, size)
    row, col = origin
    window = height[row : row + size, col : col + size]
    local = np.array([site[0] - row, site[1] - col], dtype=np.float32)
    return window, local, origin


def slope_deg(height: np.ndarray, pixel_m: float = 1.0) -> np.ndarray:
    """Slope in degrees from the height gradient."""
    gy, gx = np.gradient(np.asarray(height, dtype=np.float64), pixel_m)
    return np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)


def roughness_m(height: np.ndarray) -> float:
    """Std of height after a 9 px mean is removed."""
    values = np.asarray(height, dtype=np.float64)
    smooth = uniform_filter(values, size=9, mode="nearest")
    return float(np.std(values - smooth))


def terrain_stats(height: np.ndarray, pixel_m: float = 1.0) -> dict:
    """Median slope and relief (max - min) of one window."""
    values = np.asarray(height, dtype=np.float32)
    return {
        "median_slope_deg": float(np.median(slope_deg(values, pixel_m))),
        "relief_m": float(values.max() - values.min()),
    }


def find_site(folder: Path | str, site: str) -> Path | None:
    """First GeoTIFF whose name starts with the site id, or None."""
    matches = sorted(Path(folder).glob(f"{site}*.tif"))
    return matches[0] if matches else None
