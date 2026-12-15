"""Tests for raynet.terrain with small synthetic GeoTIFFs (no download needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from raynet.terrain import (
    WINDOW,
    Raster,
    Region,
    model_window,
    read_geotiff,
    region_from_raster,
    resample,
    slope_deg,
    terrain_stats,
    write_geotiff,
)


def test_read_geotiff_georeference(tmp_path: Path) -> None:
    """Heights come back unchanged; (x0, y0) is the centre of pixel (0, 0)."""
    h = np.arange(12, dtype=np.float32).reshape(3, 4) - 500.0
    write_geotiff(tmp_path / "dem.tif", h, 5.0, -19000.0, -4000.0)
    r = read_geotiff(tmp_path / "dem.tif")
    np.testing.assert_array_equal(r.height, h)
    assert (r.pixel_m, r.x0, r.y0) == (5.0, -18997.5, -4002.5)


def test_resample_keeps_a_plane_exact() -> None:
    """Bilinear resampling of a tilted plane at 5 m -> 1 m gives the same plane (inside)."""
    rows, cols = np.mgrid[0:20, 0:20]
    src = (2.0 * cols * 5.0 + 0.5 * rows * 5.0).astype(np.float32)  # height in m, x and y in m
    dst = resample(src, 5.0, 1.0)
    assert dst.shape == (100, 100)
    rr, cc = np.mgrid[0:100, 0:100]
    expect = 2.0 * (cc + 0.5 - 2.5) + 0.5 * (rr + 0.5 - 2.5)  # pixel centres in metres
    inner = (slice(3, 97), slice(3, 97))  # the outer half source pixel is clamped
    np.testing.assert_allclose(dst[inner], expect[inner], atol=1e-3)


def test_region_georeference_follows_the_crop() -> None:
    """Crop at source pixel (2, 3): the first 1 m pixel centre moves by the crop offset."""
    raster = Raster(np.zeros((10, 10), np.float32), 5.0, 1002.5, 2997.5)  # corner (1000, 3000)
    reg = region_from_raster(raster, "test", 2, 3, 4, 4)
    assert reg.shape == (20, 20)
    assert (reg.x0, reg.y0) == (1000 + 15 + 0.5, 3000 - 10 - 0.5)


def test_region_rejects_bad_crops() -> None:
    """Crops outside the raster or with no-data pixels fail early."""
    h = np.zeros((10, 10), np.float32)
    h[5, 5] = np.nan
    raster = Raster(h, 5.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        region_from_raster(raster, "x", 8, 0, 4, 4)
    with pytest.raises(ValueError):
        region_from_raster(raster, "x", 4, 4, 3, 3)


def test_region_save_load(tmp_path: Path) -> None:
    """Height and metadata survive a round trip."""
    reg = Region("ridge", np.random.default_rng(0).random((30, 40), dtype=np.float32),
                 10.0, -20.0, 1.0, {"site": "Site01"})
    reg.save(tmp_path / "r.npz")
    back = Region.load(tmp_path / "r.npz")
    np.testing.assert_array_equal(back.height, reg.height)
    assert (back.name, back.x0, back.y0, back.source) == ("ridge", 10.0, -20.0, {"site": "Site01"})


@pytest.mark.parametrize(("tx", "origin"), [
    ((500.0, 400.0), (372, 272)),   # middle: TX at the window centre
    ((10.0, 20.0), (0, 0)),         # near the top-left corner: window shifted inside
    ((999.0, 799.0), (744, 544)),   # bottom-right corner
])
def test_model_window_stays_inside(tx: tuple[float, float], origin: tuple[int, int]) -> None:
    """The window is 256 x 256 real terrain, and the TX keeps its ground position."""
    rows, cols = np.mgrid[0:1000, 0:800]
    reg = Region("r", (rows * 1000 + cols).astype(np.float32))
    win, wtx, o = model_window(reg, tx)
    assert win.shape == (WINDOW, WINDOW) and o == origin
    assert win[int(wtx[0]), int(wtx[1])] == reg.height[int(tx[0]), int(tx[1])]


def test_model_window_small_region_and_bad_tx() -> None:
    """A region under 256 px is padded; a TX outside the region is an error."""
    reg = Region("small", np.ones((100, 300), np.float32))
    win, wtx, o = model_window(reg, (50.0, 150.0))
    assert win.shape == (WINDOW, WINDOW) and o == (0, 22)
    assert wtx.tolist() == [50.0, 128.0]
    with pytest.raises(ValueError):
        model_window(reg, (100.0, 0.0))


def test_slope_and_stats_on_a_plane() -> None:
    """A plane rising 1 m per metre has a 45 degree slope and no roughness."""
    cols = np.tile(np.arange(WINDOW, dtype=np.float32), (WINDOW, 1))
    assert np.allclose(slope_deg(cols), 45.0)
    s = terrain_stats(cols[None])
    assert abs(s["slope_p50_deg"] - 45.0) < 1e-3
    assert s["rough_p50_m"] < 1e-3 and s["relief_p50_m"] == WINDOW - 1
