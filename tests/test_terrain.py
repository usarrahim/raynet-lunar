"""GeoTIFF round trip, 1 m resample, and window placement. Synthetic rasters only."""

import numpy as np

from raynet.terrain import (
    Raster,
    model_window,
    read_geotiff,
    region_from_raster,
    resample,
    roughness_m,
    slope_deg,
    terrain_stats,
    window_origin,
    write_geotiff,
)


def test_geotiff_round_trip_keeps_pixel_centres(tmp_path):
    """The tiepoint is the corner. Pixel (0, 0) is centred half a pixel inside it."""
    height = np.arange(12, dtype=np.float32).reshape(3, 4)
    path = tmp_path / "dem.tif"
    write_geotiff(path, height, pixel_m=5.0, x0=10.0, y0=20.0)
    raster = read_geotiff(path)
    assert raster.pixel_m == 5.0
    assert raster.x0 == 10.0
    assert raster.y0 == 20.0
    assert np.allclose(raster.height, height)


def test_same_resolution_resample_is_the_crop():
    """A 1 m request on a 5 m grid reproduces the source pixels when the scale matches."""
    height = np.arange(6, dtype=np.float32)[:, None] + np.arange(5, dtype=np.float32)[None, :]
    raster = Raster(height, pixel_m=5.0, x0=10.0, y0=20.0)
    out = resample(raster, 1, 1, 4, 3, target_m=5.0)
    assert out.height.shape == (4, 3)
    assert np.allclose(out.height, height[1:5, 1:4])


def test_region_is_one_metre_and_window_stays_inside():
    """A 5 m crop becomes 1 m/px. A TX on the edge shifts the  window inside."""
    height = np.arange(8, dtype=np.float32)[None, :].repeat(8, axis=0)
    raster = Raster(height, pixel_m=5.0, x0=0.0, y0=0.0)
    region = region_from_raster(raster, "flat", 0, 0, 4, 4, source="synthetic")
    assert region.pixel_m == 1.0
    assert region.height.shape == (20, 20)
    origin = window_origin(region.height.shape, (0.2, 0.2), size=8)
    assert origin == (0, 0)
    origin = window_origin(region.height.shape, (19.0, 19.0), size=8)
    assert origin == (12, 12)
    window, local, used = model_window(region, (19.0, 19.0), size=8)
    assert window.shape == (8, 8)
    assert used == (12, 12)
    assert local[0] == np.float32(7.0)


def test_slope_of_a_one_metre_ramp_is_45_degrees():
    """One metre of rise per pixel is 45 degrees. A flat map has no roughness."""
    ramp = np.arange(32, dtype=np.float32)[None, :].repeat(32, axis=0)
    degrees = slope_deg(ramp, pixel_m=1.0)
    assert abs(float(np.median(degrees)) - 45) < 1e-3
    assert roughness_m(np.zeros((32, 32), dtype=np.float32)) == 0.0
    stats = terrain_stats(ramp)
    assert abs(stats["median_slope_deg"] - 45) < 1e-3
    assert stats["relief_m"] == 31
