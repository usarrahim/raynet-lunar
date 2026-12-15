"""Tests for raynet.planner: golden cases + a fake 'disk' predictor with known answers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from raynet.engine import Prediction, prepare_inputs
from raynet.planner import (
    LinkBudget,
    SiteCoverage,
    candidate_grid,
    greedy,
    search_sites,
    site_coverage,
)
from raynet.terrain import Region

GOLDEN = json.loads((Path(__file__).parent / "golden" / "planner_cases.json").read_text())
RADIUS = 35.0  # disk predictor: PL = 50 + 2 * distance, so PL <= 120 dB inside 35 px


class DiskPredictor:
    """Fake model: pathloss grows with distance only, so coverage is a disk around the TX."""

    name, band, size = "disk", "58", 256

    def predict(self, height: np.ndarray, tx: np.ndarray) -> Prediction:
        """PL = 50 dB + 2 dB per pixel of distance; every pixel is in line of sight."""
        _, t = prepare_inputs(height, tx)  # same input checks as the real engine
        rr, cc = np.mgrid[0:256, 0:256]
        d = np.hypot(rr[None] - t[:, 0, None, None], cc[None] - t[:, 1, None, None])
        pl = (50.0 + 2.0 * d).astype(np.float32)
        return Prediction(pl, np.ones_like(pl, dtype=bool))


def flat(rows: int, cols: int) -> Region:
    """Flat test region."""
    return Region("flat", np.zeros((rows, cols), np.float32))


@pytest.mark.parametrize("case", GOLDEN["link_budget"])
def test_link_budget_golden(case: dict) -> None:
    """RSS and the covered decision match the shared cases."""
    b = LinkBudget(case["tx_power_dbm"], case["rx_sensitivity_dbm"], case["margin_db"])
    assert float(b.rss_dbm(case["pl_db"])) == pytest.approx(case["rss_dbm"])
    assert bool(b.covered(case["pl_db"])) == case["covered"]


@pytest.mark.parametrize("case", GOLDEN["greedy"], ids=lambda c: c["comment"][:30])
def test_greedy_golden(case: dict) -> None:
    """Greedy picks and gains match the hand-made answers (incl. the tie rule)."""
    covs = [SiteCoverage((0, 0), tuple(c["origin"]), np.array(c["covered"], bool))
            for c in case["candidates"]]
    picked, gains = greedy(covs, np.array(case["aoi"], bool), case["n_tx"])
    assert picked == case["picked"] and gains == case["gains"]


def test_candidate_grid_only_inside_aoi() -> None:
    """Grid points are every `stride` px and only where the AOI is True."""
    aoi = np.zeros((64, 64), bool)
    aoi[:, :32] = True
    pts = candidate_grid(aoi, 16)
    assert pts.tolist() == [[8, 8], [8, 24], [24, 8], [24, 24], [40, 8], [40, 24], [56, 8], [56, 24]]
    with pytest.raises(ValueError):
        candidate_grid(aoi, 0)


def test_site_coverage_is_a_disk_and_window_is_clipped() -> None:
    """The fake model covers a disk; a site near the edge keeps its window inside the region."""
    region = flat(300, 300)
    cov = site_coverage(DiskPredictor(), region, np.array([[150, 150], [5, 290]]), LinkBudget())
    rr, cc = np.mgrid[0:300, 0:300]
    disk = np.hypot(rr - 150, cc - 150) <= RADIUS
    np.testing.assert_array_equal(cov[0].in_region(region.shape), disk)
    assert cov[1].origin == (0, 44) and cov[1].covered.shape == (256, 256)
    assert cov[1].in_region(region.shape)[5, 290]


def test_two_patches_need_two_sites() -> None:
    """Two small AOI patches far apart: one TX covers one patch, two TX cover both."""
    region = flat(400, 400)
    aoi = np.zeros(region.shape, bool)
    aoi[40:60, 40:60] = True
    aoi[340:360, 330:350] = True
    one = search_sites(region, aoi, DiskPredictor(), n_tx=1, stride=10, top_k=1000)
    two = search_sites(region, aoi, DiskPredictor(), n_tx=2, stride=10, top_k=1000)
    assert one.coverage == pytest.approx(0.5)
    assert two.coverage == pytest.approx(1.0)
    assert len(two.sites) == 2 and two.gains == [400, 400]
    assert (two.covered & aoi).sum() == aoi.sum()


def test_greedy_gains_never_grow() -> None:
    """Coverage is submodular, so each greedy step adds no more than the step before."""
    region = flat(300, 300)
    aoi = np.ones(region.shape, bool)
    plan = search_sites(region, aoi, DiskPredictor(), n_tx=8, stride=20, top_k=1000)
    assert all(a >= b for a, b in zip(plan.gains, plan.gains[1:], strict=False))
    assert plan.coverage == pytest.approx(plan.covered.sum() / aoi.sum())


def test_rerank_with_all_candidates_equals_full_search() -> None:
    """With K = all candidates and the same model, screen + rerank changes nothing."""
    region = flat(300, 300)
    aoi = np.zeros(region.shape, bool)
    aoi[50:250, 100:200] = True
    full = search_sites(region, aoi, DiskPredictor(), n_tx=3, stride=25, top_k=10_000)
    rer = search_sites(region, aoi, DiskPredictor(), n_tx=3, rerank=DiskPredictor(), stride=25,
                       top_k=10_000)
    assert rer.sites == full.sites and rer.gains == full.gains
    assert rer.reranked == rer.screened and full.reranked == 0


def test_search_rejects_bad_aoi() -> None:
    """The AOI must be a non-empty bool mask with the region shape."""
    region = flat(300, 300)
    with pytest.raises(ValueError):
        search_sites(region, np.ones((10, 10), bool), DiskPredictor())
    with pytest.raises(ValueError):
        search_sites(region, np.zeros(region.shape, bool), DiskPredictor())
