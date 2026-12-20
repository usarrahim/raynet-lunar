"""Greedy placement against hand-checked cases, and a disk predictor against numpy."""

import json
from pathlib import Path

import numpy as np

from raynet.engine import Prediction
from raynet.planner import LinkBudget, greedy, site_coverage
from raynet.terrain import Region

GOLDEN = Path(__file__).parent / "golden" / "planner_cases.json"


def _cases():
    """Hand-checked budgets, greedy picks, and relay paths."""
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


def test_link_budget_matches_the_hand_cases():
    """RSS is tx power minus pathloss. Covered includes the budget itself."""
    for case in _cases()["link_budget"]:
        budget = LinkBudget(case["tx_power_dbm"], case["rx_sensitivity_dbm"], case["margin_db"])
        assert budget.max_pl_db == case["max_pl_db"]
        assert float(budget.rss_dbm(case["pl_db"])) == case["rss_dbm"]
        assert bool(budget.covered(case["pl_db"])) is case["covered"]


def test_greedy_keeps_the_lower_index_on_a_tie():
    """The golden covers were counted by hand. A tie does not depend on dict order."""
    aoi = np.ones((1, 4), dtype=bool)
    for case in _cases()["greedy"]:
        covers = [np.asarray(row, dtype=bool).reshape(1, 4) for row in case["cover"]]
        picked, gains = greedy(covers, aoi, case["n_tx"])
        assert picked == case["picked"]
        assert gains == case["gains"]


class _Disk:
    """PL = 50 + 2·distance. Covered inside 35 px at the default 120 dB budget."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.name = "disk"
        self.band = "58"

    def predict(self, height, tx) -> Prediction:
        maps = np.asarray(height, dtype=np.float32)
        sites = np.asarray(tx, dtype=np.float32)
        if maps.ndim == 2:
            maps = maps[None]
        if sites.ndim == 1:
            sites = sites[None]
        batch, side, _ = maps.shape
        yy, xx = np.mgrid[0:side, 0:side]
        pl = np.empty((batch, side, side), dtype=np.float32)
        for index in range(batch):
            distance = np.hypot(yy - sites[index, 0], xx - sites[index, 1])
            pl[index] = 50 + 2 * distance
        return Prediction(pl, np.ones_like(pl, dtype=bool))


def _numpy_count(tx, side: int) -> int:
    """Independent covered-pixel count. 50 + 2·d <= 120 means d <= 35."""
    yy, xx = np.mgrid[0:side, 0:side]
    distance = np.hypot(yy - tx[0], xx - tx[1])
    return int(np.count_nonzero(50 + 2 * distance <= 120))


def test_disk_coverage_matches_numpy_and_prefers_the_centre():
    """The centre covers more than a corner. Two identical sites keep the lower index."""
    side = 64
    region = Region("disk", np.zeros((side, side), np.float32), 0.0, 0.0)
    centre = np.array([32.0, 32.0], dtype=np.float32)
    corner = np.array([2.0, 2.0], dtype=np.float32)
    coverages = site_coverage(_Disk(side), region, [centre, corner], LinkBudget())
    assert coverages[0].count(np.ones((side, side), dtype=bool), None) == _numpy_count(centre, side)
    assert coverages[1].count(np.ones((side, side), dtype=bool), None) == _numpy_count(corner, side)
    aoi = np.ones((side, side), dtype=bool)
    picked, _gains = greedy([item.in_region(aoi.shape) for item in coverages], aoi, 1)
    assert picked == [0]
    twin = site_coverage(_Disk(side), region, [centre, centre], LinkBudget())
    picked, gains = greedy([item.in_region(aoi.shape) for item in twin], aoi, 1)
    assert picked == [0]
    assert gains[0] == _numpy_count(centre, side)
