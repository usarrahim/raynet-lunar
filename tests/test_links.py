"""Relay paths from the golden file, plus a wall that only a gap relay can cross."""

import json
from pathlib import Path

import numpy as np

from raynet.engine import Prediction
from raynet.links import best_path, link_margins, pl_at_points, plan_relays, route_profile
from raynet.planner import LinkBudget
from raynet.terrain import Region

GOLDEN = Path(__file__).parent / "golden" / "planner_cases.json"


def test_best_path_matches_the_hand_cases():
    """Fewest hops, then the strongest weakest hop, then the lower index."""
    cases = json.loads(GOLDEN.read_text(encoding="utf-8"))["relay_path"]
    for case in cases:
        rows = [[np.nan if value is None else value for value in row] for row in case["margin"]]
        margin = np.asarray(rows)
        path = best_path(margin, case["start"], case["goal"])
        assert path == case["path"]


def test_link_margin_is_two_way_and_drops_unknowns():
    """The weaker direction sets the margin. A negative margin is not a link."""
    budget = LinkBudget()
    pl = np.array([[np.nan, 100.0], [110.0, np.nan]])
    margin = link_margins(pl, budget)
    assert margin[0, 1] == 10
    assert margin[1, 0] == 10
    blocked = link_margins(np.array([[np.nan, 130.0], [130.0, np.nan]]), budget)
    assert np.isnan(blocked[0, 1])


class _Wall:
    """Shadow across a column, except the gap row, which sees both sides."""

    def __init__(self, size: int, wall_col: int, gap_row: int) -> None:
        self.size = size
        self.wall_col = wall_col
        self.gap_row = gap_row
        self.name = "wall"
        self.band = "58"

    def predict(self, height, tx) -> Prediction:
        maps = np.asarray(height, dtype=np.float32)
        sites = np.asarray(tx, dtype=np.float32)
        if maps.ndim == 2:
            maps = maps[None]
        if sites.ndim == 1:
            sites = sites[None]
        batch, side, _ = maps.shape
        _yy, xx = np.mgrid[0:side, 0:side]
        pl = np.empty((batch, side, side), dtype=np.float32)
        for index in range(batch):
            tx_left = sites[index, 1] < self.wall_col
            pixel_left = xx < self.wall_col
            on_gap = _yy == self.gap_row
            tx_on_gap = round(float(sites[index, 0])) == self.gap_row
            blocked = (tx_left != pixel_left) & ~on_gap & ~tx_on_gap
            pl[index] = np.where(blocked, 200, 50)
        return Prediction(pl.astype(np.float32), np.ones_like(pl, dtype=bool))


def test_wall_needs_the_gap_and_a_route_through_it_has_an_outage():
    """No wall: direct. Open gap: one relay. Closed wall: no path. The route records the shadow."""
    side = 40
    region = Region("wall", np.zeros((side, side), np.float32), 0.0, 0.0)
    left = np.array([20.0, 5.0], dtype=np.float32)
    right = np.array([20.0, 35.0], dtype=np.float32)
    gap = np.array([[10.0, 20.0]], dtype=np.float32)
    budget = LinkBudget()
    flat = plan_relays(_Wall(side, wall_col=-1, gap_row=-1), region, left, right, gap, budget)
    assert flat.found
    assert flat.relays == []
    opened = plan_relays(_Wall(side, wall_col=20, gap_row=10), region, left, right, gap, budget)
    assert opened.found
    assert opened.relays == [1]
    closed = plan_relays(_Wall(side, wall_col=20, gap_row=-1), region, left, right, gap, budget)
    assert closed.path is None
    route = route_profile(
        _Wall(side, wall_col=20, gap_row=-1),
        region,
        left,
        [left, right],
        budget,
        step=1.0,
    )
    assert route.outages()


def test_link_losses_are_predicted_a_few_sites_at_a_time():
    """Chunks give the same matrix as single sites, and never exceed max_batch."""
    seen = []

    class Distance:
        """Pathloss is the distance to the site plus the height of the pixel."""

        size = 16
        max_batch = 3

        def predict(self, height, tx):
            seen.append(len(tx))
            rows, cols = np.mgrid[0:16, 0:16]
            maps = [np.hypot(rows - t[0], cols - t[1]) + h for h, t in zip(height, tx, strict=True)]
            pl = np.asarray(maps, dtype=np.float32)
            return Prediction(pl, pl < 0)

    rng = np.random.default_rng(0)
    region = Region("test", rng.random((40, 40)).astype(np.float32), 0.0, 0.0)
    sites = rng.integers(0, 40, size=(8, 2)).astype(np.float32)
    together = pl_at_points(Distance(), region, sites, sites)
    assert seen == [3, 3, 2]
    single = np.vstack([pl_at_points(Distance(), region, [site], sites) for site in sites])
    np.testing.assert_array_equal(together, single)
    assert np.isfinite(together).any() and np.isnan(together).any()
