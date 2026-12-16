"""Tests for raynet.links: relay chains and route profiles with fake, fully known models."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from raynet.engine import Prediction, prepare_inputs
from raynet.links import best_path, link_margins, plan_relays, route_profile, sample_polyline
from raynet.planner import LinkBudget
from raynet.terrain import Region

GOLDEN = json.loads((Path(__file__).parent / "golden" / "planner_cases.json").read_text())
SIZE = 300  # the fake models see the whole 300 x 300 test region in one window


class WallPredictor:
    """Fake model: LoS if no terrain above 50 m lies on the straight line; PL 50 + 0.2 dB/m in
    LoS and 200 dB in shadow."""

    name, band, size = "wall", "58", SIZE

    def predict(self, height: np.ndarray, tx: np.ndarray) -> Prediction:
        """Sample 400 points on the line TX -> every pixel and look for a tall obstacle."""
        h, t = prepare_inputs(height, tx, SIZE)
        rr, cc = np.mgrid[0:SIZE, 0:SIZE]
        pls, loss = [], []
        for hb, (r0, c0) in zip(h[:, 0], t, strict=True):
            blocked = np.zeros((SIZE, SIZE), bool)
            for f in np.linspace(0, 1, 400)[1:-1]:
                ys = np.rint(r0 + f * (rr - r0)).astype(int)
                xs = np.rint(c0 + f * (cc - c0)).astype(int)
                blocked |= hb[ys, xs] > 50.0
            d = np.hypot(rr - r0, cc - c0)
            pls.append(np.where(blocked, 200.0, 50.0 + 0.2 * d).astype(np.float32))
            loss.append(~blocked)
        return Prediction(np.stack(pls), np.stack(loss))


def wall_region(gap: bool) -> Region:
    """A 100 m wall along col 150; with `gap`, rows 240-299 are open."""
    h = np.zeros((SIZE, SIZE), np.float32)
    h[: 240 if gap else SIZE, 148:153] = 100.0
    return Region("wall", h)


A, B = (50, 50), (50, 250)
CANDIDATES = np.array([[25, 25], [275, 150], [275, 25], [150, 275]])


def nan_matrix(m: list) -> np.ndarray:
    """JSON null -> NaN."""
    return np.array([[np.nan if v is None else v for v in row] for row in m], dtype=float)


@pytest.mark.parametrize("case", GOLDEN["relay_path"], ids=lambda c: c["comment"][:30])
def test_best_path_golden(case: dict) -> None:
    """Fewest hops, then the strongest weakest hop, then the lowest index."""
    assert best_path(nan_matrix(case["margin"]), case["start"], case["goal"]) == case["path"]


def test_link_margins_use_the_weaker_direction() -> None:
    """Margin = max PL - the larger of the two pathlosses; too weak or unknown = no link."""
    pl = np.array([[0, 100, 130], [110, 0, np.nan], [90, 95, 0]], dtype=float)
    m = link_margins(pl, LinkBudget())
    assert m[0, 1] == pytest.approx(10.0) and m[1, 0] == pytest.approx(10.0)
    assert np.isnan(m[0, 2]) and np.isnan(m[1, 2]) and np.isnan(m[0, 0])


def test_flat_ground_needs_no_relay() -> None:
    """Without the wall, A sees B directly."""
    plan = plan_relays(WallPredictor(), Region("flat", np.zeros((SIZE, SIZE), np.float32)),
                       A, B, CANDIDATES)
    assert plan.found and plan.relays == 0 and plan.path == [A, B]
    assert plan.hop_margins_db == [pytest.approx(120 - (50 + 0.2 * 200))]


def test_wall_with_a_gap_needs_one_relay_in_the_gap() -> None:
    """The only relay that sees both sides stands in the gap of the wall."""
    plan = plan_relays(WallPredictor(), wall_region(gap=True), A, B, CANDIDATES)
    assert plan.relays == 1 and plan.path == [A, (275, 150), B]
    assert all(m >= 0 for m in plan.hop_margins_db)


def test_closed_wall_has_no_chain() -> None:
    """No candidate sees over a closed wall."""
    plan = plan_relays(WallPredictor(), wall_region(gap=False), A, B, CANDIDATES)
    assert not plan.found and plan.relays == 0 and plan.path == []


def test_sample_polyline_steps_and_corners() -> None:
    """Points every metre along an L-shaped route, corners included."""
    pts, d = sample_polyline(np.array([[0.0, 0.0], [0.0, 3.0], [4.0, 3.0]]), 1.0)
    assert d.tolist() == [0, 1, 2, 3, 4, 5, 6, 7]
    assert pts[3].tolist() == [0.0, 3.0] and pts[-1].tolist() == [4.0, 3.0]


def test_route_profile_finds_the_shadow() -> None:
    """A route along the wall's far side: visible near the gap, in shadow further up."""
    region = wall_region(gap=True)
    prof = route_profile(WallPredictor(), region, (275, 100), np.array([[299, 200], [0, 200]]))
    assert prof.ok[0] and not prof.ok[-1]
    outages = prof.outages()
    assert len(outages) == 1 and outages[0][1] == prof.distance_m[-1]
    assert np.allclose(prof.rss_dbm[prof.ok], 20 - (50 + 0.2 * np.hypot(
        prof.points[prof.ok, 0] - 275, prof.points[prof.ok, 1] - 100)), atol=0.3)
