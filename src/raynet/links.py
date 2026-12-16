"""Links between points: relay chains (T3) and signal along a rover route (T4). P5.5.

Relay chain from A to B:
  - nodes = A, B and candidate relay sites,
  - an edge i-j exists when the link works in BOTH directions (PL from i at j, and from j at
    i, both <= the link budget's max PL). The model predicts TX 3 m -> RX 1 m, so this is
    conservative for real relays with higher antennas,
  - the answer is the path with the fewest hops; among those, the one whose weakest hop has
    the largest margin; on a tie, the lowest node index (same rule in the website).
Route profile: received power every `step` metres along a polyline, and the outage parts.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from raynet.engine import Predictor
from raynet.planner import LinkBudget
from raynet.terrain import Region, model_window


def pl_at_points(predictor: Predictor, region: Region, sites: np.ndarray, points: np.ndarray,
                 batch: int = 16) -> np.ndarray:
    """(n_sites, n_points) pathloss in dB from each site to each point; NaN outside the window."""
    out = np.full((len(sites), len(points)), np.nan, dtype=np.float32)
    pts = np.rint(points).astype(int)
    for i in range(0, len(sites), batch):
        chunk = sites[i : i + batch]
        wins = [model_window(region, (float(r), float(c)), predictor.size) for r, c in chunk]
        pred = predictor.predict(np.stack([w[0] for w in wins]), np.stack([w[1] for w in wins]))
        for k, ((_, _, (r0, c0)), pl) in enumerate(zip(wins, pred.pl_db, strict=True)):
            rr, cc = pts[:, 0] - r0, pts[:, 1] - c0
            inside = (rr >= 0) & (rr < predictor.size) & (cc >= 0) & (cc < predictor.size)
            out[i + k, inside] = pl[rr[inside], cc[inside]]
    return out


def link_margins(pl: np.ndarray, budget: LinkBudget) -> np.ndarray:
    """(n, n) margin in dB of the two-way link i-j (the weaker direction); NaN = no link."""
    worst = np.maximum(pl, pl.T)  # the weaker direction; NaN if one direction is unknown
    margin = budget.max_pl_db - worst
    margin[~(margin >= 0)] = np.nan  # no link (too weak or unknown)
    np.fill_diagonal(margin, np.nan)
    return margin


def best_path(margin: np.ndarray, start: int, goal: int) -> list[int] | None:
    """Fewest hops, then the largest weakest-hop margin, then lowest indices; None if no path."""
    n = len(margin)
    edge = ~np.isnan(margin)
    hops = np.full(n, -1)
    hops[start] = 0
    frontier = [start]
    while frontier and hops[goal] < 0:  # breadth-first search: hop count of every node
        nxt = sorted({int(j) for i in frontier for j in np.flatnonzero(edge[i]) if hops[j] < 0})
        for j in nxt:
            hops[j] = hops[frontier[0]] + 1
        frontier = nxt
    if hops[goal] < 0:
        return None
    # best weakest-hop margin per node, layer by layer (only shortest-path edges)
    score = np.full(n, -np.inf)
    score[start] = np.inf
    prev = np.full(n, -1)
    for layer in range(1, hops[goal] + 1):
        for j in np.flatnonzero(hops == layer):
            for i in np.flatnonzero((hops == layer - 1) & edge[:, j]):  # increasing i
                s = min(score[i], margin[i, j])
                if s > score[j]:  # strict ">" keeps the lowest index on a tie
                    score[j], prev[j] = s, i
    path = [goal]
    while path[-1] != start:
        path.append(int(prev[path[-1]]))
    return path[::-1]


@dataclass
class RelayPlan:
    """A chain A -> relays -> B (empty path when no chain exists)."""

    path: list[tuple[int, int]]  # region (row, col) of A, the relays, B
    hop_margins_db: list[float]
    candidates: int

    @property
    def found(self) -> bool:
        """True when A and B are connected."""
        return len(self.path) >= 2

    @property
    def relays(self) -> int:
        """Number of relays needed (0 = direct link)."""
        return max(len(self.path) - 2, 0)


def plan_relays(predictor: Predictor, region: Region, a: tuple[int, int], b: tuple[int, int],
                candidates: np.ndarray, budget: LinkBudget | None = None) -> RelayPlan:
    """Shortest relay chain from a to b using the candidate sites (see the module docstring)."""
    budget = budget or LinkBudget()
    nodes = np.vstack([np.array([a, b]), candidates]).astype(np.int64)
    pl = pl_at_points(predictor, region, nodes, nodes)
    margin = link_margins(pl, budget)
    path = best_path(margin, 0, 1)
    if path is None:
        return RelayPlan([], [], len(candidates))
    hops = [float(margin[i, j]) for i, j in pairwise(path)]
    return RelayPlan([tuple(int(v) for v in nodes[k]) for k in path], hops, len(candidates))


@dataclass
class RouteProfile:
    """Signal along a route: one sample every `step` metres."""

    distance_m: np.ndarray  # (n,) distance along the route
    points: np.ndarray  # (n, 2) region (row, col)
    rss_dbm: np.ndarray  # (n,) NaN where unknown (outside the predictor window)
    ok: np.ndarray  # (n,) bool, link works

    def outages(self) -> list[tuple[float, float]]:
        """(start_m, end_m) of each part of the route where the link does not work."""
        out, start = [], None
        for d, good in zip(self.distance_m, self.ok, strict=True):
            if not good and start is None:
                start = float(d)
            if good and start is not None:
                out.append((start, float(d)))
                start = None
        if start is not None:
            out.append((start, float(self.distance_m[-1])))
        return out


def sample_polyline(points: np.ndarray, step: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Points every `step` m along a polyline (n, 2) and their distance from the start."""
    seg = np.diff(points, axis=0)
    lengths = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(lengths)])
    d = np.arange(0.0, cum[-1] + 1e-9, step)
    rows = np.interp(d, cum, points[:, 0])
    cols = np.interp(d, cum, points[:, 1])
    return np.stack([rows, cols], axis=1), d


def route_profile(predictor: Predictor, region: Region, tx: tuple[int, int], route: np.ndarray,
                  budget: LinkBudget | None = None, step: float = 1.0) -> RouteProfile:
    """Received power from one TX along a route; unknown parts count as outage."""
    budget = budget or LinkBudget()
    pts, d = sample_polyline(np.asarray(route, dtype=np.float64), step)
    pl = pl_at_points(predictor, region, np.array([tx]), pts)[0]
    ok = ~np.isnan(pl) & (pl <= budget.max_pl_db)
    return RouteProfile(d, pts, budget.rss_dbm(pl), ok)
