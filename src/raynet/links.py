"""Relay chains and route outages. A missing or negative margin is not a link."""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from raynet.planner import LinkBudget
from raynet.terrain import Region, model_window


@dataclass
class RelayPlan:
    """A path from A to B. `relays` leaves the two ends out."""

    path: list[int] | None
    hop_margins_db: list[float]
    candidates: np.ndarray

    @property
    def found(self) -> bool:
        """True when A can reach B."""
        return self.path is not None

    @property
    def relays(self) -> list[int]:
        """Candidate indices on the path, excluding A and B."""
        if not self.path:
            return []
        return self.path[1:-1]


@dataclass
class RouteProfile:
    """Signal along a route. Unknown samples count as outage."""

    distance_m: np.ndarray
    points: np.ndarray
    rss_dbm: np.ndarray
    ok: np.ndarray

    def outages(self) -> list[tuple[float, float]]:
        """Contiguous stretches that are not ok, as (start m, end m)."""
        spans = []
        start = None
        for index, good in enumerate(self.ok):
            if not good and start is None:
                start = float(self.distance_m[index])
            if good and start is not None:
                spans.append((start, float(self.distance_m[index])))
                start = None
        if start is not None:
            spans.append((start, float(self.distance_m[-1])))
        return spans


def pl_at_points(predictor, region: Region, sites, points) -> np.ndarray:
    """Pathloss from each site to each point. NaN when the point is outside the site window."""
    sites = np.asarray(sites, dtype=np.float32).reshape(-1, 2)
    points = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    out = np.full((len(sites), len(points)), np.nan, dtype=np.float32)
    if len(sites) == 0 or len(points) == 0:
        return out
    # A few sites at a time: 1000 sites on a 2048 window need more than 30 GB at once.
    chunk = max(1, int(getattr(predictor, "max_batch", 8)))
    for start in range(0, len(sites), chunk):
        part = [model_window(region, site, predictor.size) for site in sites[start : start + chunk]]
        pred = predictor.predict(
            np.stack([window for window, _local, _origin in part]),
            np.stack([local for _window, local, _origin in part]),
        )
        for index, (_window, _local, (row, col)) in enumerate(part):
            local = points - np.array([row, col], dtype=np.float32)
            inside = (
                (local[:, 0] >= 0)
                & (local[:, 0] <= predictor.size - 1)
                & (local[:, 1] >= 0)
                & (local[:, 1] <= predictor.size - 1)
            )
            if not np.any(inside):
                continue
            rr = np.clip(np.rint(local[inside, 0]).astype(int), 0, predictor.size - 1)
            cc = np.clip(np.rint(local[inside, 1]).astype(int), 0, predictor.size - 1)
            out[start + index, inside] = pred.pl_db[index, rr, cc]
    return out


def link_margins(pl: np.ndarray, budget: LinkBudget) -> np.ndarray:
    """Two-way margin. The weaker direction wins. Diagonal, unknown, and negative are NaN."""
    values = np.asarray(pl, dtype=np.float64)
    weaker = np.maximum(values, values.T)
    margin = budget.max_pl_db - weaker
    bad = ~np.isfinite(values) | ~np.isfinite(values.T) | (margin < 0)
    margin = margin.astype(np.float64)
    margin[bad] = np.nan
    np.fill_diagonal(margin, np.nan)
    return margin


def best_path(margin: np.ndarray, start: int, goal: int) -> list[int] | None:
    """Fewest hops, then the largest weakest hop. Equal paths keep the lower index."""
    size = int(margin.shape[0])
    if start == goal:
        return [start]
    hops = [10**9] * size
    weak = [float("-inf")] * size
    parent = [-1] * size
    hops[start] = 0
    weak[start] = float("inf")
    layers: list[list[int]] = [[] for _ in range(size)]
    layers[0].append(start)
    for hop in range(size - 1):
        seen = set()
        for node in layers[hop]:
            if node in seen:
                continue
            seen.add(node)
            for nxt in range(size):
                value = margin[node, nxt]
                if not np.isfinite(value):
                    continue
                step = float(value)
                arrived = step if node == start else min(weak[node], step)
                better_hops = hop + 1 < hops[nxt]
                better_margin = hop + 1 == hops[nxt] and arrived > weak[nxt]
                same = hop + 1 == hops[nxt] and arrived == weak[nxt] and node < parent[nxt]
                if not (better_hops or better_margin or same):
                    continue
                hops[nxt] = hop + 1
                weak[nxt] = arrived
                parent[nxt] = node
                layers[hop + 1].append(nxt)
    if parent[goal] < 0:
        return None
    path = [goal]
    while path[-1] != start:
        path.append(parent[path[-1]])
        if len(path) > size:
            return None
    path.reverse()
    return path


def plan_relays(predictor, region: Region, a, b, candidates, budget: LinkBudget) -> RelayPlan:
    """Path from A to B through candidate relays. Direct is allowed and preferred when it works."""
    extra = np.asarray(candidates, dtype=np.float32).reshape(-1, 2)
    nodes = np.vstack([np.asarray(a, dtype=np.float32), extra, np.asarray(b, dtype=np.float32)])
    pl = pl_at_points(predictor, region, nodes, nodes)
    margin = link_margins(pl, budget)
    path = best_path(margin, 0, len(nodes) - 1)
    hops = []
    if path is not None:
        for left, right in itertools.pairwise(path):
            hops.append(float(margin[left, right]))
    return RelayPlan(path, hops, extra)


def sample_polyline(points, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Points spaced about `step` metres along the polyline, plus the distance of each."""
    vertices = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(vertices) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    if len(vertices) == 1:
        return vertices.astype(np.float32), np.zeros(1)
    samples = [vertices[0]]
    distances = [0.0]
    travelled = 0.0
    for start, stop in itertools.pairwise(vertices):
        delta = stop - start
        length = float(np.hypot(delta[0], delta[1]))
        if length == 0:
            continue
        count = max(1, int(np.floor(length / step)))
        for index in range(1, count + 1):
            frac = min(1.0, index * step / length)
            samples.append(start + frac * delta)
            distances.append(travelled + frac * length)
        travelled += length
        samples[-1] = stop
        distances[-1] = travelled
    return np.asarray(samples, dtype=np.float32), np.asarray(distances, dtype=np.float64)


def route_profile(
    predictor,
    region: Region,
    tx,
    route,
    budget: LinkBudget,
    step: float = 1.0,
) -> RouteProfile:
    """RSS along a route. A point the model cannot see is an outage."""
    points, distance = sample_polyline(route, step)
    if len(points) == 0:
        empty = np.zeros(0)
        return RouteProfile(empty, np.zeros((0, 2)), empty, np.zeros(0, dtype=bool))
    pl = pl_at_points(predictor, region, [tx], points)[0]
    rss = budget.rss_dbm(pl)
    known = np.isfinite(pl)
    ok = known & budget.covered(pl)
    rss = np.where(known, rss, np.nan)
    return RouteProfile(distance, points, rss.astype(np.float32), ok)
