"""Pick TX sites. Greedy keeps the lowest index when two sites cover the same new ground."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from raynet.terrain import Region, model_window


@dataclass
class LinkBudget:
    """When a pixel counts as covered. Default max pathloss is 120 dB."""

    tx_power_dbm: float = 20.0
    rx_sensitivity_dbm: float = -100.0
    margin_db: float = 0.0

    @property
    def max_pl_db(self) -> float:
        """Highest pathloss that is still covered."""
        return self.tx_power_dbm - self.rx_sensitivity_dbm - self.margin_db

    def rss_dbm(self, pl) -> np.ndarray:
        """Received power. rss = tx power - pathloss."""
        return self.tx_power_dbm - np.asarray(pl, dtype=np.float32)

    def covered(self, pl) -> np.ndarray:
        """True where pathloss is within the budget."""
        return np.asarray(pl) <= self.max_pl_db


@dataclass
class SiteCoverage:
    """Coverage of one site, in the window the model actually saw."""

    site: np.ndarray
    origin: tuple[int, int]
    covered: np.ndarray

    def in_region(self, shape: tuple[int, int]) -> np.ndarray:
        """Paste the window onto a full-region map."""
        full = np.zeros(shape, dtype=bool)
        row, col = self.origin
        height, width = self.covered.shape
        full[row : row + height, col : col + width] = self.covered
        return full

    def count(self, aoi: np.ndarray, taken: np.ndarray | None) -> int:
        """New covered AOI pixels. `taken` pixels are already served."""
        mask = self.in_region(aoi.shape) & aoi
        if taken is not None:
            mask = mask & ~taken
        return int(np.count_nonzero(mask))


@dataclass
class Plan:
    """The sites greedy kept, and how many new pixels each one added."""

    sites: np.ndarray
    gains: list[int]
    covered: np.ndarray
    aoi_pixels: int
    screened: int
    reranked: int
    info: dict = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        """Share of the area of interest that the plan covers."""
        if self.aoi_pixels <= 0:
            return 0.0
        return float(np.count_nonzero(self.covered)) / self.aoi_pixels


def candidate_grid(aoi: np.ndarray, stride: int, margin: int = 0) -> np.ndarray:
    """Grid points that start at stride // 2 and sit inside the area of interest."""
    height, width = aoi.shape
    start = stride // 2
    points = []
    for row in range(margin + start, height - margin, stride):
        for col in range(margin + start, width - margin, stride):
            if aoi[row, col]:
                points.append((row, col))
    if not points:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(points, dtype=np.float32)


def site_coverage(
    predictor,
    region: Region,
    sites,
    budget: LinkBudget,
    batch: int = 16,
) -> list[SiteCoverage]:
    """One coverage map per site, from a window of the predictor's size."""
    sites = np.asarray(sites, dtype=np.float32).reshape(-1, 2)
    windows = []
    locals_ = []
    origins = []
    for site in sites:
        window, local, origin = model_window(region, site, predictor.size)
        windows.append(window)
        locals_.append(local)
        origins.append(origin)
    if not windows:
        return []
    parts = []
    for start in range(0, len(windows), batch):
        stop = start + batch
        batch_h = np.stack(windows[start:stop])
        batch_tx = np.stack(locals_[start:stop])
        parts.append(predictor.predict(batch_h, batch_tx))
    pl = np.concatenate([part.pl_db for part in parts], axis=0)
    out = []
    for index, site in enumerate(sites):
        out.append(SiteCoverage(site, origins[index], budget.covered(pl[index])))
    return out


def greedy(coverages: list[np.ndarray], aoi: np.ndarray, n_tx: int) -> tuple[list[int], list[int]]:
    """Sites that add the most new AOI pixels. A tie keeps the lowest index."""
    taken = np.zeros(aoi.shape, dtype=bool)
    remaining = list(range(len(coverages)))
    picked: list[int] = []
    gains: list[int] = []
    for _ in range(n_tx):
        best_index = None
        best_gain = 0
        for index in remaining:
            gain = int(np.count_nonzero(coverages[index] & aoi & ~taken))
            if gain > best_gain:
                best_index = index
                best_gain = gain
        if best_index is None:
            break
        picked.append(best_index)
        gains.append(best_gain)
        taken |= coverages[best_index] & aoi
        remaining.remove(best_index)
    return picked, gains


def search_sites(
    region: Region,
    aoi: np.ndarray,
    screen,
    n_tx: int,
    rerank=None,
    budget: LinkBudget | None = None,
    stride: int = 16,
    top_k: int = 32,
) -> Plan:
    """Screen with the big prior, optionally rerank the top K, then greedy."""
    budget = budget or LinkBudget()
    candidates = candidate_grid(aoi, stride)
    screened = site_coverage(screen, region, candidates, budget)
    scores = [item.count(aoi, None) for item in screened]
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))[:top_k]
    chosen = [screened[index] for index in order]
    reranked = 0
    if rerank is not None and order:
        chosen = site_coverage(rerank, region, candidates[order], budget)
        reranked = len(order)
    maps = [item.in_region(aoi.shape) for item in chosen]
    local, gains = greedy(maps, aoi, n_tx)
    if local:
        sites = np.stack([chosen[index].site for index in local])
        covered = np.zeros(aoi.shape, dtype=bool)
        for index in local:
            covered |= maps[index]
    else:
        sites = np.zeros((0, 2), dtype=np.float32)
        covered = np.zeros(aoi.shape, dtype=bool)
    return Plan(
        sites,
        gains,
        covered & aoi,
        int(np.count_nonzero(aoi)),
        len(candidates),
        reranked,
        {},
    )
