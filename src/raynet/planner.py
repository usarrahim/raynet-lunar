"""Planner core: link budget, coverage and best-site search (P5.3, docs/10_PRODUCT_PLAN.md §4).

All maps live on the region grid (1 m per pixel, (row, col)). A TX only covers pixels inside
its predictor window (`predictor.size`, for example 256 for a network alone, or 1024 for the
hybrid network + prior); pixels outside the window count as "not covered".

Site search:
  1. candidate sites on a grid inside the area of interest (AOI),
  2. screen every candidate with a cheap predictor (the physics prior),
  3. rerank the best `top_k` with the neural model,
  4. greedy max coverage for N transmitters.
Greedy rule (also used by the website): take the largest new covered area inside the AOI;
on a tie take the lowest candidate index; stop when no candidate adds area.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from raynet.engine import Predictor
from raynet.terrain import Region, model_window


@dataclass(frozen=True)
class LinkBudget:
    """Radio link numbers in dBm and dB (dataset TX power is 20 dBm)."""

    tx_power_dbm: float = 20.0
    rx_sensitivity_dbm: float = -100.0
    margin_db: float = 0.0

    @property
    def max_pl_db(self) -> float:
        """Largest pathloss that still gives a working link."""
        return self.tx_power_dbm - self.rx_sensitivity_dbm - self.margin_db

    def rss_dbm(self, pl_db: np.ndarray) -> np.ndarray:
        """Received power in dBm."""
        return self.tx_power_dbm - np.asarray(pl_db)

    def covered(self, pl_db: np.ndarray) -> np.ndarray:
        """True where RSS >= sensitivity + margin."""
        return np.asarray(pl_db) <= self.max_pl_db


@dataclass(frozen=True)
class SiteCoverage:
    """Covered pixels of one TX site, stored only inside its model window."""

    site: tuple[int, int]  # (row, col) in the region
    origin: tuple[int, int]  # top-left of the window in the region
    covered: np.ndarray  # (h, w) bool, the window part that lies inside the region

    def in_region(self, shape: tuple[int, int]) -> np.ndarray:
        """Covered mask on the full region grid."""
        out = np.zeros(shape, dtype=bool)
        r0, c0 = self.origin
        out[r0 : r0 + self.covered.shape[0], c0 : c0 + self.covered.shape[1]] = self.covered
        return out

    def count(self, aoi: np.ndarray, taken: np.ndarray | None = None) -> int:
        """Covered AOI pixels, without the ones in `taken` (both region-sized bool)."""
        r0, c0 = self.origin
        sl = (slice(r0, r0 + self.covered.shape[0]), slice(c0, c0 + self.covered.shape[1]))
        hit = self.covered & aoi[sl]
        if taken is not None:
            hit &= ~taken[sl]
        return int(hit.sum())


@dataclass
class Plan:
    """Result of a site search."""

    sites: list[tuple[int, int]]  # chosen TX sites, in the order greedy picked them
    gains: list[int]  # new AOI pixels each site added
    covered: np.ndarray  # (H, W) bool, joint coverage on the region
    aoi_pixels: int
    screened: int  # candidates checked with the screen predictor
    reranked: int  # candidates checked with the rerank predictor
    info: dict = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        """Joint covered share of the AOI (0..1)."""
        return sum(self.gains) / max(self.aoi_pixels, 1)


def candidate_grid(aoi: np.ndarray, stride: int, margin: int = 0) -> np.ndarray:
    """(K, 2) candidate sites: grid points every `stride` px that lie inside the AOI."""
    if stride < 1:
        raise ValueError("stride must be at least 1")
    rows = np.arange(margin + stride // 2, aoi.shape[0] - margin, stride)
    cols = np.arange(margin + stride // 2, aoi.shape[1] - margin, stride)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")
    pts = np.stack([rr.ravel(), cc.ravel()], axis=1)
    return pts[aoi[pts[:, 0], pts[:, 1]]].astype(np.int64)


def site_coverage(predictor: Predictor, region: Region, sites: np.ndarray, budget: LinkBudget,
                  batch: int = 16) -> list[SiteCoverage]:
    """Coverage of each site (one model window per site), predicted in batches."""
    out: list[SiteCoverage] = []
    for i in range(0, len(sites), batch):
        chunk = sites[i : i + batch]
        wins = [model_window(region, (float(r), float(c)), predictor.size) for r, c in chunk]
        pred = predictor.predict(np.stack([w[0] for w in wins]), np.stack([w[1] for w in wins]))
        for (r, c), (_, _, origin), pl in zip(chunk, wins, pred.pl_db, strict=True):
            h = min(predictor.size, region.shape[0] - origin[0])
            w = min(predictor.size, region.shape[1] - origin[1])
            out.append(SiteCoverage((int(r), int(c)), origin, budget.covered(pl[:h, :w])))
    return out


def greedy(coverages: list[SiteCoverage], aoi: np.ndarray, n_tx: int) -> tuple[list[int], list[int]]:
    """Greedy max coverage: indices of the picked candidates and the new pixels each adds."""
    taken = np.zeros(aoi.shape, dtype=bool)
    picked: list[int] = []
    gains: list[int] = []
    for _ in range(n_tx):
        best, best_gain = -1, 0
        for k, cov in enumerate(coverages):
            if k in picked:
                continue
            g = cov.count(aoi, taken)
            if g > best_gain:  # strict ">" keeps the lowest index on a tie
                best, best_gain = k, g
        if best < 0:
            break
        picked.append(best)
        gains.append(best_gain)
        taken |= coverages[best].in_region(aoi.shape)
    return picked, gains


def search_sites(region: Region, aoi: np.ndarray, screen: Predictor, n_tx: int = 1,
                 rerank: Predictor | None = None, budget: LinkBudget | None = None,
                 stride: int = 16, top_k: int = 32) -> Plan:
    """Best N TX sites for the AOI: screen all candidates, rerank the top K, then greedy."""
    budget = budget or LinkBudget()
    if aoi.shape != region.shape or aoi.dtype != bool:
        raise ValueError("aoi must be a bool array with the region shape")
    if not aoi.any():
        raise ValueError("aoi is empty")
    sites = candidate_grid(aoi, stride)
    screened = site_coverage(screen, region, sites, budget)
    counts = np.array([c.count(aoi) for c in screened])
    order = np.argsort(-counts, kind="stable")[:top_k]  # stable: lowest index first on a tie
    best = [screened[k] for k in order]
    if rerank is not None:
        best = site_coverage(rerank, region, np.array([c.site for c in best]), budget)
    picked, gains = greedy(best, aoi, n_tx)
    covered = np.zeros(aoi.shape, dtype=bool)
    for k in picked:
        covered |= best[k].in_region(aoi.shape)
    return Plan([best[k].site for k in picked], gains, covered, int(aoi.sum()), len(sites),
                len(best) if rerank is not None else 0,
                {"screen": screen.name, "rerank": rerank.name if rerank else None,
                 "stride": stride, "top_k": top_k, "max_pl_db": budget.max_pl_db})
