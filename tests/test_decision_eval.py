"""Tests for raynet.decision_eval with small hand-made terrains (no dataset needed)."""

from __future__ import annotations

from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from raynet.decision_eval import (
    RECALL_K,
    Terrain,
    coverage_share,
    highest_site_selector,
    multi_tx_terrains,
    pick,
    random_rows,
    report,
    summarize,
    terrain_rows,
)

TH = (100.0, 120.0)


def toy_terrain() -> tuple[Terrain, np.ndarray]:
    """3 sites on a 4 x 4 tile with known true coverage shares."""
    pl = np.full((3, 4, 4), 130.0, np.float32)
    pl[0, :2] = 110.0  # site 0: 8 pixels <= 120, 0 pixels <= 100
    pl[1, :3] = 95.0  # site 1: 12 pixels <= 100 (but 4 of them invalid)
    pl[2, :1] = 90.0  # site 2: 4 pixels <= 100
    mask = np.ones((3, 4, 4), bool)
    mask[1, 0] = False
    t = Terrain("t0", np.zeros((4, 4), np.float32), np.array([[0, 0], [1, 1], [3, 3]]), pl, mask)
    return t, coverage_share(t.pl, TH, t.mask)


def test_coverage_share_counts_only_valid_pixels() -> None:
    """Invalid pixels are not covered; the denominator is always the whole tile."""
    _, true = toy_terrain()
    np.testing.assert_allclose(true, [[0, 8 / 16], [8 / 16, 8 / 16], [4 / 16, 4 / 16]])


def test_pick_takes_lowest_index_on_a_tie() -> None:
    """Same rule as the planner's greedy."""
    assert pick(np.array([[1.0], [3.0], [3.0]])).tolist() == [1]


def test_terrain_rows_regret_rank_and_recall() -> None:
    """A selector that prefers site 2 has known regret, rank and recall at each threshold."""
    t, true = toy_terrain()
    scores = np.array([[0.1, 0.1], [0.2, 0.2], [0.9, 0.9]])
    rows = terrain_rows(t, "s", scores, true, TH)
    r100, r120 = rows
    assert r100["picked"] == 2 and r100["regret_pp"] == pytest.approx(25.0) and r100["rank"] == 2
    assert r100["recall@1"] == 0 and r100["recall@3"] == 1
    assert r120["regret_pp"] == pytest.approx(25.0) and r120["rank"] == 3
    # at 120 dB sites 0 and 1 are both best: picking either one is rank 1
    best = terrain_rows(t, "s", np.array([[0.0, 0.5], [0.0, 0.1], [0.0, 0.0]]), true, TH)[1]
    assert best["rank"] == 1 and best["regret_pp"] == 0.0


def test_random_rows_match_brute_force() -> None:
    """Expected regret and recall@K of a random site equal the average over all choices."""
    rng = np.random.default_rng(0)
    true = np.round(rng.random((7, 1)), 1)  # ties on purpose
    t = Terrain("r", np.zeros((2, 2)), np.zeros((7, 2)), np.zeros((7, 2, 2)), np.ones((7, 2, 2), bool))
    row = random_rows(t, true, (100.0,))[0]
    best = true[:, 0].max()
    assert row["regret_pp"] == pytest.approx(100 * np.mean(best - true[:, 0]))
    best_sites = set(np.flatnonzero(true[:, 0] == best))
    for k in RECALL_K:
        subsets = list(combinations(range(7), min(k, 7)))
        brute = np.mean([bool(best_sites & set(s)) for s in subsets])
        assert row[f"recall@{k}"] == pytest.approx(brute)


def test_highest_site_selector() -> None:
    """Scores are the terrain height at each TX."""
    h = np.arange(16, dtype=np.float32).reshape(4, 4)
    s = highest_site_selector(2)(h, np.array([[0, 0], [3, 3]]))
    assert s.tolist() == [[0, 0], [15, 15]]


def test_multi_tx_terrains_keeps_full_groups_only() -> None:
    """Only terrains with exactly n maps are kept, with their dataset indices."""
    ds = SimpleNamespace(items=[(0, {"terrain_id": "a"}), (1, {"terrain_id": "b"}),
                                (2, {"terrain_id": "a"}), (3, {"terrain_id": "c"})])
    assert multi_tx_terrains(ds, n_tx=2) == {"a": [0, 2]}


def test_summary_and_report() -> None:
    """The summary mean lies inside its CI, and the report lists every selector."""
    t, true = toy_terrain()
    rows = terrain_rows(t, "s", np.array([[0.1, 0.1], [0.2, 0.2], [0.9, 0.9]]), true, TH)
    rows += random_rows(t, true, TH)
    summary = summarize(rows)
    for s in summary:
        assert s["ci_low"] <= s["mean_regret_pp"] <= s["ci_high"]
    text = report(summary, "dev", "58", "abc123")
    assert "| s | 1 |" in text and "random (expected)" in text and "PL <= 120 dB" in text
