"""Regret and exact random recall. No dataset is opened."""

import numpy as np

from raynet.decision_eval import coverage_share, expected_random_recall, score_sites


def test_regret_rank_and_exact_random_recall():
    """True shares 0.9, 0.5, 0.2. Picking the middle site costs 40 percentage points."""
    true = np.array([0.9, 0.5, 0.2])
    scored = score_sites(true, {"model": 1})
    assert scored["model"]["regret_pp"] == 40
    assert scored["model"]["rank"] == 2
    assert scored["model"]["recall_at_1"] == 0
    assert scored["model"]["recall_at_3"] == 1
    assert scored["random"]["recall_at_1"] == expected_random_recall(3, 1)
    assert expected_random_recall(51, 1) == 1 / 51
    assert expected_random_recall(51, 10) == 10 / 51
    assert expected_random_recall(4, 10) == 1


def test_invalid_pixels_are_not_covered():
    """The denominator is the whole map. A masked pixel does not count as covered."""
    pl = np.zeros((4, 4), dtype=np.float32)
    mask = np.zeros((4, 4), dtype=np.float32)
    mask[0, 0] = 1
    assert coverage_share(pl, mask, 120) == 1 / 16


def test_selectors_pass_one_height_per_site() -> None:
    """Every predictor gets a (N, S, S) height batch that matches the N TX sites."""
    from raynet.decision_eval import _selectors_for_maps

    size = 8
    height = np.zeros((size, size), dtype=np.float32)
    tx = np.array([[1.0, 1.0], [4.0, 4.0], [6.0, 2.0]], dtype=np.float32)
    pl = np.full((3, size, size), 100.0, dtype=np.float32)
    pl[1] = 50.0
    mask = np.ones((3, size, size), dtype=np.float32)
    seen = {}

    def fake(heights, sites):
        """Return the true maps and remember the input shapes."""
        seen["shape"] = np.asarray(heights).shape
        return pl

    true, picks = _selectors_for_maps(height, tx, pl, mask, {"fake": fake}, 80.0)
    assert seen["shape"] == (3, size, size)
    assert picks["fake"] == 1
    assert int(np.argmax(true)) == 1
