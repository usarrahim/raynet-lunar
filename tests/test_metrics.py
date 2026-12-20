"""Pooled RMSE, regions, and coverage use the valid mask only."""

import math

import pytest
import torch

from raynet.metrics import (
    COVERAGE_ACC_DB,
    MetricAccumulator,
    combined_score,
    region_masks,
)


def test_pooled_rmse_ignores_invalid_pixels():
    """One valid error of 3 dB stays 3 dB even when invalid pixels are huge."""
    pred = torch.zeros(1, 1, 4, 4)
    gt = torch.zeros(1, 1, 4, 4)
    mask = torch.zeros(1, 1, 4, 4)
    mask[0, 0, 0, 0] = 1
    pred[0, 0, 0, 0] = 3
    pred[0, 0, 1:, :] = 100
    los = torch.ones(1, 1, 4, 4)
    tx = torch.tensor([[0.0, 0.0]])
    acc = MetricAccumulator()
    acc.update(pred, gt, mask, los, tx)
    summary = acc.summary()
    assert summary["rmse_db"] == pytest.approx(3.0)
    assert summary["bias_db"] == pytest.approx(3.0)
    assert summary["rmse_db_allpx_diagnostic"] != pytest.approx(3.0)


def test_two_maps_pool_by_valid_count():
    """The pooled RMSE weights maps by their valid-pixel counts."""
    pred = torch.zeros(2, 1, 2, 2)
    gt = torch.zeros(2, 1, 2, 2)
    mask = torch.zeros(2, 1, 2, 2)
    mask[0, 0, 0, 0] = 1
    mask[1, 0, :, :] = 1
    pred[0, 0, 0, 0] = 3
    pred[1] = 1
    los = torch.ones(2, 1, 2, 2)
    tx = torch.zeros(2, 2)
    acc = MetricAccumulator()
    acc.update(pred, gt, mask, los, tx)
    # sse = 9 + 4 * 1, n = 1 + 4
    summary = acc.summary()
    assert summary["rmse_db"] == pytest.approx(math.sqrt(13 / 5))
    assert summary["mean_per_map_rmse_db"] == pytest.approx((3.0 + 1.0) / 2)


def test_regions_are_disjoint_and_cover_the_mask():
    """los_core, nlos_core, and border partition the valid pixels."""
    los = torch.zeros(1, 1, 8, 8)
    los[0, 0, :, :4] = 1
    mask = torch.ones(1, 1, 8, 8)
    mask[0, 0, 0, :] = 0
    regions = region_masks(los, mask)
    total = torch.zeros(1, 1, 8, 8, dtype=torch.bool)
    for name in ("los_core", "nlos_core", "border"):
        piece = regions[name]
        assert not torch.any(piece & total)
        assert not torch.any(piece & (mask <= 0.5))
        total = total | piece
    assert torch.equal(total, mask > 0.5)


def test_coverage_counts():
    """Accuracy and F1 use the class 'not covered' on valid pixels only."""
    gt = torch.tensor([100.0, 130.0, 140.0, 110.0]).view(1, 1, 1, 4)
    pred = torch.tensor([100.0, 130.0, 100.0, 140.0]).view(1, 1, 1, 4)
    mask = torch.ones(1, 1, 1, 4)
    los = torch.ones(1, 1, 1, 4)
    tx = torch.tensor([[0.0, 0.0]])
    acc = MetricAccumulator()
    acc.update(pred, gt, mask, los, tx)
    block = acc.summary()["coverage"][str(int(COVERAGE_ACC_DB))]
    assert block["accuracy"] == pytest.approx(0.5)
    assert block["f1_not_covered"] == pytest.approx(0.5)


def test_combined_score():
    """The two bands have equal weight."""
    assert combined_score(4.0, 6.0) == 5.0
