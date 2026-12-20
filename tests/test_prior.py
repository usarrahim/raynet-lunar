"""E1, the E1b mix, and a larger window."""

import torch

from raynet.models.prior import PriorModel


def _scene(size: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A smooth height map, a TX at the centre, and one frequency."""
    g = torch.Generator().manual_seed(seed)
    yy = torch.arange(size, dtype=torch.float32)
    xx = torch.arange(size, dtype=torch.float32)
    base = 8.0 + 3.0 * torch.sin(yy / 18.0).view(-1, 1) + 2.0 * torch.cos(xx / 22.0).view(1, -1)
    noise = torch.rand(size, size, generator=g)
    height = (base + noise).view(1, 1, size, size)
    centre = float(size // 2)
    tx = torch.tensor([[centre, centre]])
    freq = torch.tensor([5.775e9])
    return height, tx, freq


def test_e1_is_fspl_plus_j():
    """E1 pathloss is the prior channel, which is free-space loss plus J."""
    height, tx, freq = _scene(256)
    model = PriorModel()
    pl, feats = model.forward_with_features(height, tx, freq)
    assert torch.allclose(pl, feats[:, 5:6], atol=1e-5)
    assert torch.allclose(feats[:, 5], feats[:, 0] + feats[:, 4], atol=1e-4)


def test_e1b_coeffs_match_e1():
    """Coefficients [0, 1, 1, 0, 0] reproduce E1."""
    height, tx, freq = _scene(256, seed=1)
    e1 = PriorModel()(height, tx, freq)
    e1b = PriorModel(coeffs=[0.0, 1.0, 1.0, 0.0, 0.0])(height, tx, freq)
    assert torch.allclose(e1b, e1, atol=1e-4)


def test_big_window_matches_the_centre():
    """A 512 prior matches the 256 prior on the inner part of the same ground."""
    height, tx, freq = _scene(512, seed=2)
    big = PriorModel(size=512)(height, tx, freq)
    crop = height[:, :, 128:384, 128:384]
    tx_crop = torch.tensor([[128.0, 128.0]])
    small = PriorModel(size=256)(crop, tx_crop, freq)
    centre = big[:, :, 160:352, 160:352]
    inner = small[:, :, 32:224, 32:224]
    assert torch.max(torch.abs(centre - inner)) < 0.5
