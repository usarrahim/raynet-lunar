"""Physics formulas, the horizon scan, and line-of-sight checks."""

import json
from pathlib import Path

import numpy as np
import torch

from raynet.data import dihedral, dihedral_point
from raynet.physics import (
    C_M_S,
    NEG,
    PhysicsFeatures,
    fresnel_nu,
    fspl_db,
    knife_edge_db,
    los_bruteforce,
    scan_max_exclusive,
)

VECTORS = Path(__file__).parent / "data" / "test_vectors.json"
ATOL_DB = 0.01


def _load() -> dict:
    """Read the shared formula vectors."""
    return json.loads(VECTORS.read_text(encoding="utf-8"))


def test_formula_vectors():
    """Section 6.3 vectors match within 0.01 dB."""
    data = _load()
    for case in data["fspl_db"]:
        freq = torch.tensor(case["f_hz"], dtype=torch.float64)
        got = fspl_db(torch.tensor(case["d_m"], dtype=torch.float64), freq)
        expected = torch.tensor(case["expected_db"], dtype=torch.float64)
        assert torch.allclose(got, expected, atol=ATOL_DB)
    edge = data["knife_edge_db"]
    got = knife_edge_db(torch.tensor(edge["nu"], dtype=torch.float64))
    expected = torch.tensor(edge["expected_db"], dtype=torch.float64)
    assert torch.allclose(got, expected, atol=ATOL_DB)
    fres = data["fresnel"]
    lam = torch.tensor(C_M_S / fres["f_hz"])
    nu = fresnel_nu(
        torch.tensor(fres["h_m"]),
        torch.tensor(fres["d1_m"]),
        torch.tensor(fres["d2_m"]),
        lam,
    )
    assert abs(float(nu) - fres["nu"]) < ATOL_DB
    assert abs(float(knife_edge_db(nu)) - fres["j_db"]) < ATOL_DB


def _exclusive_cummax(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exclusive cummax. Position 0 is NEG and index 0. Later ties keep the first index."""
    inclusive, index = torch.cummax(values, dim=-1)
    neg = torch.full_like(values[..., :1], NEG)
    shifted_v = torch.cat([neg, inclusive[..., :-1]], dim=-1)
    shifted_i = torch.cat([torch.zeros_like(index[..., :1]), index[..., :-1]], dim=-1)
    return shifted_v, shifted_i.float()


def test_scan_matches_exclusive_cummax():
    """scan_max_exclusive matches a shifted cummax for R = 256 and R = 363."""
    hand = torch.tensor([1.0, 3.0, 2.0, 5.0])
    got_v, got_i = scan_max_exclusive(hand)
    exp_v, exp_i = _exclusive_cummax(hand)
    assert torch.allclose(got_v, exp_v)
    assert torch.equal(got_i, exp_i)
    for length in (256, 363):
        values = torch.randn(3, 5, length)
        got_v, got_i = scan_max_exclusive(values)
        exp_v, exp_i = _exclusive_cummax(values)
        assert torch.allclose(got_v, exp_v, atol=1e-5)
        assert torch.equal(got_i, exp_i)


def test_flat_terrain_is_free_space():
    """On flat ground every pixel is LoS, J is 0, and the prior equals free-space loss."""
    height = torch.zeros(1, 1, 256, 256)
    tx = torch.tensor([[128.0, 100.0]])
    freq = torch.tensor([5.775e9])
    feats = PhysicsFeatures()(height, tx, freq)
    assert torch.all(feats[:, 1] >= 0.5)
    assert torch.allclose(feats[:, 4], torch.zeros_like(feats[:, 4]), atol=1e-3)
    assert torch.allclose(feats[:, 5], feats[:, 0], atol=1e-3)


def test_wall_shadows_the_far_pixel():
    """A 10 m wall at cols 150-152 blocks (128, 200) and leaves (128, 130) in LoS."""
    height = torch.zeros(1, 1, 256, 256)
    height[0, 0, :, 150:153] = 10.0
    tx = torch.tensor([[128.0, 100.0]])
    freq = torch.tensor([5.775e9])
    feats = PhysicsFeatures()(height, tx, freq)
    assert float(feats[0, 1, 128, 200]) == 0.0
    assert float(feats[0, 4, 128, 200]) > 20.0
    assert float(feats[0, 1, 128, 130]) == 1.0


def _smooth(seed: int) -> np.ndarray:
    """A gentle height map, metres above its own minimum."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:256, 0:256]
    height = np.zeros((256, 256), dtype=np.float64)
    for _ in range(4):
        freq_y = rng.uniform(1.0, 3.0)
        freq_x = rng.uniform(1.0, 3.0)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        amp = rng.uniform(2.0, 8.0)
        height += amp * np.sin(2 * np.pi * (freq_y * yy + freq_x * xx) / 256.0 + phase)
    return (height - height.min()).astype(np.float32)


def test_los_agrees_with_brute_force():
    """Mean LoS agreement is at least 99%, and the worst map is at least 98.5%."""
    scores = []
    freq = torch.tensor([5.775e9])
    model = PhysicsFeatures()
    for seed in range(10):
        height = _smooth(seed)
        tx_row, tx_col = 40 + seed * 15, 50 + seed * 12
        truth = los_bruteforce(height, (tx_row, tx_col))
        feats = model(
            torch.from_numpy(height).view(1, 1, 256, 256),
            torch.tensor([[float(tx_row), float(tx_col)]]),
            freq,
        )
        pred = feats[0, 1].numpy() >= 0.5
        scores.append(float((pred == truth).mean()))
    assert sum(scores) / len(scores) >= 0.99
    assert min(scores) >= 0.985


def test_los_rotates_with_the_map():
    """A 90 degree turn of the height and the TX turns the LoS map the same way."""
    height = _smooth(2)
    tx_row, tx_col = 90, 70
    freq = torch.tensor([5.775e9])
    model = PhysicsFeatures()
    first = model(
        torch.from_numpy(height).view(1, 1, 256, 256),
        torch.tensor([[float(tx_row), float(tx_col)]]),
        freq,
    )
    turned = dihedral(height, 1)
    new_row, new_col = dihedral_point(tx_row, tx_col, 1, n=256)
    second = model(
        torch.from_numpy(turned).view(1, 1, 256, 256),
        torch.tensor([[float(new_row), float(new_col)]]),
        freq,
    )
    rotated = dihedral(first[0, 1].numpy(), 1)
    agree = float(((second[0, 1].numpy() >= 0.5) == (rotated >= 0.5)).mean())
    assert agree >= 0.99
