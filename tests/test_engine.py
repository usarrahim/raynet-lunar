"""Predictor input checks, the prior's shape, and the hybrid paste."""

import json

import numpy as np
import pytest

from raynet.engine import (
    HybridPredictor,
    Prediction,
    prepare_inputs,
    prior_predictor,
)


class _Const:
    """Predictor that fills the window with one pathloss and one LoS value."""

    def __init__(self, name: str, band: str, size: int, value: float, los: bool) -> None:
        """Remember the constant maps."""
        self.name = name
        self.band = band
        self.size = size
        self.value = value
        self.los_value = los

    def predict(self, height, tx) -> Prediction:
        """Ignore the terrain and return the constant."""
        maps = np.asarray(height)
        batch = 1 if maps.ndim == 2 else maps.shape[0]
        pl = np.full((batch, self.size, self.size), self.value, np.float32)
        los = np.full((batch, self.size, self.size), self.los_value)
        return Prediction(pl, los)


def test_prepare_inputs_rejects_bad_windows():
    """Wrong shape, a NaN, and a TX outside the window are errors."""
    with pytest.raises(ValueError):
        prepare_inputs(np.zeros((4, 4), np.float32), np.array([1.0, 1.0]), 8)
    broken = np.zeros((8, 8), np.float32)
    broken[0, 0] = np.nan
    with pytest.raises(ValueError):
        prepare_inputs(broken, np.array([1.0, 1.0]), 8)
    with pytest.raises(ValueError):
        prepare_inputs(np.zeros((8, 8), np.float32), np.array([8.0, 1.0]), 8)


def test_prepare_inputs_subtracts_the_window_minimum():
    """An offset disappears, and the tensors have a batch and a channel."""
    height = np.full((8, 8), 5.0, np.float32)
    height[1, 2] = 9.0
    maps, tx = prepare_inputs(height, np.array([3.0, 4.0]), 8)
    assert maps.shape == (1, 1, 8, 8)
    assert tx.shape == (1, 2)
    assert float(maps.min()) == pytest.approx(0.0)
    assert float(maps[0, 0, 1, 2]) == pytest.approx(4.0)


def test_prior_predictor_shape(tmp_path):
    """E1b on a small window returns pathloss and a boolean LoS map."""
    path = tmp_path / "coeffs.json"
    path.write_text(json.dumps({"58": {"coeffs": [0, 1, 1, 0, 0]}}), encoding="utf-8")
    predictor = prior_predictor("58", path, "cpu", size=32)
    assert predictor.name == "E1b_58_32"
    out = predictor.predict(np.zeros((32, 32), np.float32), np.array([16.0, 16.0]))
    assert out.pl_db.shape == (1, 32, 32)
    assert out.pl_db.dtype == np.float32
    assert out.los.shape == (1, 32, 32)
    assert out.los.dtype == bool
    assert np.isfinite(out.pl_db).all()


def test_hybrid_pastes_the_near_window():
    """The near map replaces the far map only inside the 4 px window around the TX."""
    near = _Const("near", "58", 4, 1.0, True)
    far = _Const("far", "58", 8, 9.0, False)
    hybrid = HybridPredictor(near, far)
    out = hybrid.predict(np.zeros((8, 8), np.float32), np.array([4.0, 4.0]))
    assert out.pl_db[0, 2, 2] == pytest.approx(1.0)
    assert out.pl_db[0, 5, 5] == pytest.approx(1.0)
    assert out.pl_db[0, 1, 1] == pytest.approx(9.0)
    assert out.los[0, 2, 2]
    assert not out.los[0, 1, 1]
