"""Tests for raynet.engine: one interface, three backends (prior, PyTorch run, ONNX)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from raynet.engine import (
    HybridPredictor,
    NetWithLos,
    OnnxPredictor,
    PriorNet,
    TorchPredictor,
    export_onnx,
    prepare_inputs,
    prior_predictor,
    run_predictor,
)
from raynet.models.wrapper import PathlossNet, Ranges

COEFFS = [15.9, 1.03, 2.3, -18.3, -9.9]
RANGES = Ranges(0, 496, 43, 228)


def hills(n: int = 2, seed: int = 0) -> np.ndarray:
    """n smooth random terrains (n, 256, 256) in metres, with a large offset like real DEMs."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:256, 0:256]
    out = []
    for _ in range(n):
        hm = sum(rng.uniform(-20, 20) * np.exp(-((yy - rng.uniform(0, 256)) ** 2
                                                + (xx - rng.uniform(0, 256)) ** 2) / 600.0)
                 for _ in range(12))
        out.append(hm - 1800.0)  # real lunar heights can be negative and far from 0
    return np.stack(out).astype(np.float32)


TX = np.array([[60.0, 200.0], [128.0, 128.0]], dtype=np.float32)


def small_net(kind: str = "e3") -> PathlossNet:
    """Small network with a non-zero head, so it differs from the prior."""
    torch.manual_seed(0)
    model = PathlossNet(kind, "58", RANGES, COEFFS, width=8).eval()
    torch.nn.init.normal_(model.net.head.weight, std=1e-2)
    return model


def test_prepare_inputs_shapes_and_offset() -> None:
    """A single window becomes a batch of one, and heights start at 0."""
    h, t = prepare_inputs(hills(1)[0], TX[0])
    assert h.shape == (1, 1, 256, 256) and t.shape == (1, 2)
    assert h.min() == 0.0


@pytest.mark.parametrize(("height", "tx"), [
    (np.zeros((255, 256)), np.array([1.0, 1.0])),            # wrong window size
    (np.zeros((2, 256, 256)), np.array([1.0, 1.0])),         # one TX for two windows
    (np.full((256, 256), np.nan), np.array([1.0, 1.0])),     # NaN height
    (np.zeros((256, 256)), np.array([-1.0, 10.0])),          # TX outside the window
    (np.zeros((256, 256)), np.array([10.0, 256.0])),
])
def test_prepare_inputs_rejects_bad_input(height: np.ndarray, tx: np.ndarray) -> None:
    """Bad inputs fail early with a clear error, not deep inside the model."""
    with pytest.raises(ValueError):
        prepare_inputs(height, tx)


def test_prior_predictor_matches_prior_model() -> None:
    """The engine gives the same numbers as the prior module, and LoS is boolean."""
    pred = prior_predictor("58", COEFFS).predict(hills(), TX)
    h, t = prepare_inputs(hills(), TX)
    with torch.no_grad():
        ref_pl, ref_los = PriorNet("58", COEFFS)(torch.from_numpy(h), torch.from_numpy(t))
    assert pred.pl_db.shape == (2, 256, 256) and pred.pl_db.dtype == np.float32
    assert pred.los.dtype == bool
    np.testing.assert_allclose(pred.pl_db, ref_pl[:, 0].numpy(), atol=1e-4)
    np.testing.assert_array_equal(pred.los, ref_los[:, 0].numpy() > 0.5)
    assert pred.los[0, 60, 200] and pred.los[1, 128, 128]  # the TX pixel sees itself


def test_height_offset_does_not_change_the_result() -> None:
    """Only relative heights matter, so +1000 m everywhere gives the same map."""
    p = prior_predictor("58", COEFFS)
    a, b = p.predict(hills(), TX), p.predict(hills() + 1000.0, TX)
    np.testing.assert_allclose(a.pl_db, b.pl_db, atol=1e-4)
    assert (a.los == b.los).all()


def test_batching_does_not_change_the_result() -> None:
    """Chunks of one window give the same maps as one batch."""
    module = PriorNet("58", COEFFS)
    full = TorchPredictor(module, "p", "58", max_batch=16).predict(hills(), TX)
    chunked = TorchPredictor(module, "p", "58", max_batch=1).predict(hills(), TX)
    np.testing.assert_array_equal(full.pl_db, chunked.pl_db)


def test_run_predictor_loads_last_checkpoint(tmp_path: Path) -> None:
    """A run folder with last.pt gives the same maps as the network itself."""
    model = small_net()
    torch.save({"model": model.state_dict(), "model_config": model.config(), "epoch": 0},
               tmp_path / "last.pt")
    pred = run_predictor(tmp_path).predict(hills(), TX)
    h, t = prepare_inputs(hills(), TX)
    with torch.no_grad():
        ref = model(torch.from_numpy(h), torch.from_numpy(t))[:, 0].numpy()
    assert pred.pl_db.shape == (2, 256, 256)
    np.testing.assert_allclose(pred.pl_db, ref, atol=1e-4)
    assert np.abs(pred.pl_db - prior_predictor("58", COEFFS).predict(hills(), TX).pl_db).max() > 0.01


@pytest.mark.parametrize("which", ["prior", "e3"])
def test_onnx_matches_torch(tmp_path: Path, which: str) -> None:
    """Exported file (one file, no .data) gives the same maps as PyTorch: PL within 0.01 dB."""
    module = PriorNet("58", COEFFS) if which == "prior" else NetWithLos(small_net())
    torch_pred = TorchPredictor(module, which, "58").predict(hills(), TX)
    path = export_onnx(module, tmp_path / f"{which}.onnx")
    assert not list(tmp_path.glob("*.data"))
    onnx_pred = OnnxPredictor(path, which, "58").predict(hills(), TX)
    assert np.abs(onnx_pred.pl_db - torch_pred.pl_db).max() <= 0.01
    assert (onnx_pred.los == torch_pred.los).mean() >= 0.999  # LoS is a threshold: allow edge pixels


def big_hills(size: int = 512) -> np.ndarray:
    """One smooth terrain on a bigger window."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:size, 0:size]
    hm = sum(rng.uniform(-20, 20) * np.exp(-((yy - rng.uniform(0, size)) ** 2
                                            + (xx - rng.uniform(0, size)) ** 2) / 2000.0)
             for _ in range(20))
    return hm.astype(np.float32)[None]


def test_big_prior_agrees_with_256_prior_in_the_middle() -> None:
    """The prior on a 512 window gives (almost) the same map in its central 256 part."""
    h512, tx512 = big_hills(), np.array([[256.0, 256.0]], np.float32)
    big = prior_predictor("58", COEFFS, size=512).predict(h512, tx512)
    small = prior_predictor("58", COEFFS).predict(h512[:, 128:384, 128:384], tx512 - 128)
    diff = np.abs(big.pl_db[0, 128:384, 128:384] - small.pl_db[0])
    assert big.pl_db.shape == (1, 512, 512)
    assert np.median(diff) < 0.05 and (big.los[0, 128:384, 128:384] == small.los[0]).mean() > 0.99


def test_hybrid_pastes_the_network_window() -> None:
    """Inside the 256 window around the TX: network values; outside: far prior values."""
    near = TorchPredictor(NetWithLos(small_net()), "e3", "58")
    far = prior_predictor("58", COEFFS, size=512)
    hyb = HybridPredictor(near, far)
    tx = np.array([[100.0, 450.0]], np.float32)
    out = hyb.predict(big_hills(), tx)
    r0, c0 = hyb.near_origin((100.0, 450.0))
    assert (r0, c0) == (0, 256)  # shifted inside the big window
    ref_near = near.predict(big_hills()[:, r0 : r0 + 256, c0 : c0 + 256], tx - [[r0, c0]])
    ref_far = far.predict(big_hills(), tx)
    np.testing.assert_allclose(out.pl_db[0, r0 : r0 + 256, c0 : c0 + 256], ref_near.pl_db[0],
                               atol=1e-4)
    np.testing.assert_array_equal(out.pl_db[0, 300:, :200], ref_far.pl_db[0, 300:, :200])
    with pytest.raises(ValueError):
        HybridPredictor(far, near)
