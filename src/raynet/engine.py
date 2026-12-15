"""Prediction engine: one interface for every model (docs/10_PRODUCT_PLAN.md §4).

The planner only talks to a `Predictor`. It does not know if the maps come from the physics
prior, a trained PyTorch run or an ONNX file. All three take the same inputs and give the same
outputs:
  in:  height (B, S, S) metres (any offset: the window minimum is removed here),
       tx (B, 2) as (row, col) in pixels
  out: Prediction(pl_db (B, S, S) float32 dB, los (B, S, S) bool)
S is the predictor's `size`: 256 for the networks (their training window). The physics prior
also works on bigger windows, and `HybridPredictor` puts a 256 network window inside a big
prior window (docs/10_PRODUCT_PLAN.md §5).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from torch import nn

from raynet.models.prior import PriorModel, load_e1b_coeffs
from raynet.models.wrapper import PathlossNet
from raynet.physics import BAND_HZ
from raynet.terrain import window_origin

SIZE = 256  # the models are trained on 256 x 256 windows at 1 m per pixel
DEFAULT_COEFFS = Path("results/e1b_coeffs.json")
ONNX_INPUTS = ("height", "tx")
ONNX_OUTPUTS = ("pathloss_db", "los")


@dataclass(frozen=True)
class Prediction:
    """Model output for a batch of windows."""

    pl_db: np.ndarray  # (B, H, W) float32, pathloss in dB
    los: np.ndarray  # (B, H, W) bool, geometric line of sight from the TX


class Predictor(Protocol):
    """Anything that turns (height, tx) into a Prediction for one band."""

    name: str
    band: str
    size: int  # window side in pixels (1 m each)

    def predict(self, height: np.ndarray, tx: np.ndarray) -> Prediction:
        """Pathloss and LoS for a batch (or a single window)."""
        ...


def prepare_inputs(height: np.ndarray, tx: np.ndarray,
                   size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Check shapes and values; return (B, 1, S, S) heights above the window minimum, (B, 2) tx."""
    h = np.asarray(height, dtype=np.float32)
    t = np.asarray(tx, dtype=np.float32)
    if h.ndim == 2:
        h = h[None]
    if t.ndim == 1:
        t = t[None]
    if h.ndim != 3 or h.shape[1:] != (size, size):
        raise ValueError(f"height must be ({size}, {size}) or (B, {size}, {size}), got {h.shape}")
    if t.shape != (h.shape[0], 2):
        raise ValueError(f"tx must be (2,) or (B, 2) with B = {h.shape[0]}, got {t.shape}")
    if not np.isfinite(h).all():
        raise ValueError("height has NaN or inf values")
    if (t < 0).any() or (t > size - 1).any():
        raise ValueError(f"tx must be inside the window [0, {size - 1}], got {t.tolist()}")
    h = h - h.min(axis=(1, 2), keepdims=True)
    return h[:, None], t


class PriorNet(nn.Module):
    """(height, tx) -> (E1b pathloss dB, LoS) for one band."""

    def __init__(self, band: str, coeffs: list[float], size: int = SIZE) -> None:
        """Calibrated physics prior with its frequency fixed, on a size x size window."""
        super().__init__()
        n_theta = max(720, round(720 * size / SIZE))  # keep the ray spacing at the far edge
        self.prior = PriorModel(coeffs, n_theta=n_theta, size=size)
        self.register_buffer("freq_hz", torch.tensor([BAND_HZ[band]]))

    def forward(self, height: torch.Tensor, tx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pathloss (B, 1, H, W) and LoS (B, 1, H, W)."""
        pl, feats = self.prior.forward_with_features(height, tx, self.freq_hz.expand(height.shape[0]))
        return pl, feats[:, 1:2]


class NetWithLos(nn.Module):
    """(height, tx) -> (network pathloss dB, LoS) for a trained PathlossNet."""

    def __init__(self, net: PathlossNet) -> None:
        """Wrap a trained network; LoS comes from its own physics module."""
        super().__init__()
        self.net = net

    def forward(self, height: torch.Tensor, tx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pathloss (B, 1, H, W) and LoS (B, 1, H, W)."""
        freq = self.net.freq_hz.expand(height.shape[0])
        los = self.net.physics(height.float(), tx.float(), freq)[:, 1:2]
        return self.net(height, tx), los


class TorchPredictor:
    """Predictor for a PyTorch module with forward(height, tx) -> (pl_db, los)."""

    def __init__(self, module: nn.Module, name: str, band: str, device: str = "cpu",
                 max_batch: int = 16, size: int = SIZE) -> None:
        """Move the module to the device in eval mode; `max_batch` limits memory use."""
        self.module = module.to(device).eval()
        self.name, self.band, self.device, self.max_batch = name, band, device, max_batch
        self.size = size

    @torch.no_grad()
    def predict(self, height: np.ndarray, tx: np.ndarray) -> Prediction:
        """Run in chunks of at most `max_batch` windows."""
        h, t = prepare_inputs(height, tx, self.size)
        pls, loss = [], []
        for i in range(0, h.shape[0], self.max_batch):
            hb = torch.from_numpy(h[i : i + self.max_batch]).to(self.device)
            tb = torch.from_numpy(t[i : i + self.max_batch]).to(self.device)
            pl, los = self.module(hb, tb)
            pls.append(pl[:, 0].float().cpu().numpy())
            loss.append(los[:, 0].cpu().numpy() > 0.5)
        return Prediction(np.concatenate(pls), np.concatenate(loss))


class OnnxPredictor:
    """Predictor for a one-file ONNX model made by `export_onnx` (the website uses the same file)."""

    def __init__(self, path: Path | str, name: str, band: str) -> None:
        """Open an ONNX Runtime session on the CPU."""
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.name, self.band, self.size = name, band, SIZE

    def predict(self, height: np.ndarray, tx: np.ndarray) -> Prediction:
        """The exported graph has batch size 1, so windows run one by one."""
        h, t = prepare_inputs(height, tx)
        pls, loss = [], []
        for i in range(h.shape[0]):
            pl, los = self.session.run(list(ONNX_OUTPUTS), {"height": h[i : i + 1], "tx": t[i : i + 1]})
            pls.append(pl[0, 0])
            loss.append(los[0, 0] > 0.5)
        return Prediction(np.stack(pls).astype(np.float32), np.stack(loss))


class HybridPredictor:
    """Big window from a far predictor (the prior) with a 256 network window around the TX."""

    def __init__(self, near: Predictor, far: Predictor) -> None:
        """`near` must use the 256 window; `far` sets the size of the whole window."""
        if near.size != SIZE or far.size < SIZE or near.band != far.band:
            raise ValueError("near must be a 256 predictor, far at least 256, same band")
        self.near, self.far = near, far
        self.name, self.band, self.size = f"{near.name}+{far.name}", near.band, far.size

    def near_origin(self, tx: tuple[float, float]) -> tuple[int, int]:
        """Top-left of the network window inside the big window for a TX."""
        return window_origin((self.size, self.size), tx, SIZE)

    def predict(self, height: np.ndarray, tx: np.ndarray) -> Prediction:
        """Far maps everywhere, then the network maps pasted into their 256 windows."""
        h, t = prepare_inputs(height, tx, self.size)
        far = self.far.predict(h[:, 0], t)
        origins = [self.near_origin((float(r), float(c))) for r, c in t]
        crops = np.stack([h[i, 0, r0 : r0 + SIZE, c0 : c0 + SIZE]
                          for i, (r0, c0) in enumerate(origins)])
        near_tx = np.array([[t[i, 0] - r0, t[i, 1] - c0] for i, (r0, c0) in enumerate(origins)],
                           dtype=np.float32)
        near = self.near.predict(crops, near_tx)
        pl, los = far.pl_db.copy(), far.los.copy()
        for i, (r0, c0) in enumerate(origins):
            pl[i, r0 : r0 + SIZE, c0 : c0 + SIZE] = near.pl_db[i]
            los[i, r0 : r0 + SIZE, c0 : c0 + SIZE] = near.los[i]
        return Prediction(pl, los)


def prior_predictor(band: str, coeffs: list[float] | Path | str = DEFAULT_COEFFS,
                    device: str = "cpu", size: int = SIZE) -> TorchPredictor:
    """E1b prior for one band; coeffs is a list of 5 numbers or the e1b_coeffs.json path."""
    values = coeffs if isinstance(coeffs, list) else load_e1b_coeffs(coeffs)[band]
    max_batch = max(1, 16 * SIZE**2 // size**2)  # same memory per chunk for big windows
    name = f"E1b_{band}" if size == SIZE else f"E1b_{band}_{size}"
    return TorchPredictor(PriorNet(band, values, size), name, band, device, max_batch, size)


def load_run(run_dir: Path | str, device: str = "cpu") -> PathlossNet:
    """Trained network from runs/<name>/last.pt (always the LAST checkpoint)."""
    ck = torch.load(Path(run_dir) / "last.pt", map_location=device, weights_only=False)
    model = PathlossNet.from_config(ck["model_config"])
    model.load_state_dict(ck["model"])
    return model.eval()


def run_predictor(run_dir: Path | str, device: str = "cpu") -> TorchPredictor:
    """Predictor for a trained run; the band is read from the checkpoint."""
    model = load_run(run_dir, device)
    return TorchPredictor(NetWithLos(model), Path(run_dir).name, model.band, device)


def export_onnx(module: nn.Module, path: Path | str) -> Path:
    """Export (height, tx) -> (pathloss_db, los) to ONE ONNX file (dynamo, opset 18, batch 1)."""
    module = module.cpu().eval()
    for m in module.modules():
        if isinstance(m, PathlossNet):
            m.set_export_mode(True)  # ONNX-safe scan instead of cummax
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h = torch.zeros(1, 1, SIZE, SIZE)
    tx = torch.tensor([[SIZE / 2, SIZE / 2]])
    torch.onnx.export(module, (h, tx), str(path), dynamo=True, opset_version=18,
                      input_names=list(ONNX_INPUTS), output_names=list(ONNX_OUTPUTS),
                      external_data=False)
    return path
