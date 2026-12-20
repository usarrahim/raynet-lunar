"""Predictors used by the planner. Height may have any offset; the window minimum is removed."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from torch import nn

from raynet.models.prior import PriorModel
from raynet.models.wrapper import PathlossNet
from raynet.physics import BAND_HZ

SIZE = 256


@dataclass
class Prediction:
    """Pathloss in dB and a LoS mask. Both are (B, S, S)."""

    pl_db: np.ndarray
    los: np.ndarray


class Predictor(Protocol):
    """Something that maps a height window and a TX to a pathloss map."""

    name: str
    band: str
    size: int

    def predict(self, height, tx) -> Prediction:
        """Predict one window or a batch of windows."""


def prepare_inputs(height, tx, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Check the window, subtract its minimum, and return (B, 1, S, S) and (B, 2)."""
    maps = np.asarray(height, dtype=np.float32)
    sites = np.asarray(tx, dtype=np.float32)
    if maps.ndim == 2:
        maps = maps[None, ...]
    if sites.ndim == 1:
        sites = sites[None, ...]
    if maps.ndim != 3 or maps.shape[1] != size or maps.shape[2] != size:
        raise ValueError(f"height must be ({size}, {size}) or (B, {size}, {size})")
    if sites.ndim != 2 or sites.shape[1] != 2 or sites.shape[0] != maps.shape[0]:
        raise ValueError("tx must be (2,) or (B, 2) and match the batch")
    if not np.isfinite(maps).all() or not np.isfinite(sites).all():
        raise ValueError("height and tx must be finite")
    if np.any(sites[:, 0] < 0) or np.any(sites[:, 0] > size - 1):
        raise ValueError("tx is outside the window")
    if np.any(sites[:, 1] < 0) or np.any(sites[:, 1] > size - 1):
        raise ValueError("tx is outside the window")
    maps = maps - maps.min(axis=(1, 2), keepdims=True)
    height_t = torch.from_numpy(np.ascontiguousarray(maps[:, None]))
    tx_t = torch.from_numpy(np.ascontiguousarray(sites))
    return height_t, tx_t


class NetWithLos(nn.Module):
    """(height, tx) -> (pathloss dB, LoS). LoS comes from the network's own physics module."""

    def __init__(self, net: PathlossNet) -> None:
        """Keep the trained net."""
        super().__init__()
        self.net = net

    def set_export_mode(self, on: bool) -> None:
        """Turn on the ONNX-safe scan inside the trained net."""
        self.net.set_export_mode(on)

    def forward(self, height: torch.Tensor, tx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pathloss dB and LoS, each (B, 1, S, S)."""
        pl = self.net(height, tx)
        freq = self.net.freq_hz.to(device=height.device, dtype=torch.float32)
        freq = freq.expand(height.shape[0])
        device_type = height.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            feats = self.net.physics(height.float(), tx.float(), freq)
        return pl, feats[:, 1:2]


class PriorNet(nn.Module):
    """E1b prior with the same (pathloss, LoS) outputs, for any window size."""

    def __init__(self, band: str, coeffs: list[float], size: int) -> None:
        """Build the prior at this frequency and window size."""
        super().__init__()
        self.prior = PriorModel(coeffs=coeffs, size=size)
        self.register_buffer("freq_hz", torch.tensor([BAND_HZ[band]], dtype=torch.float32))
        self.band = band
        self.size = size

    def set_export_mode(self, on: bool) -> None:
        """Build the polar grids inside forward during ONNX export."""
        self.prior.physics.export_mode = on

    def forward(self, height: torch.Tensor, tx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pathloss dB and LoS."""
        freq = self.freq_hz.to(device=height.device, dtype=torch.float32).expand(height.shape[0])
        pl, feats = self.prior.forward_with_features(height.float(), tx.float(), freq)
        return pl, feats[:, 1:2]


class TorchPredictor:
    """Run a torch module in chunks."""

    def __init__(
        self,
        module: nn.Module,
        name: str,
        band: str,
        device: str,
        max_batch: int,
        size: int,
    ) -> None:
        """Move the module to `device`."""
        self.module = module.to(device).eval()
        self.name = name
        self.band = band
        self.device = device
        self.max_batch = max_batch
        self.size = size

    def predict(self, height, tx) -> Prediction:
        """Pathloss and LoS for every window in the batch."""
        maps, sites = prepare_inputs(height, tx, self.size)
        pl_parts = []
        los_parts = []
        for start in range(0, maps.shape[0], self.max_batch):
            stop = start + self.max_batch
            batch_h = maps[start:stop].to(self.device)
            batch_tx = sites[start:stop].to(self.device)
            with torch.no_grad():
                pl, los = self.module(batch_h, batch_tx)
            pl_parts.append(pl.detach().float().cpu().numpy()[:, 0])
            los_parts.append(los.detach().float().cpu().numpy()[:, 0] > 0.5)
        return Prediction(
            np.concatenate(pl_parts, axis=0).astype(np.float32),
            np.concatenate(los_parts, axis=0),
        )


def prior_predictor(
    band: str,
    coeffs_path: Path | str,
    device: str,
    size: int = SIZE,
) -> TorchPredictor:
    """E1b predictor. The name gains the window size when it is not 256."""
    payload = json.loads(Path(coeffs_path).read_text(encoding="utf-8"))
    coeffs = payload[band]["coeffs"]
    name = f"E1b_{band}" if size == SIZE else f"E1b_{band}_{size}"
    return TorchPredictor(PriorNet(band, coeffs, size), name, band, device, max_batch=4, size=size)


def run_predictor(run_dir: Path | str, device: str, max_batch: int = 8) -> TorchPredictor:
    """Load last.pt and wrap it so LoS comes from its physics module."""
    path = Path(run_dir) / "last.pt"
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    net = PathlossNet.from_config(payload["model_config"])
    net.load_state_dict(payload["model"])
    name = Path(run_dir).name
    return TorchPredictor(NetWithLos(net), name, net.band, device, max_batch, SIZE)


class OnnxPredictor:
    """ONNX Runtime, batch 1, window 256."""

    def __init__(self, path: Path | str, name: str, band: str) -> None:
        """Open the onnx file on CPU."""
        import onnxruntime as ort

        self.path = Path(path)
        self.session = ort.InferenceSession(str(self.path), providers=["CPUExecutionProvider"])
        self.name = name
        self.band = band
        self.size = SIZE

    def predict(self, height, tx) -> Prediction:
        """Run one window at a time and stack the maps."""
        maps, sites = prepare_inputs(height, tx, self.size)
        pl_parts = []
        los_parts = []
        for index in range(maps.shape[0]):
            feeds = {
                "height": maps[index : index + 1].numpy(),
                "tx": sites[index : index + 1].numpy(),
            }
            pl, los = self.session.run(None, feeds)
            pl_parts.append(pl[:, 0])
            los_parts.append(los[:, 0] > 0.5)
        return Prediction(
            np.concatenate(pl_parts, axis=0).astype(np.float32),
            np.concatenate(los_parts, axis=0),
        )


def _paste_origin(far: int, near: int, tx_row: float, tx_col: float) -> tuple[int, int]:
    """Top-left of the near window, kept inside the far map."""
    row = round(tx_row) - near // 2
    col = round(tx_col) - near // 2
    row = min(max(row, 0), far - near)
    col = min(max(col, 0), far - near)
    return row, col


class HybridPredictor:
    """Paste the 256 network into the big prior map. LoS in that patch comes from the network."""

    def __init__(self, near: Predictor, far: Predictor) -> None:
        """`near` is the 256 network. `far` is the large prior. They must share a band."""
        if near.band != far.band:
            raise ValueError("hybrid predictors must use the same band")
        self.near = near
        self.far = far
        self.name = f"hybrid_{near.name}"
        self.band = near.band
        self.size = far.size

    def predict(self, height, tx) -> Prediction:
        """Far map, with the near window pasted on top of the TX."""
        far = self.far.predict(height, tx)
        maps = np.asarray(height, dtype=np.float32)
        sites = np.asarray(tx, dtype=np.float32)
        if maps.ndim == 2:
            maps = maps[None, ...]
        if sites.ndim == 1:
            sites = sites[None, ...]
        pl = np.array(far.pl_db, copy=True)
        los = np.array(far.los, copy=True)
        near_size = self.near.size
        for index in range(maps.shape[0]):
            row, col = _paste_origin(self.far.size, near_size, sites[index, 0], sites[index, 1])
            crop = maps[index, row : row + near_size, col : col + near_size]
            local = sites[index] - np.array([row, col], dtype=np.float32)
            pasted = self.near.predict(crop, local)
            pl[index, row : row + near_size, col : col + near_size] = pasted.pl_db[0]
            los[index, row : row + near_size, col : col + near_size] = pasted.los[0]
        return Prediction(pl, los)
