"""Pathloss networks. Normalization of height and pathloss happens only here."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from raynet.models.prior import e1b_design
from raynet.models.raynet import PolarBranch
from raynet.models.unet import SmallUNet
from raynet.physics import BAND_HZ, GEOMETRY, PhysicsFeatures

CHANNELS = ("height", "tx_onehot", "log_distance", "fspl", "los", "shadow", "nu", "j", "prior")
LOG10_RMAX = math.log10(363.0)
KINDS = ("e2", "e3", "e4", "e5a")
RESIDUAL_KINDS = ("e3", "e4", "e5a")
POLAR_KINDS = ("e4", "e5a")
POLAR_DEFAULT = {"n_theta": 360, "n_r": 256, "channels": 32}


@dataclass
class Ranges:
    """Min and max used to scale height (metres) and pathloss (dB)."""

    hm_min: float
    hm_max: float
    pl_min: float
    pl_max: float

    @classmethod
    def from_metadata(cls, root: Path | str, band: str) -> Ranges:
        """heightmap_range_m and pathloss_range_db_per_band[band] from metadata.json."""
        meta_path = Path(root) / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        hm_min, hm_max = meta["heightmap_range_m"]
        pl_min, pl_max = meta["pathloss_range_db_per_band"][band]
        return cls(float(hm_min), float(hm_max), float(pl_min), float(pl_max))


class PathlossNet(nn.Module):
    """E2 direct U-Net, E3 residual, E4 RayNet, or E5a RayNet without the scan."""

    def __init__(
        self,
        kind: str,
        band: str,
        ranges: Ranges,
        e1b_coeffs: list[float] | torch.Tensor,
        width: int = 24,
        polar: dict | None = None,
        geometry: bool = False,
    ) -> None:
        """Build the physics grid, the optional polar branch, and the U-Net.

        `geometry` adds the 4 maps of PhysicsFeatures.geometry to the U-Net input.
        """
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        if band not in BAND_HZ:
            raise ValueError(f"band must be one of {tuple(BAND_HZ)}, got {band!r}")
        self.kind = kind
        self.band = band
        self.ranges = ranges
        self.width = width
        self.geometry = geometry
        polar_cfg = dict(POLAR_DEFAULT)
        if polar:
            polar_cfg.update(polar)
        self.polar_cfg = polar_cfg if kind in POLAR_KINDS else None
        self.physics = PhysicsFeatures()
        if kind in POLAR_KINDS:
            self.polar = PolarBranch(**polar_cfg, use_scan=(kind == "e4"))
            extra = self.polar.out_channels
        else:
            self.polar = None
            extra = 0
        if geometry:
            extra += len(GEOMETRY)
        self.net = SmallUNet(9 + extra, width, zero_head=(kind in RESIDUAL_KINDS))
        self.register_buffer("freq_hz", torch.tensor([BAND_HZ[band]], dtype=torch.float32))
        coeffs = torch.as_tensor(e1b_coeffs, dtype=torch.float32).reshape(1, 5, 1, 1)
        self.register_buffer("coeffs", coeffs)

    def norm_pl(self, pl: torch.Tensor) -> torch.Tensor:
        """Map pathloss dB into the unit range of this band."""
        span = self.ranges.pl_max - self.ranges.pl_min
        return (pl - self.ranges.pl_min) / span

    def denorm_pl(self, y: torch.Tensor) -> torch.Tensor:
        """Map a unit-range prediction back to pathloss dB."""
        span = self.ranges.pl_max - self.ranges.pl_min
        return y * span + self.ranges.pl_min

    def config(self) -> dict:
        """Everything needed to rebuild this module, without the learned weights."""
        payload = {
            "kind": self.kind,
            "band": self.band,
            "ranges": {
                "hm_min": self.ranges.hm_min,
                "hm_max": self.ranges.hm_max,
                "pl_min": self.ranges.pl_min,
                "pl_max": self.ranges.pl_max,
            },
            "e1b_coeffs": [float(v) for v in self.coeffs.detach().cpu().reshape(-1)],
            "width": self.width,
        }
        if self.polar_cfg is not None:
            payload["polar"] = dict(self.polar_cfg)
        if self.geometry:
            payload["geometry"] = True
        return payload

    @classmethod
    def from_config(cls, cfg: dict) -> PathlossNet:
        """Rebuild a module from `config()`. Weights are not loaded here."""
        raw = cfg["ranges"]
        ranges = Ranges(raw["hm_min"], raw["hm_max"], raw["pl_min"], raw["pl_max"])
        return cls(
            cfg["kind"],
            cfg["band"],
            ranges,
            cfg["e1b_coeffs"],
            width=cfg.get("width", 24),
            polar=cfg.get("polar"),
            geometry=cfg.get("geometry", False),
        )

    def set_export_mode(self, on: bool) -> None:
        """ONNX-safe scan, and grids built inside forward so they are not file constants."""
        self.physics.export_mode = on
        if self.polar is not None:
            self.polar.set_export_mode(on)

    def inputs(self, height: torch.Tensor, tx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Nine Cartesian channels and the E1b prior in dB, both float32."""
        height = height.float()
        tx = tx.float()
        freq = self.freq_hz.to(device=height.device, dtype=torch.float32).expand(height.shape[0])
        feats = self.physics(height, tx, freq, geometry=self.geometry)
        fspl = feats[:, 0:1]
        los = feats[:, 1:2]
        shadow = feats[:, 2:3]
        nu = feats[:, 3:4]
        j = feats[:, 4:5]
        prior = (e1b_design(feats) * self.coeffs).sum(dim=1, keepdim=True)
        span = self.ranges.hm_max - self.ranges.hm_min
        scaled_h = (height - self.ranges.hm_min) / span
        one_hot = _tx_one_hot(height, tx)
        log_d = (fspl - 20.0 * torch.log10(freq.view(-1, 1, 1, 1)) + 147.55) / 20.0
        log_dist = log_d / LOG10_RMAX
        shadow_n = torch.clamp(shadow * (180.0 / math.pi) / 10.0, 0.0, 3.0)
        nu_n = torch.clamp(nu, -5.0, 5.0) / 5.0
        x = torch.cat(
            [
                scaled_h,
                one_hot,
                log_dist,
                self.norm_pl(fspl),
                los,
                shadow_n,
                nu_n,
                j / 40.0,
                self.norm_pl(prior),
            ],
            dim=1,
        )
        if self.geometry:
            x = torch.cat([x, feats[:, 6:]], dim=1)
        return x, prior

    def forward_norm(self, height: torch.Tensor, tx: torch.Tensor) -> torch.Tensor:
        """Unit-range pathloss. Residual kinds add the normalized E1b prior."""
        return self._forward(height, tx)[0]

    def _forward(self, height: torch.Tensor, tx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Unit-range pathloss and the LoS channel, from one physics pass."""
        device_type = height.device.type
        with torch.autocast(device_type=device_type, enabled=False):
            x, prior = self.inputs(height, tx)
        index = CHANNELS.index("los")
        los = x[:, index : index + 1]
        if self.polar is not None:
            freq = self.freq_hz.to(device=height.device).expand(height.shape[0])
            x = torch.cat([x, self.polar(height, tx, freq)], dim=1)
        out = self.net(x).float()
        if self.kind in RESIDUAL_KINDS:
            return self.norm_pl(prior).float() + out, los
        return out, los

    def forward_with_los(
        self, height: torch.Tensor, tx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pathloss in dB and LoS (0 or 1), each (B, 1, H, W)."""
        out, los = self._forward(height, tx)
        return self.denorm_pl(out), los

    def forward(self, height: torch.Tensor, tx: torch.Tensor) -> torch.Tensor:
        """Pathloss in dB, shape (B, 1, H, W)."""
        return self.denorm_pl(self.forward_norm(height, tx))


def _tx_one_hot(height: torch.Tensor, tx: torch.Tensor) -> torch.Tensor:
    """1 on the transmitter pixel, 0 elsewhere. Shape (B, 1, H, W)."""
    _, _, size, _ = height.shape
    rows = torch.arange(size, device=height.device, dtype=height.dtype).view(1, 1, size, 1)
    cols = torch.arange(size, device=height.device, dtype=height.dtype).view(1, 1, 1, size)
    row_hit = rows == torch.round(tx[:, 0]).view(-1, 1, 1, 1)
    col_hit = cols == torch.round(tx[:, 1]).view(-1, 1, 1, 1)
    return (row_hit & col_hit).to(dtype=height.dtype)
