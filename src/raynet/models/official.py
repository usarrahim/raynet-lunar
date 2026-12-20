"""Load the official RadioWNet without copying its source into this repo.

The class lives in the clone at RadioUNet/modules.py. That file imports torchvision
and does not use it, so a missing torchvision is replaced with an empty module.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import torch
from torch import nn

from raynet.index import find_data_root


def _stub_torchvision() -> None:
    """Let RadioUNet/modules.py import torchvision when the package is absent."""
    if "torchvision" in sys.modules:
        return
    try:
        import torchvision  # noqa: F401
    except ImportError:
        stub = types.ModuleType("torchvision")
        models = types.ModuleType("torchvision.models")
        stub.models = models
        sys.modules["torchvision"] = stub
        sys.modules["torchvision.models"] = models


def _radio_wnet_class(repo: Path):
    """Import RadioWNet from the clone. The name matches modules.py."""
    _stub_torchvision()
    path = Path(repo) / "RadioUNet" / "modules.py"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    spec = importlib.util.spec_from_file_location("official_radiounet_modules", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RadioWNet


def _one_hot(height: torch.Tensor, tx: torch.Tensor) -> torch.Tensor:
    """Transmitter pixel as a 0/1 map, shape (B, 1, H, W)."""
    _, _, size, _ = height.shape
    rows = torch.arange(size, device=height.device, dtype=height.dtype).view(1, 1, size, 1)
    cols = torch.arange(size, device=height.device, dtype=height.dtype).view(1, 1, 1, size)
    row_hit = (rows - tx[:, 0].view(-1, 1, 1, 1)).abs() < 0.5
    col_hit = (cols - tx[:, 1].view(-1, 1, 1, 1)).abs() < 0.5
    return (row_hit & col_hit).to(dtype=height.dtype)


class OfficialModel(nn.Module):
    """RadioWNet wrapped so forward(height, tx) returns pathloss in dB.

    Height is metres. The network sees a clipped height and a TX one-hot.
    firstU uses output 0. secondU uses output 1. dB uses the global pathloss range.
    """

    def __init__(
        self,
        net: nn.Module,
        phase: str,
        hm_min: float,
        hm_max: float,
        pl_min: float,
        pl_max: float,
    ) -> None:
        """Keep the official net and the ranges from metadata.json."""
        super().__init__()
        self.net = net
        self.phase = phase
        self.out_idx = 0 if phase == "firstU" else 1
        self.hm_min = float(hm_min)
        self.hm_max = float(hm_max)
        self.pl_min = float(pl_min)
        self.pl_max = float(pl_max)

    def forward(self, height: torch.Tensor, tx: torch.Tensor) -> torch.Tensor:
        """Pathloss dB, shape (B, 1, H, W)."""
        span = self.hm_max - self.hm_min
        scaled = ((height.float() - self.hm_min) / span).clamp(0.0, 1.0)
        inputs = torch.cat([scaled, _one_hot(scaled, tx.float())], dim=1)
        pred = self.net(inputs)[self.out_idx]
        return pred.float() * (self.pl_max - self.pl_min) + self.pl_min


def load_official(
    ckpt: Path | str,
    official_repo: Path | str,
    data_root: Path | str,
    device: str,
) -> OfficialModel:
    """Build RadioWNet(inputs=2, phase=args['phase']) and load ck['model']."""
    try:
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(ckpt, map_location="cpu")
    phase = str(payload.get("args", {}).get("phase", "firstU"))
    radio = _radio_wnet_class(Path(official_repo))
    net = radio(inputs=2, phase=phase)
    net.load_state_dict(payload["model"])
    root = find_data_root(data_root)
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    hm_min, hm_max = meta["heightmap_range_m"]
    pl_min, pl_max = meta["pathloss_range_db"]
    model = OfficialModel(net, phase, hm_min, hm_max, pl_min, pl_max)
    return model.to(device)
