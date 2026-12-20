"""E1 and E1b pathloss priors. E1 is FSPL + J. E1b is a linear mix of five terms."""

from __future__ import annotations

import math

import torch
from torch import nn

from raynet.physics import PhysicsFeatures

E1B_TERMS = ("const", "fspl_db", "j_db", "los", "shadow_deg")


def e1b_design(feats: torch.Tensor) -> torch.Tensor:
    """Design matrix columns (B, 5, H, W) from PhysicsFeatures output (B, 6, H, W)."""
    fspl, los, shadow, _, j = (feats[:, k : k + 1] for k in range(5))
    return torch.cat([torch.ones_like(fspl), fspl, j, los, shadow * (180.0 / math.pi)], dim=1)


class PriorModel(nn.Module):
    """Physics prior. No coefficients means E1. Five coefficients means E1b."""

    def __init__(
        self,
        coeffs: list[float] | torch.Tensor | None = None,
        n_theta: int = 720,
        size: int = 256,
    ) -> None:
        """Build the physics grid. A size other than 256 uses a longer maximum radius."""
        super().__init__()
        if size == 256:
            self.physics = PhysicsFeatures(size=size, n_theta=n_theta)
        else:
            r_max = math.ceil(size * math.sqrt(2)) + 1
            self.physics = PhysicsFeatures(size=size, n_theta=n_theta, r_max=float(r_max))
        self.is_e1 = coeffs is None
        if coeffs is None:
            buf = torch.zeros(1, 5, 1, 1)
        else:
            buf = torch.as_tensor(coeffs, dtype=torch.float32).reshape(1, 5, 1, 1)
        self.register_buffer("coeffs", buf)

    def forward_with_features(
        self,
        height: torch.Tensor,
        tx: torch.Tensor,
        freq_hz: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pathloss dB (B, 1, S, S) and the six physics feature maps."""
        feats = self.physics(height, tx, freq_hz)
        if self.is_e1:
            pl = feats[:, 5:6]
        else:
            pl = (e1b_design(feats) * self.coeffs).sum(dim=1, keepdim=True)
        return pl, feats

    def forward(
        self,
        height: torch.Tensor,
        tx: torch.Tensor,
        freq_hz: torch.Tensor,
    ) -> torch.Tensor:
        """Pathloss in dB, shape (B, 1, S, S)."""
        pl, _ = self.forward_with_features(height, tx, freq_hz)
        return pl
