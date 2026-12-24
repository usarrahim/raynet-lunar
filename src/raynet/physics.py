"""Physics features: free-space loss, knife-edge term, polar view, horizon scan.

Conventions: (row, col) = (y, x); pixel centres at integer coordinates; metres, Hz, dB.
Everything here is ONNX-exportable: no torch.cummax and no value-dependent Python branches.
Note: the dataset ray tracer has diffraction DISABLED, so the knife-edge term J is a
"how deep in shadow" feature, not the true loss.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import map_coordinates
from torch import nn

C_M_S = 299_792_458.0
TX_H_M, RX_H_M = 3.0, 1.0
NEG = -1.0e4
BAND_HZ = {"415": 415.0e6, "58": 5.775e9}
FEATURES = ("fspl_db", "los", "shadow_rad", "nu", "j_db", "prior_db")
GEOMETRY = ("clearance", "rel_height", "grazing", "log_grazing")


def fspl_db(d_m: torch.Tensor, f_hz: torch.Tensor) -> torch.Tensor:
    """Free-space pathloss in dB; distance clamped to at least 1 m."""
    return 20 * torch.log10(torch.clamp(d_m, min=1.0)) + 20 * torch.log10(f_hz) - 147.55


def knife_edge_db(nu: torch.Tensor) -> torch.Tensor:
    """Single knife-edge loss J(nu) in dB (ITU-R P.526 approximation); 0 for nu <= -0.78."""
    j = 6.9 + 20 * torch.log10(torch.sqrt((nu - 0.1) ** 2 + 1) + nu - 0.1)
    return torch.where(nu > -0.78, j, torch.zeros_like(nu))


def fresnel_nu(
    h_m: torch.Tensor,
    d1_m: torch.Tensor,
    d2_m: torch.Tensor,
    lam_m: torch.Tensor,
) -> torch.Tensor:
    """Fresnel-Kirchhoff parameter nu = h * sqrt(2 (d1 + d2) / (lambda d1 d2))."""
    return h_m * torch.sqrt(2 * (d1_m + d2_m) / (lam_m * d1_m * d2_m))


def scan_max_exclusive(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exclusive running max along the last dim and its index (float); ONNX-safe.

    m[..., k] = max(a[..., :k]) (NEG for k = 0). Hillis-Steele scan: log2(R) "shift and
    compare" steps. The loop length depends only on the shape, so it unrolls in ONNX.
    """
    r = a.shape[-1]
    idx = torch.arange(r, device=a.device, dtype=torch.float32).expand_as(a)
    m = torch.cat([torch.full_like(a[..., :1], NEG), a[..., :-1]], dim=-1)
    i = torch.cat([torch.zeros_like(idx[..., :1]), idx[..., :-1]], dim=-1)
    s = 1
    while s < r:
        m_sh = torch.cat([torch.full_like(m[..., :s], NEG), m[..., :-s]], dim=-1)
        i_sh = torch.cat([torch.zeros_like(i[..., :s]), i[..., :-s]], dim=-1)
        take = m_sh > m
        m = torch.where(take, m_sh, m)
        i = torch.where(take, i_sh, i)
        s *= 2
    return m, i


def scan_max_inclusive(a: torch.Tensor) -> torch.Tensor:
    """Inclusive running max along the last dim (= torch.cummax values), ONNX-safe."""
    return torch.maximum(scan_max_exclusive(a)[0], a)


class PhysicsFeatures(nn.Module):
    """Physics features of square tiles on a TX-centred polar grid (T rays, R radii).

    forward(height (B,1,S,S) m, tx (B,2) (row, col), freq_hz (B,)) -> (B, 6, S, S) with the
    channels in FEATURES: FSPL dB, LoS 0/1, shadow (rad), nu, J dB, prior = FSPL + J dB.
    """

    def __init__(
        self,
        size: int = 256,
        n_theta: int = 720,
        dr: float = 1.0,
        r_max: float = 363.0,
        n_r: int | None = None,
    ) -> None:
        """Build the fixed polar and Cartesian grids (buffers, not saved in checkpoints).

        Give `n_r` to fix the number of radii exactly (then dr = r_max / n_r).
        """
        super().__init__()
        if n_r is not None:
            dr = r_max / n_r
        self.size, self.n_theta, self.dr = size, n_theta, dr
        self.n_r = n_r if n_r is not None else math.ceil(r_max / dr)
        self.export_mode = False
        th = 2 * math.pi * torch.arange(n_theta, dtype=torch.float32) / n_theta
        ii, jj = torch.meshgrid(
            torch.arange(size, dtype=torch.float32),
            torch.arange(size, dtype=torch.float32),
            indexing="ij",
        )
        grids = {
            "r": (torch.arange(self.n_r, dtype=torch.float32) + 1) * dr,
            "cos": torch.cos(th),
            "sin": torch.sin(th),
            "ii": ii.contiguous(),
            "jj": jj.contiguous(),
        }
        for name, value in grids.items():
            self.register_buffer(name, value, persistent=False)

    def _grids(self, device: torch.device) -> tuple[torch.Tensor, ...]:
        """Radius, cos, sin, row index, column index.

        Training reuses the buffers. Export rebuilds them with arange so the ONNX
        file stores the recipe, not a copy of every grid.
        """
        if not self.export_mode:
            return self.r, self.cos, self.sin, self.ii, self.jj
        dtype = torch.float32
        step = torch.arange(self.n_theta, device=device, dtype=dtype)
        theta = 2 * math.pi * step / self.n_theta
        radius = (torch.arange(self.n_r, device=device, dtype=dtype) + 1) * self.dr
        axis = torch.arange(self.size, device=device, dtype=dtype)
        rows = axis.view(-1, 1).expand(self.size, self.size)
        cols = axis.view(1, -1).expand(self.size, self.size)
        return radius, torch.cos(theta), torch.sin(theta), rows, cols

    def tx_height(self, height: torch.Tensor, tx: torch.Tensor) -> torch.Tensor:
        """TX antenna height z_tx in the heightmap frame, shape (B, 1, 1).

        `tx` is (B, 2) or (B, 3). A third column is the true z_tx in metres. Without it the
        antenna is the nominal 3 m above the terrain, as in the first round of runs.
        """
        b, s = height.shape[0], self.size
        if tx.shape[1] == 3:
            return tx[:, 2].view(b, 1, 1)
        g = torch.stack([tx[:, 1] / (s - 1) * 2 - 1, tx[:, 0] / (s - 1) * 2 - 1], dim=-1)
        z = F.grid_sample(height, g.view(b, 1, 1, 2), mode="bilinear", align_corners=True)
        return z.view(b, 1, 1) + TX_H_M

    def polar_points(self, tx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pixel coordinates (y, x), each (B, T, R), of the polar sample points around the TX."""
        b = tx.shape[0]
        radius, cos, sin, _rows, _cols = self._grids(tx.device)
        tr, tc = tx[:, 0].view(b, 1, 1), tx[:, 1].view(b, 1, 1)
        yy = tr + sin.view(1, -1, 1) * radius.view(1, 1, -1)
        xx = tc + cos.view(1, -1, 1) * radius.view(1, 1, -1)
        return yy, xx

    def to_polar(self, image: torch.Tensor, tx: torch.Tensor) -> torch.Tensor:
        """Sample Cartesian maps (B, C, S, S) on the TX-centred polar grid -> (B, C, T, R)."""
        s = self.size
        yy, xx = self.polar_points(tx)
        grid = torch.stack([xx / (s - 1) * 2 - 1, yy / (s - 1) * 2 - 1], dim=-1)  # (x, y)!
        return F.grid_sample(
            image,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )

    def polar(
        self,
        height: torch.Tensor,
        tx: torch.Tensor,
        freq_hz: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Polar maps (B, T, R): terrain, angles, horizon, LoS, shadow, nu, inside-tile mask."""
        b, s = height.shape[0], self.size
        yy, xx = self.polar_points(tx)
        hs = self.to_polar(height, tx)[:, 0]
        inside = ((xx >= 0) & (xx <= s - 1) & (yy >= 0) & (yy <= s - 1)).float()
        z_tx = self.tx_height(height, tx)
        radius, _cos, _sin, _rows, _cols = self._grids(height.device)
        r = radius.view(1, 1, -1).expand_as(hs)
        alpha = torch.atan2(hs - z_tx, r)
        horizon, idx = scan_max_exclusive(alpha)
        z_rx = hs + RX_H_M
        beta = torch.atan2(z_rx - z_tx, r)
        los = (beta >= horizon).float()
        shadow = torch.clamp(horizon - beta, min=0.0)
        r_edge = (idx + 1.0) * self.dr
        d1 = torch.clamp(r_edge, min=1.0)
        d2 = torch.clamp(r - r_edge, min=1.0)
        h_edge = torch.gather(hs, 2, idx.long())
        z_line = z_tx + (z_rx - z_tx) * (r_edge / r)
        lam = (C_M_S / freq_hz).view(b, 1, 1)
        nu = fresnel_nu(h_edge - z_line, d1, d2, lam)
        nu = torch.where(horizon < -1.0, torch.full_like(nu, -10.0), nu)  # k = 0: no edge
        return {
            "height": hs,
            "alpha": alpha,
            "horizon": horizon,
            "beta": beta,
            "los": los,
            "shadow": shadow,
            "nu": nu,
            "inside": inside,
            "z_tx": z_tx,
        }

    def to_cartesian(self, polar: torch.Tensor, tx: torch.Tensor) -> torch.Tensor:
        """Sample polar maps (B, C, T, R) at every pixel's (r, theta) -> (B, C, S, S)."""
        b, s = polar.shape[0], self.size
        _radius, _cos, _sin, rows, cols = self._grids(tx.device)
        polar = torch.cat([polar, polar[:, :, :1, :]], dim=2)  # wrap theta (2 pi = 0)
        dy = rows.view(1, s, s) - tx[:, 0].view(b, 1, 1)
        dx = cols.view(1, s, s) - tx[:, 1].view(b, 1, 1)
        rr = torch.sqrt(dx * dx + dy * dy)
        tt = torch.atan2(dy, dx)
        tt = torch.where(tt < 0, tt + 2 * math.pi, tt)
        kr = torch.clamp(rr / self.dr - 1.0, 0.0, self.n_r - 1.0)
        kt = tt / (2 * math.pi) * self.n_theta
        g = torch.stack([kr / (self.n_r - 1) * 2 - 1, kt / self.n_theta * 2 - 1], dim=-1)
        return F.grid_sample(polar, g, mode="bilinear", padding_mode="border", align_corners=True)

    def distance_3d(
        self,
        height: torch.Tensor,
        tx: torch.Tensor,
        z_tx: torch.Tensor,
    ) -> torch.Tensor:
        """3D TX -> RX distance in metres for every pixel, shape (B, 1, S, S)."""
        b, s = height.shape[0], self.size
        _radius, _cos, _sin, rows, cols = self._grids(tx.device)
        dy = rows.view(1, s, s) - tx[:, 0].view(b, 1, 1)
        dx = cols.view(1, s, s) - tx[:, 1].view(b, 1, 1)
        rr = torch.sqrt(dx * dx + dy * dy).unsqueeze(1)
        return torch.sqrt(rr**2 + (height + RX_H_M - z_tx.view(b, 1, 1, 1)) ** 2)

    def forward(
        self,
        height: torch.Tensor,
        tx: torch.Tensor,
        freq_hz: torch.Tensor,
        geometry: bool = False,
    ) -> torch.Tensor:
        """The 6 Cartesian feature maps in FEATURES, plus the 4 in GEOMETRY when asked."""
        p = self.polar(height, tx, freq_hz)
        cart = self.to_cartesian(torch.stack([p["los"], p["shadow"], p["nu"]], dim=1), tx)
        los = (cart[:, 0:1] >= 0.5).float()
        nu = cart[:, 2:3]
        j = knife_edge_db(nu)
        fspl = fspl_db(self.distance_3d(height, tx, p["z_tx"]), freq_hz.view(-1, 1, 1, 1))
        feats = torch.cat([fspl, los, cart[:, 1:2], nu, j, fspl + j], dim=1)
        if not geometry:
            return feats
        return torch.cat([feats, self.geometry(height, tx, p)], dim=1)

    def geometry(
        self,
        height: torch.Tensor,
        tx: torch.Tensor,
        p: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Four scaled maps (GEOMETRY): how each RX point sits relative to the TX.

        clearance: angle of the RX above the horizon (negative in shadow), degrees / 10.
        rel_height: RX height minus TX height, metres / 20.
        grazing: sine of the angle between the ground and the TX ray, and its log10.
        """
        b, s = height.shape[0], self.size
        margin = torch.clamp(p["beta"] - p["horizon"], -1.5, 1.5) * (180.0 / math.pi)
        margin = torch.clamp(self.to_cartesian(margin.unsqueeze(1), tx) / 10.0, -1.0, 1.0)
        _radius, _cos, _sin, rows, cols = self._grids(tx.device)
        dy = (rows.view(1, s, s) - tx[:, 0].view(b, 1, 1)).unsqueeze(1)
        dx = (cols.view(1, s, s) - tx[:, 1].view(b, 1, 1)).unsqueeze(1)
        dz = height + RX_H_M - p["z_tx"].view(b, 1, 1, 1)
        pad = F.pad(height, (1, 1, 1, 1), mode="replicate")
        slope_y = (pad[:, :, 2:, 1:-1] - pad[:, :, :-2, 1:-1]) / 2.0
        slope_x = (pad[:, :, 1:-1, 2:] - pad[:, :, 1:-1, :-2]) / 2.0
        length = torch.sqrt(dx * dx + dy * dy + dz * dz + 1e-6)
        normal = torch.sqrt(1.0 + slope_x * slope_x + slope_y * slope_y)
        sine = (dx * slope_x + dy * slope_y - dz) / (length * normal)
        log_sine = torch.log10(torch.clamp(sine, 1e-3, 1.0)) / 3.0
        return torch.cat([margin, torch.clamp(dz / 20.0, -3.0, 3.0), sine, log_sine], dim=1)


def los_bruteforce(
    height: np.ndarray,
    tx: np.ndarray | tuple[float, float],
    step: float = 0.25,
) -> np.ndarray:
    """True where the straight TX(3 m) to RX(1 m) line stays above the terrain.

    Test helper only. Samples the 3D line every `step` metres and reads terrain height
    with bilinear interpolation. The endpoints are the antennas, so they are not tested.
    """
    terrain = np.asarray(height, dtype=np.float64)
    if terrain.ndim == 3:
        terrain = terrain.squeeze()
    size = terrain.shape[0]
    tx_row, tx_col = float(tx[0]), float(tx[1])
    z_tx = float(_bilinear(terrain, np.array([tx_row]), np.array([tx_col]))[0]) + TX_H_M
    rows = np.arange(size, dtype=np.float64)
    yy, xx = np.meshgrid(rows, rows, indexing="ij")
    z_rx = terrain + RX_H_M
    dy = yy - tx_row
    dx = xx - tx_col
    dz = z_rx - z_tx
    dist = np.sqrt(dx * dx + dy * dy + dz * dz)
    visible = np.ones(size * size, dtype=bool)
    flat_dist = dist.ravel()
    flat_dy = dy.ravel()
    flat_dx = dx.ravel()
    flat_dz = dz.ravel()
    distances = np.arange(step, float(dist.max()), step)
    chunk = 8
    for start in range(0, len(distances), chunk):
        ds = distances[start : start + chunk]
        active = ds[:, None] < (flat_dist[None, :] - 1e-6)
        if not np.any(active):
            continue
        frac = np.zeros((len(ds), flat_dist.size), dtype=np.float64)
        np.divide(ds[:, None], flat_dist[None, :], out=frac, where=active)
        ys = tx_row + frac * flat_dy
        xs = tx_col + frac * flat_dx
        zs = z_tx + frac * flat_dz
        sampled = _bilinear(terrain, ys.ravel(), xs.ravel()).reshape(ys.shape)
        blocked = active & (zs < sampled - 1e-3)
        visible &= ~blocked.any(axis=0)
    return visible.reshape(size, size)


def _bilinear(height: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Bilinear terrain height at the given row and column coordinates."""
    coords = np.vstack([np.asarray(rows, dtype=np.float64).ravel(), np.asarray(cols).ravel()])
    return map_coordinates(height, coords, order=1, mode="nearest")
