"""The normal-equation fit recovers known E1b coefficients."""

import math

import torch
from torch.utils.data import DataLoader, Dataset

from raynet.calibrate import fit_loader, fit_rmse, normal_terms, solve_normal
from raynet.models.prior import PriorModel


def _pack(x, y, mask_row: int | None = None):
    """Turn an (N, 5) design into the tensor layout used by the fitter."""
    n = x.shape[0]
    design = torch.tensor(x, dtype=torch.float64).T.reshape(1, 5, n, 1)
    target = torch.tensor(y, dtype=torch.float64).reshape(1, 1, n, 1)
    mask = torch.ones(1, 1, n, 1)
    if mask_row is not None:
        mask[0, 0, mask_row, 0] = 0
        target[0, 0, mask_row, 0] = 1.0e6
    return design, target, mask


def test_lstsq_recovers_known_coefficients():
    """A noiseless linear mix comes back from XtX and Xty."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(400, 5, generator=g).numpy()
    true = torch.tensor([1.5, -0.25, 0.8, 3.0, -1.25], dtype=torch.float64)
    y = (torch.tensor(x, dtype=torch.float64) @ true).numpy()
    design, target, mask = _pack(x, y)
    xtx, xty, yty, n = normal_terms(design, target, mask)
    assert n == 400
    got = solve_normal(xtx, xty)
    assert torch.allclose(got, true, atol=1e-6)
    assert fit_rmse(xtx, xty, yty, n, got) < 1e-6


def test_masked_pixels_are_ignored():
    """A wild value on a masked pixel does not change the coefficients."""
    g = torch.Generator().manual_seed(1)
    x = torch.randn(80, 5, generator=g).numpy()
    true = torch.tensor([0.2, 1.0, -0.5, 0.0, 2.0], dtype=torch.float64)
    y = (torch.tensor(x, dtype=torch.float64) @ true).numpy()
    clean_x, clean_y, clean_m = _pack(x, y)
    dirty_x, dirty_y, dirty_m = _pack(x, y, mask_row=3)
    a = solve_normal(*normal_terms(clean_x, clean_y, clean_m)[:2])
    b = solve_normal(*normal_terms(dirty_x, dirty_y, dirty_m)[:2])
    assert torch.allclose(a, b, atol=1e-6)
    dirty_terms = normal_terms(dirty_x, dirty_y, torch.ones_like(dirty_m))
    assert not torch.allclose(a, solve_normal(*dirty_terms[:2]))


class _OffDevice(torch.Tensor):
    """CPU storage that refuses to be added until `.cpu()` copies it out."""

    @staticmethod
    def wrap(value: torch.Tensor) -> "_OffDevice":
        """Mark a tensor as if it still lived on another device."""
        return value.as_subclass(_OffDevice)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        """Block addition so a missing `.cpu()` looks like a device mismatch."""
        blocked = (torch.add, torch.Tensor.add, torch.Tensor.__add__)
        if func in blocked:
            raise RuntimeError("Expected all tensors to be on the same device")
        return super().__torch_function__(func, types, args, kwargs or {})

    def cpu(self, *args, **kwargs):
        """Return a plain CPU tensor, which is what the fitter must accumulate."""
        data = torch.Tensor.cpu(self, *args, **kwargs)
        return torch.tensor(data.tolist(), dtype=data.dtype)


class _TinyBatch(Dataset):
    """One synthetic batch. The physics forward is replaced in the test."""

    def __len__(self) -> int:
        """One map."""
        return 1

    def __getitem__(self, index: int) -> dict:
        """A small height map and a constant target."""
        return {
            "height": torch.zeros(1, 8, 8),
            "tx": torch.tensor([3.0, 3.0]),
            "pl": torch.full((1, 8, 8), 40.0),
            "mask": torch.ones(1, 8, 8),
        }


def _fake_features(self, height, tx, freq):
    """Skip the polar grid. Every feature channel is 1."""
    feats = torch.ones(height.shape[0], 6, 8, 8, device=height.device)
    return feats[:, 5:6], feats


def test_fit_sums_stay_on_cpu(monkeypatch):
    """Float64 sums are added on CPU even when normal_terms follows the batch device."""
    monkeypatch.setattr(PriorModel, "forward_with_features", _fake_features)
    loader = DataLoader(_TinyBatch(), batch_size=1)
    if torch.cuda.is_available():
        block = fit_loader(loader, 5.775e9, "cuda", max_batches=1)
    else:
        real = normal_terms

        def wrapped(design, target, mask):
            xtx, xty, yty, n = real(design, target, mask)
            return _OffDevice.wrap(xtx), _OffDevice.wrap(xty), _OffDevice.wrap(yty), n

        monkeypatch.setattr("raynet.calibrate.normal_terms", wrapped)
        block = fit_loader(loader, 5.775e9, "cpu", max_batches=1)
    assert block["n_pixels"] > 0
    assert all(math.isfinite(value) for value in block["coeffs"])
