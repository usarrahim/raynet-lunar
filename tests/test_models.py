"""Shapes, the zero-init prior, parameter counts, and the ONNX-safe scan."""

from pathlib import Path

import torch

from raynet.config import load_config
from raynet.models.prior import PriorModel
from raynet.models.raynet import PolarBranch, RayScan
from raynet.models.wrapper import PathlossNet, Ranges
from raynet.physics import BAND_HZ, PhysicsFeatures

ROOT = Path(__file__).resolve().parents[1]
RANGES = Ranges(0.0, 496.0, 20.0, 228.0)
COEFFS = [0.0, 1.0, 1.0, 0.0, 0.0]
CONFIGS = {
    "e2_unet_58.yaml": ("E2", "58", "e2"),
    "e3_residual_58.yaml": ("E3", "58", "e3"),
    "e3_residual_415.yaml": ("E3", "415", "e3"),
    "e4_raynet_58.yaml": ("E4", "58", "e4"),
    "e4_raynet_415.yaml": ("E4", "415", "e4"),
    "e5a_noscan_58.yaml": ("E5a", "58", "e5a"),
}


def _scene(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """One smooth height map and a transmitter near the middle."""
    generator = torch.Generator().manual_seed(seed)
    noise = torch.rand(1, 1, 256, 256, generator=generator)
    yy = torch.linspace(0, 1, 256).view(1, 1, 256, 1)
    height = 20.0 * yy + noise
    tx = torch.tensor([[128.0, 100.0]])
    return height, tx


def _net(kind: str, width: int = 8) -> PathlossNet:
    """A small-width net so the shape tests stay cheap."""
    return PathlossNet(kind, "58", RANGES, COEFFS, width=width)


def _params(kind: str, width: int) -> int:
    """Trainable parameter count."""
    model = _net(kind, width)
    return sum(item.numel() for item in model.parameters() if item.requires_grad)


def test_configs_inherit_the_shared_budget():
    """Each experiment file only changes the id, the band, and the kind."""
    for name, (run_id, band, kind) in CONFIGS.items():
        cfg = load_config(ROOT / "configs" / name)
        assert cfg["id"] == run_id
        assert cfg["band"] == band
        assert cfg["model"]["kind"] == kind
        assert cfg["model"]["width"] == 24
        assert cfg["train"]["epochs"] == 16
        assert cfg["train"]["batch_size"] == 16


def test_forward_shapes():
    """E2, E3, E4, and E5a all return one pathloss map."""
    height, tx = _scene()
    for kind in ("e2", "e3", "e4", "e5a"):
        model = _net(kind)
        model.eval()
        with torch.no_grad():
            out = model(height, tx)
        assert out.shape == (1, 1, 256, 256)
        assert torch.isfinite(out).all()


def test_zero_init_matches_the_prior():
    """A fresh E3 or E4 head is zero, so the output is the E1b prior."""
    height, tx = _scene(1)
    freq = torch.tensor([BAND_HZ["58"]])
    prior = PriorModel(coeffs=COEFFS)
    prior.eval()
    with torch.no_grad():
        expected = prior(height, tx, freq)
        for kind in ("e3", "e4"):
            model = _net(kind)
            model.eval()
            got = model(height, tx)
            assert torch.allclose(got, expected, atol=1e-4)


def test_e4_and_e5a_have_the_same_parameter_count():
    """Turning the scan off does not add or remove parameters."""
    assert _params("e4", 24) == _params("e5a", 24)
    assert _params("e4", 8) == _params("e5a", 8)


def test_export_mode_matches_cummax():
    """export_mode uses the ONNX scan and matches torch.cummax within 1e-5."""
    block = RayScan(8, g=4, use_scan=True)
    features = torch.randn(2, 8, 12, 24)
    block.export_mode = False
    with torch.no_grad():
        plain = block(features)
        block.export_mode = True
        exported = block(features)
    assert torch.allclose(plain, exported, atol=1e-5)
    branch = PolarBranch(use_scan=True)
    branch.set_export_mode(False)
    height, tx = _scene(2)
    freq = torch.tensor([BAND_HZ["58"]])
    with torch.no_grad():
        before = branch(height, tx, freq)
        branch.set_export_mode(True)
        after = branch(height, tx, freq)
    assert torch.allclose(before, after, atol=1e-5)


def test_polar_round_trip_of_a_smooth_map():
    """A smooth image survives polar sampling and the trip back with a small error."""
    physics = PhysicsFeatures(n_theta=360, n_r=256)
    yy = torch.linspace(0, 6.28, 256).view(1, 1, 256, 1)
    xx = torch.linspace(0, 6.28, 256).view(1, 1, 1, 256)
    image = torch.sin(yy) + 0.5 * torch.cos(xx)
    tx = torch.tensor([[128.0, 128.0]])
    with torch.no_grad():
        polar = physics.to_polar(image, tx)
        back = physics.to_cartesian(polar, tx)
    inner = (back - image)[:, :, 16:-16, 16:-16]
    assert float(inner.abs().mean()) < 0.05


def test_config_round_trip_loads_the_same_weights():
    """from_config rebuilds the module and accepts its state dict."""
    model = _net("e5a")
    rebuilt = PathlossNet.from_config(model.config())
    rebuilt.load_state_dict(model.state_dict())
    pairs = zip(model.state_dict().values(), rebuilt.state_dict().values(), strict=True)
    for left, right in pairs:
        assert torch.equal(left, right)
