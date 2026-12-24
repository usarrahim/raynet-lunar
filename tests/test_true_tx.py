"""True TX height and position: data, physics, model inputs, and the plan."""

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.ndimage import map_coordinates

from raynet.config import load_config
from raynet.data import LunarRMDataset, dihedral, true_position
from raynet.evaluate import _move_tx
from raynet.models.wrapper import PathlossNet, Ranges
from raynet.physics import BAND_HZ, PhysicsFeatures
from raynet.pipeline_true import HEIGHT_FILES, RUNS, HeightsStage, true_stages

FREQ = torch.tensor([BAND_HZ["58"]])
RANGES = Ranges(0.0, 100.0, 20.0, 200.0)


def _terrain():
    """Smooth random hills, (1, 1, 256, 256)."""
    torch.manual_seed(3)
    return torch.nn.functional.interpolate(torch.rand(1, 1, 9, 9) * 25, 256, mode="bicubic")


def test_true_position_matches_the_organizer_heights(data_root):
    """Terrain at the exact position + tx_agl_m is tx_z_m. At the index pixel it is not."""
    path = data_root / "val_tx_heights.csv"
    if not path.is_file():
        pytest.skip("no TX height file")
    data = LunarRMDataset(data_root, "val", "58", tx_height=True)
    agl = [float(row["tx_agl_m"]) for row in csv.DictReader(path.open(encoding="utf-8"))]
    gaps = []
    for index in range(0, len(data), 97):
        item = data[index]
        row, col, z = item["tx"]
        ground = map_coordinates(item["height"][0], [[row], [col]], order=1)[0]
        gaps.append(abs(ground + agl[index] - z))
    assert max(gaps) < 0.06


def test_third_column_sets_the_antenna_height():
    """Without the column the antenna is 3 m above the ground."""
    physics, height = PhysicsFeatures(n_theta=90), _terrain()
    tx = torch.tensor([[100.0, 60.0]])
    z = physics.tx_height(height, tx)
    same = torch.cat([tx, z.view(1, 1)], dim=1)
    assert torch.allclose(physics(height, tx, FREQ), physics(height, same, FREQ))
    low = torch.cat([tx, z.view(1, 1) - 1.5], dim=1)
    assert physics(height, low, FREQ)[:, 1].sum() < physics(height, same, FREQ)[:, 1].sum()


@pytest.mark.parametrize("k", [1, 3, 6])
def test_geometry_turns_with_the_map(k):
    """A rotated or flipped map gives rotated or flipped geometry maps."""
    physics, height = PhysicsFeatures(n_theta=720), _terrain()
    row, col = true_position(100, 61)
    tx = torch.tensor([[row, col, float(height[0, 0, 101, 61]) + 2.4]])
    maps = physics(height, tx, FREQ, geometry=True)[0].numpy()
    turned = torch.from_numpy(dihedral(height.numpy(), k))
    got = physics(turned, _move_tx(tx, k, 256), FREQ, geometry=True)[0].numpy()
    want = dihedral(maps, k)
    assert maps.shape[0] == 10
    assert np.isfinite(maps).all()
    assert np.abs(got[7:] - want[7:]).max() < 1e-3
    assert np.median(np.abs(got[6] - want[6])) < 1e-3


def test_model_with_geometry_and_true_tx():
    """Every row marks exactly one TX pixel. The config rebuilds the same model."""
    net = PathlossNet("e4", "58", RANGES, [0, 1, 1, 0, 0], width=8, geometry=True)
    height = _terrain()
    for row in (0, 128, 255):
        x, _ = net.inputs(height, torch.tensor([[*true_position(row, 128), 20.0]]))
        assert x.shape[1] == 13
        assert x[:, 1].sum() == 1
    rebuilt = PathlossNet.from_config(net.config())
    rebuilt.load_state_dict(net.state_dict())
    old = PathlossNet("e4", "58", RANGES, [0, 1, 1, 0, 0], width=8)
    assert "geometry" not in old.config()


def test_plan(tmp_path):
    """Configs use the true TX, names match, and the height files reach the data folder."""
    folder = Path(__file__).resolve().parents[1] / "configs"
    for name, filename in RUNS.items():
        config = load_config(folder / filename)
        assert name == f"{config['id']}_{config['band']}_s0"
        assert config["data"]["tx_height"] is True
    names = [stage.name for stage in true_stages()]
    assert names[:3] == ["env", "tx_heights", "prior_true"]
    assert names[-2:] == ["report_true", "package"]
    ctx = SimpleNamespace(work=tmp_path / "work", data=tmp_path / "data")
    (ctx.work / "tx_heights").mkdir(parents=True)
    ctx.data.mkdir()
    for name in HEIGHT_FILES:
        (ctx.work / "tx_heights" / name).write_text("x")
    stage = HeightsStage()
    assert not stage.done(ctx)
    stage.run(ctx)
    assert stage.done(ctx)
