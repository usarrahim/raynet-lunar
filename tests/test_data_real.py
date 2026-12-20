"""Checks that need the real LunarRM folder. They skip when the data is absent."""

import numpy as np
import torch

from raynet.check_data import main
from raynet.data import GRID, LunarRMDataset
from raynet.models.prior import PriorModel
from raynet.physics import BAND_HZ


def test_check_data_on_50_maps(data_root, capsys):
    """check_data passes on a 50-map sample of the real files."""
    code = main(["--root", str(data_root), "--max-samples", "50"])
    out = capsys.readouterr().out
    assert code == 0, out


def test_one_real_item(data_root):
    """One real training map has the right shape, dtype, and a finite pathloss."""
    data = LunarRMDataset(data_root, "train", "58", max_items=1)
    item = data[0]
    assert item["height"].shape == (1, GRID, GRID)
    assert item["pl"].shape == (1, GRID, GRID)
    assert item["mask"].shape == (1, GRID, GRID)
    assert item["height"].dtype == np.float32
    assert item["pl"].dtype == np.float32
    assert item["band"] == "58"
    assert item["terrain_id"]
    assert np.isfinite(item["pl"]).all()
    assert set(np.unique(item["mask"])).issubset({0.0, 1.0})


def test_e1b_prior_on_two_real_maps(data_root):
    """E1b on two real maps returns finite pathloss. Coefficients [0, 1, 1, 0, 0] are E1."""
    data = LunarRMDataset(data_root, "train", "58", max_items=2)
    model = PriorModel(coeffs=[0.0, 1.0, 1.0, 0.0, 0.0])
    model.eval()
    freq = torch.tensor([BAND_HZ["58"]])
    for index in range(2):
        item = data.get(index, 0)
        height = torch.from_numpy(item["height"]).unsqueeze(0)
        tx = torch.from_numpy(item["tx"]).unsqueeze(0)
        with torch.no_grad():
            pl = model(height, tx, freq)
        assert pl.shape == (1, 1, GRID, GRID)
        assert torch.isfinite(pl).all()
