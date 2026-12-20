"""ONNX export of a small random E4 and the prior. CPU only, no dataset."""

import json
from pathlib import Path

import pytest
import torch

from raynet.engine import NetWithLos, PriorNet
from raynet.export_onnx import export_loaded, random_samples
from raynet.models.wrapper import PathlossNet, Ranges


def _one_file(path: Path) -> None:
    """The export is a single file. Weights are not in a sidecar."""
    import onnx

    assert path.is_file()
    assert not path.with_suffix(".onnx.data").exists()
    assert not list(path.parent.glob("*.onnx.data"))
    model = onnx.load(str(path))
    for init in model.graph.initializer:
        assert init.data_location == onnx.TensorProto.DEFAULT


def test_small_e4_and_prior_match_pytorch(tmp_path):
    """A randomly initialised width-8 E4 and E1b stay within 0.01 dB of PyTorch."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    torch.manual_seed(0)
    net = PathlossNet(
        "e4",
        "58",
        Ranges(0.0, 100.0, 20.0, 200.0),
        [0.0, 1.0, 1.0, 0.0, 0.0],
        width=8,
    )
    samples = random_samples(3, seed=0)
    e4_path = tmp_path / "raynet_58.onnx"
    error = export_loaded(NetWithLos(net), e4_path, "E4_58_s0", "58", samples, None)
    assert error <= 0.01
    _one_file(e4_path)
    assert e4_path.stat().st_size <= 12 * 1024 * 1024
    prior = PriorNet("58", [0.0, 1.0, 1.0, 0.0, 0.0], 256)
    prior_path = tmp_path / "prior_58.onnx"
    error = export_loaded(prior, prior_path, "E1b_58", "58", samples, None)
    assert error <= 0.01
    _one_file(prior_path)
    assert prior_path.stat().st_size <= 1 * 1024 * 1024
    card = json.loads((tmp_path / "model_card.json").read_text(encoding="utf-8"))
    names = {item["file"] for item in card["models"]}
    assert names == {"raynet_58.onnx", "prior_58.onnx"}
    assert card["models"][0]["val_rmse_db"] is None
