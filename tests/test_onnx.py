"""ONNX export of a small random E4 and the prior. CPU only, no dataset."""

import json
from pathlib import Path

import pytest
import torch

from raynet.engine import NetWithLos, PriorNet
from raynet.export_onnx import export_loaded, parity, passed_parity, random_samples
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


def _check_rule_with_truth(prior, path, samples):
    """With truth, the rule compares two RMSE values on valid pixels only."""
    full = []
    for height, tx in samples:
        with torch.no_grad():
            truth = prior(height, tx)[0] + 2.0
        mask = torch.ones_like(truth)
        mask[..., :100] = 0.0
        truth[..., :100] = 999.0  # not valid, so it must not count
        full.append((height, tx, truth, mask))
    result = parity(prior, path, full)
    assert result["rmse_torch_db"] == pytest.approx(2.0, abs=1e-3)
    assert result["rmse_gap_db"] <= 0.01
    with pytest.raises(RuntimeError, match="parity"):
        parity(PriorNet("58", [0.1, 1.0, 1.0, 0.0, 0.0], 256), path, full)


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
    result = export_loaded(NetWithLos(net), e4_path, "E4_58_s0", "58", samples, None)
    assert result["max_map_rms_db"] <= 0.01
    assert result["share_above_limit"] <= 0.01
    assert passed_parity(e4_path)
    _one_file(e4_path)
    assert e4_path.stat().st_size <= 12 * 1024 * 1024
    prior = PriorNet("58", [0.0, 1.0, 1.0, 0.0, 0.0], 256)
    prior_path = tmp_path / "prior_58.onnx"
    result = export_loaded(prior, prior_path, "E1b_58", "58", samples, None)
    assert result["max_map_rms_db"] <= 0.01
    # A model with other coefficients must fail: here every pixel is 0.1 dB off.
    with pytest.raises(RuntimeError, match="parity"):
        parity(PriorNet("58", [0.1, 1.0, 1.0, 0.0, 0.0], 256), prior_path, samples)
    _check_rule_with_truth(prior, prior_path, samples)
    _one_file(prior_path)
    assert prior_path.stat().st_size <= 1 * 1024 * 1024
    card = json.loads((tmp_path / "model_card.json").read_text(encoding="utf-8"))
    names = {item["file"] for item in card["models"]}
    assert names == {"raynet_58.onnx", "prior_58.onnx"}
    assert card["models"][0]["val_rmse_db"] is None


def test_file_without_parity_entry_is_not_accepted(tmp_path):
    """An .onnx file left by a failed check must be exported again."""
    path = tmp_path / "raynet_58.onnx"
    path.write_bytes(b"x")
    assert not passed_parity(path)
    (tmp_path / "parity.json").write_text(json.dumps({"models": [{"file": "prior_58.onnx"}]}))
    assert not passed_parity(path)
    old = {"file": "raynet_58.onnx", "max_map_rms_db": 0.001}
    (tmp_path / "parity.json").write_text(json.dumps({"models": [old]}))
    assert not passed_parity(path)  # checked under an older rule
    (tmp_path / "parity.json").write_text(json.dumps({"models": [{**old, "rmse_gap_db": 0.0}]}))
    assert passed_parity(path)


def test_prior_export_with_true_tx_height(tmp_path):
    """The TX input can be (row, col, z), and z changes the ONNX result."""
    import onnxruntime as ort

    from raynet.engine import PriorNet
    from raynet.export_onnx import export_module, parity, random_samples

    net = PriorNet("58", [28.0, 1.0, 0.85, -29.0, 0.2], 64)
    samples = random_samples(n=2, size=64, tx_height=True)
    assert samples[0][1].shape == (1, 3)
    out = tmp_path / "prior.onnx"
    export_module(net, out, *samples[0])
    parity(net, out, samples)
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    height, tx = (item.numpy() for item in samples[0])
    low = session.run(None, {"height": height, "tx": tx})[0]
    tx[0, 2] += 5.0
    assert abs(session.run(None, {"height": height, "tx": tx})[0] - low).max() > 0.1
