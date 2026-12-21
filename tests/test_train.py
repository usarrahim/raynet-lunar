"""Learning-rate schedule, masked loss, and a mid-epoch resume on synthetic maps."""

import json
from pathlib import Path

import pytest
import torch

from raynet.train import (
    DihedralSampler,
    _append_skipped,
    _count_skipped,
    lr_factor,
    masked_mse,
    run,
    train_step,
)
from tests.test_data import _write_split


def test_lr_factor_warms_up_then_falls():
    """Warm-up reaches 1, then the cosine ends at lr_min / lr."""
    lr, lr_min = 1.0e-3, 1.0e-5
    warmup, total = 4, 20
    assert lr_factor(0, warmup, total, lr, lr_min) == pytest.approx(0.25)
    assert lr_factor(warmup - 1, warmup, total, lr, lr_min) == pytest.approx(1.0)
    end = lr_factor(total, warmup, total, lr, lr_min)
    assert end == pytest.approx(lr_min / lr)
    later = [lr_factor(step, warmup, total, lr, lr_min) for step in range(warmup, total + 1)]
    assert later == sorted(later, reverse=True)


def test_masked_mse_ignores_invalid_pixels():
    """A huge error on a masked pixel does not change the loss."""
    pred = torch.zeros(1, 1, 2, 2)
    target = torch.zeros(1, 1, 2, 2)
    mask = torch.zeros(1, 1, 2, 2)
    mask[0, 0, 0, 0] = 1
    pred[0, 0, 0, 0] = 2
    pred[0, 0, 1, 1] = 100
    loss = masked_mse(pred, target, mask)
    assert float(loss) == pytest.approx(4.0)


def test_sampler_resume_keeps_the_tail():
    """Skipping the first batch still yields the same (idx, k) pairs."""
    full = list(DihedralSampler(10, seed=0, epoch=2, batch_size=4, augment=True))
    tail = list(DihedralSampler(10, seed=0, epoch=2, batch_size=4, start_step=1, augment=True))
    assert len(full) == 8
    assert tail == full[4:]
    assert any(k != 0 for _, k in full)
    again = list(DihedralSampler(10, seed=0, epoch=2, batch_size=4, augment=True))
    assert again == full


def _world(root: Path) -> Path:
    """Four training maps, one dev map, metadata, and E1b coefficients."""
    terrains = [(f"{index:05d}", [(20, 30)]) for index in range(1, 6)]
    _write_split(root, "train", terrains)
    _write_split(root, "val", [("00099", [(8, 9)])])
    dev = root / "dev.txt"
    dev.write_text("00005\n", encoding="utf-8")
    meta = {
        "bands_hz": {"415": 415000000.0, "58": 5775000000.0},
        "heightmap_range_m": [0.0, 496.0],
        "pathloss_range_db_per_band": {"58": [20.0, 228.0], "415": [20.0, 193.0]},
    }
    (root / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    coeffs = {
        "58": {"coeffs": [0.0, 1.0, 1.0, 0.0, 0.0]},
        "415": {"coeffs": [0.0, 1.0, 1.0, 0.0, 0.0]},
    }
    coeff_path = root / "coeffs.json"
    coeff_path.write_text(json.dumps(coeffs), encoding="utf-8")
    config = root / "e2.yaml"
    base = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"
    text = "\n".join(
        [
            f"base: {base.as_posix()}",
            "id: E2",
            'band: "58"',
            "seed: 0",
            "model:",
            "  kind: e2",
            "  width: 8",
            "train:",
            "  epochs: 1",
            "  batch_size: 2",
            "  num_workers: 0",
            "  amp: false",
            "data:",
            f"  dev_file: {dev.as_posix()}",
            f"  e1b_coeffs: {coeff_path.as_posix()}",
            "eval:",
            "  dev_every: 1",
            "",
        ]
    )
    config.write_text(text, encoding="utf-8")
    return config


def _weights(path: Path) -> dict[str, torch.Tensor]:
    """Model tensors from a checkpoint."""
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    return payload


def test_resume_mid_epoch_matches_one_run(tmp_path):
    """Two steps in one go match a run that stops after the first step and resumes."""
    config = _world(tmp_path)
    straight = tmp_path / "straight"
    paused = tmp_path / "paused"
    assert run(config, tmp_path, straight, device="cpu") == 0
    assert run(config, tmp_path, paused, device="cpu", stop_after_updates=1) == 0
    run_dir = paused / "E2_58_s0"
    mid = _weights(run_dir / "last.pt")
    assert mid["epoch"] == 0
    assert mid["step_in_epoch"] == 1
    assert not (run_dir / "DONE").is_file()
    assert run(config, tmp_path, paused, device="cpu", resume="auto") == 0
    done = straight / "E2_58_s0"
    assert (done / "metrics.csv").is_file()
    assert (done / "last.pt").is_file()
    assert (done / "DONE").is_file()
    assert (done / "summary.json").is_file()
    left = _weights(done / "last.pt")
    right = _weights(run_dir / "last.pt")
    assert left["epoch"] == 1
    assert left["step_in_epoch"] == 0
    for name, value in left["model"].items():
        assert torch.allclose(value, right["model"][name], atol=1e-6)


def test_finished_run_prints_and_returns(tmp_path, capsys):
    """A DONE file makes --resume auto return immediately, without opening the data."""
    config = tmp_path / "e2.yaml"
    config.write_text("id: E2\nband: '58'\nseed: 0\n", encoding="utf-8")
    run_dir = tmp_path / "out" / "E2_58_s0"
    run_dir.mkdir(parents=True)
    (run_dir / "DONE").write_text("ok\n", encoding="utf-8")
    code = run(config, tmp_path / "missing", tmp_path / "out", resume="auto")
    assert code == 0
    assert f"already finished: {run_dir}" in capsys.readouterr().out


def _tiny_setup():
    """One linear layer with AdamW, a constant schedule, and a disabled scaler."""
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    return model, opt, sched, scaler


def test_train_step_skips_nan_loss_and_keeps_weights():
    """A NaN loss changes no weight, but the LR schedule still steps."""
    model, opt, sched, scaler = _tiny_setup()
    before = [p.detach().clone() for p in model.parameters()]
    loss = model(torch.ones(2, 3)).sum() * float("nan")
    assert train_step(model, opt, sched, scaler, loss, 1.0) is False
    assert sched.last_epoch == 1
    for old, new in zip(before, model.parameters(), strict=True):
        assert torch.equal(old, new)
        assert torch.isfinite(new).all()


def test_train_step_updates_on_finite_loss():
    """A normal loss moves the weights."""
    model, opt, sched, scaler = _tiny_setup()
    before = model.weight.detach().clone()
    loss = model(torch.ones(2, 3)).sum()
    assert train_step(model, opt, sched, scaler, loss, 1.0) is True
    assert not torch.equal(before, model.weight)


def test_skipped_file_counts_all_epochs(tmp_path):
    """The per-epoch skip file sums to the total, and is 0 when missing."""
    path = tmp_path / "skipped_batches.csv"
    assert _count_skipped(path) == 0
    _append_skipped(path, 1, 0)
    _append_skipped(path, 2, 3)
    assert _count_skipped(path) == 3
