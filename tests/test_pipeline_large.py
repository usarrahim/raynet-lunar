"""The second training plan: choice rule, stage order, configs, and one physics pass."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from raynet.config import load_config
from raynet.engine import NetWithLos
from raynet.models.wrapper import PathlossNet, Ranges
from raynet.pipeline_large import PILOTS, ChooseStage, PilotStage, choose, large_stages

RANGES = Ranges(0.0, 100.0, 20.0, 200.0)
COEFFS = [0.0, 1.0, 1.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("wide", "rays", "expected"),
    [
        (5.00, 4.90, "wide_rays"),
        (5.00, 4.98, "wide"),
        (5.00, 5.10, "wide"),
        (5.00, None, "wide"),
        (None, 5.0, "wide_rays"),
    ],
)
def test_choice_rule(wide, rays, expected):
    """The slower candidate must win by the fixed margin."""
    assert choose({"wide": wide, "wide_rays": rays}) == expected


def test_choice_is_stored_and_stops_the_pilots(tmp_path):
    """After the choice, no pilot trains again."""
    ctx = SimpleNamespace(work=tmp_path)
    (tmp_path / "results").mkdir()
    for name, value in (("wide", 5.0), ("wide_rays", 4.8)):
        folder = tmp_path / "pilots" / name
        folder.mkdir(parents=True)
        (folder / "summary.json").write_text(json.dumps({"final_dev_rmse_db": value}))
    ChooseStage().run(ctx)
    stored = json.loads((tmp_path / "results" / "pilot.json").read_text())
    assert stored["chosen"] == "wide_rays"
    assert PilotStage("wide").done(ctx)


def test_order_and_shared_budget():
    """The choice comes before the final runs. Both final models share one budget."""
    names = [stage.name for stage in large_stages()]
    assert names.index("choose") < names.index("train:E4L_58_s0") < names.index("eval:E4L_58_s0")
    assert names[-1] == "package"
    folder = Path(__file__).resolve().parents[1] / "configs"
    partner = load_config(folder / "e3l_wide_58.yaml")
    for filename in PILOTS.values():
        config = load_config(folder / filename)
        assert config["train"] == partner["train"]
        assert config["model"]["width"] == partner["model"]["width"]


def test_larger_ray_branch_and_old_names():
    """Three scans run. The default branch keeps the parameter names of old checkpoints."""
    small = PathlossNet("e4", "58", RANGES, COEFFS, width=8)
    large = PathlossNet(
        "e4", "58", RANGES, COEFFS, width=8, polar={"channels": 16, "scans": 3, "n_theta": 90}
    )
    assert len(small.polar.blocks) == 5
    assert len(large.polar.blocks) == 7
    rebuilt = PathlossNet.from_config(large.config())
    rebuilt.load_state_dict(large.state_dict())


def test_los_comes_from_the_same_physics_pass():
    """One physics pass gives the same two outputs as two passes did."""
    torch.manual_seed(0)
    net = PathlossNet("e4", "58", RANGES, COEFFS, width=8).eval()
    torch.nn.init.normal_(net.net.head.weight, std=0.01)
    height, tx = torch.rand(1, 1, 256, 256) * 20, torch.tensor([[100.0, 60.0]])
    calls = []
    net.physics.register_forward_hook(lambda *_: calls.append(1))
    with torch.no_grad():
        pl, los = NetWithLos(net)(height, tx)
        assert len(calls) == 1
        assert torch.equal(pl, net(height, tx))
        assert torch.equal(los, net.physics(height, tx, net.freq_hz)[:, 1:2])
