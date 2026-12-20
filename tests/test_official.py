"""Official wrapper. Loading RadioWNet needs the clone, which this laptop does not have."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from raynet.models import official as official_mod
from raynet.run_official import fill_official_defaults, filter_samples


def test_modules_import_without_the_clone():
    """Importing the wrapper must not open the official repo."""
    assert official_mod.load_official is not None
    assert fill_official_defaults is not None


def test_filter_samples_splits_dev_from_train():
    """Dev terrains stay out of train, and the other way around."""

    class Dataset:
        """Stand-in for LunarRadioMapDataset. Only rows and samples are used."""

        def __init__(self) -> None:
            """Two terrains, one sample each."""
            self.rows = [{"terrain_id": "00010"}, {"terrain_id": "00011"}]
            self.samples = [(0, "58"), (1, "58")]

    train = Dataset()
    held = Dataset()
    dev = {"00010"}
    filter_samples(train, dev, keep_dev=False)
    filter_samples(held, dev, keep_dev=True)
    assert train.samples == [(1, "58")]
    assert held.samples == [(0, "58")]


def test_second_stage_refuses_auto_init():
    """init-from auto prefers _best.pt, which was picked on the real val split."""
    args = SimpleNamespace(
        run_name=None,
        band="58",
        loss="masked",
        phase="secondU",
        init_from=None,
    )
    with pytest.raises(SystemExit):
        fill_official_defaults(args)


def test_first_stage_names_the_run():
    """The default run name matches the official __main__ block."""
    args = SimpleNamespace(
        run_name=None,
        band="58",
        loss="masked",
        phase="firstU",
        init_from=None,
    )
    fill_official_defaults(args)
    assert args.run_name == "radiownet_58_masked_firstU"
    assert args.init_from is None


def test_load_train_module_stubs_torchvision_first(tmp_path, monkeypatch):
    """The stub runs before the official train.py import, which pulls in torchvision."""
    called = {}

    def mark():
        called["yes"] = True

    monkeypatch.setattr("raynet.models.official._stub_torchvision", mark)
    from raynet.run_official import load_train_module

    with pytest.raises((ImportError, FileNotFoundError)):
        load_train_module(tmp_path / "missing-repo")
    assert called["yes"] is True


def test_radio_wnet_loads_only_when_the_clone_is_present():
    """Skip when RadioUNet/modules.py is not on this machine."""
    repo = Path("official")
    if not (repo / "RadioUNet" / "modules.py").is_file():
        pytest.skip("official repo is not on this machine")
    cls = official_mod._radio_wnet_class(repo)
    assert cls.__name__ == "RadioWNet"
