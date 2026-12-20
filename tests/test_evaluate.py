"""E1 evaluation writes the per-map CSV and the summary JSON."""

import csv
import json
import math

import pytest
import torch
from tests.test_data import write_tiny_dataset
from torch.utils.data import DataLoader, Dataset

from raynet.evaluate import CSV_COLUMNS, evaluate_loader, main


def test_e1_writes_both_files(tmp_path):
    """A synthetic dev split produces the columns from BUILD_PLAN section 8.2."""
    write_tiny_dataset(tmp_path)
    (tmp_path / "metadata.json").write_text(
        '{"bands_hz": {"415": 415000000.0, "58": 5775000000.0}}\n',
        encoding="utf-8",
    )
    dev = tmp_path / "dev.txt"
    dev.write_text("# dev\n00010\n", encoding="utf-8")
    out = tmp_path / "eval"
    code = main(
        [
            "--data-root",
            str(tmp_path),
            "--split",
            "dev",
            "--model",
            "e1",
            "--band",
            "58",
            "--dev-file",
            str(dev),
            "--out",
            str(out),
            "--batch-size",
            "2",
        ]
    )
    assert code == 0
    with (out / "dev_per_map.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == list(CSV_COLUMNS)
    assert len(rows) == 2
    assert rows[0]["terrain_id"] == "00010"
    summary = json.loads((out / "dev_summary.json").read_text(encoding="utf-8"))
    assert summary["model"] == "e1"
    assert summary["band"] == "58"
    assert summary["split"] == "dev"
    assert summary["n_maps"] == 2
    assert summary["params"] == 0
    assert math.isfinite(summary["rmse_db"])


def test_val_does_not_need_the_dev_file(tmp_path):
    """Val evaluation reads the val split only. A missing dev file is fine."""
    write_tiny_dataset(tmp_path)
    (tmp_path / "metadata.json").write_text(
        '{"bands_hz": {"415": 415000000.0, "58": 5775000000.0}}\n',
        encoding="utf-8",
    )
    out = tmp_path / "eval"
    code = main(
        [
            "--data-root",
            str(tmp_path),
            "--split",
            "val",
            "--model",
            "e1",
            "--band",
            "58",
            "--dev-file",
            str(tmp_path / "missing_dev.txt"),
            "--out",
            str(out),
            "--batch-size",
            "1",
            "--device",
            "cpu",
        ]
    )
    assert code == 0
    summary = json.loads((out / "val_summary.json").read_text(encoding="utf-8"))
    assert summary["split"] == "val"
    assert summary["n_maps"] == 1


class _FlatMap(Dataset):
    """One flat map. The stand-in model returns zeros and has no LoS head."""

    def __len__(self) -> int:
        """One map."""
        return 1

    def __getitem__(self, index: int) -> dict:
        """Flat ground, one transmitter, a constant target."""
        return {
            "height": torch.zeros(1, 256, 256),
            "tx": torch.tensor([128.0, 100.0]),
            "pl": torch.full((1, 256, 256), 50.0),
            "mask": torch.ones(1, 256, 256),
            "sample_id": "flat",
            "terrain_id": "flat",
        }


class _ZeroNet(torch.nn.Module):
    """Predicts 0 dB. It does not expose a LoS map."""

    def forward(self, height: torch.Tensor, tx: torch.Tensor) -> torch.Tensor:
        """Constant prediction with the same shape as the height map."""
        return torch.zeros_like(height)


def test_region_los_comes_from_physics():
    """On flat ground the shared physics grid marks every valid pixel as los_core."""
    loader = DataLoader(_FlatMap(), batch_size=1)
    _, summary = evaluate_loader(_ZeroNet(), loader, 5.775e9, "cpu", tta=False, max_batches=1)
    share = summary["regions"]["los_core"]["pixel_share"]
    assert share == pytest.approx(1.0)


def test_run_folder_loads_last_pt(tmp_path):
    """--run rebuilds PathlossNet from last.pt and writes the val summary."""
    from raynet.models.wrapper import PathlossNet, Ranges

    write_tiny_dataset(tmp_path)
    (tmp_path / "metadata.json").write_text(
        '{"bands_hz": {"415": 415000000.0, "58": 5775000000.0}}\n',
        encoding="utf-8",
    )
    net = PathlossNet("e2", "58", Ranges(0.0, 100.0, 20.0, 200.0), [0, 1, 1, 0, 0], width=8)
    run_dir = tmp_path / "runs" / "E2_58_s0"
    run_dir.mkdir(parents=True)
    torch.save({"model": net.state_dict(), "model_config": net.config()}, run_dir / "last.pt")
    out = tmp_path / "eval"
    code = main(
        [
            "--data-root",
            str(tmp_path),
            "--split",
            "val",
            "--run",
            str(run_dir),
            "--out",
            str(out),
            "--device",
            "cpu",
            "--batch-size",
            "1",
        ]
    )
    assert code == 0
    summary = json.loads((out / "val_summary.json").read_text(encoding="utf-8"))
    assert summary["model"] == "E2_58_s0"
    assert summary["band"] == "58"
    assert summary["n_maps"] == 1
    assert math.isfinite(summary["rmse_db"])
