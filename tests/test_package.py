"""The results zip keeps metrics and ONNX, and leaves last.pt on disk."""

import zipfile

from raynet.package import build_results_zip
from raynet.web_assets import build_web_assets


def test_results_zip_skips_checkpoints(tmp_path):
    """metrics.csv and the onnx file are packed. last.pt is not."""
    work = tmp_path / "work"
    run = work / "runs" / "E4_58_s0"
    run.mkdir(parents=True)
    (run / "metrics.csv").write_text("epoch\n1\n", encoding="utf-8")
    (run / "summary.json").write_text("{}\n", encoding="utf-8")
    (run / "config.yaml").write_text("name: E4\n", encoding="utf-8")
    (run / "last.pt").write_bytes(b"weights")
    models = work / "models"
    models.mkdir()
    (models / "raynet_58.onnx").write_bytes(b"onnx")
    (models / "model_card.json").write_text("{}\n", encoding="utf-8")
    (work / "results").mkdir()
    (work / "results" / "results.md").write_text("table\n", encoding="utf-8")
    dest = build_web_assets(work)
    assert (dest / "index.json").is_file()
    assert (dest / "raynet_58.onnx").is_file()
    archive = build_results_zip(work, tmp_path / "raynet_results.zip")
    names = set(zipfile.ZipFile(archive).namelist())
    assert "runs/E4_58_s0/metrics.csv" in names
    assert "runs/E4_58_s0/summary.json" in names
    assert "models/raynet_58.onnx" in names
    assert "web_assets/index.json" in names
    assert "results/results.md" in names
    assert not any(name.endswith(".pt") for name in names)
