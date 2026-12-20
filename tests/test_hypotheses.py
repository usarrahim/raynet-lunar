"""Hypothesis tests and the results table on synthetic summary files. No invented numbers."""

import csv
import json
from pathlib import Path

import pytest

from raynet.evaluate import CSV_COLUMNS
from raynet.figures import write_figures
from raynet.hypotheses import write_report
from raynet.results_table import write_results
from raynet.timing import add_onnx_times, median_seconds, write_timing


def _summary(rmse: float) -> dict:
    """One val summary whose region, bin, and coverage numbers are the ones we will look up."""
    region = {"rmse_db": rmse, "bias_db": 0.0, "pixel_share": 0.3, "sse_share": 0.3}
    dist = {"rmse_db": rmse, "bias_db": 0.0, "pixel_share": 0.1, "sse_share": 0.1}
    return {
        "model": "synthetic",
        "band": "58",
        "split": "val",
        "params": 12,
        "rmse_db": rmse,
        "regions": {"los_core": region, "nlos_core": region, "border": region},
        "distance_bins": {"0-25": dist, "25-50": dist},
        "coverage": {"120": {"accuracy": 0.8, "f1_not_covered": 0.7}},
        "n_maps": 8,
    }


def _maps(folder: Path, rmse: float, sse: tuple[float, float, float]) -> None:
    """Eight maps. sse is (los_core, nlos_core, border) on every map."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(8):
        rows.append(
            {
                "sample_id": f"m{index}",
                "terrain_id": f"t{index}",
                "n_valid": "100",
                "rmse_all": f"{rmse}",
                "rmse_los_core": f"{rmse}",
                "rmse_nlos_core": f"{rmse}",
                "rmse_border": f"{rmse}",
                "sse_los_core": str(sse[0]),
                "sse_nlos_core": str(sse[1]),
                "sse_border": str(sse[2]),
                "coverage_acc": "0.5",
            }
        )
    with (folder / "val_per_map.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def test_known_gap_passes_h1_and_h2(tmp_path):
    """E4 is 1 dB better and the SSE drop is entirely outside LoS-core."""
    root = tmp_path / "eval"
    _maps(root / "E3_58_s0", 2.0, (10.0, 80.0, 40.0))
    _maps(root / "E4_58_s0", 1.0, (10.0, 20.0, 10.0))
    _maps(root / "E5a_58_s0", 1.5, (10.0, 40.0, 20.0))
    _maps(root / "E0_58_s0", 3.0, (10.0, 90.0, 40.0))
    timing = {
        "runs": {"E4_58_s0": {"torch_cpu_s": 5.0, "torch_gpu_s": None, "onnx_cpu_s": 0.01}}
    }
    (tmp_path / "timing.json").write_text(json.dumps(timing), encoding="utf-8")
    claims = write_report(root, tmp_path / "hypotheses.md", tmp_path / "timing.json")
    assert claims["H1"]["claim"] == "PASS"
    assert claims["H1"]["delta_rmse_db"] == pytest.approx(1.0)
    assert claims["H1"]["wilcoxon_map_p"] < 0.05
    assert claims["H1"]["bootstrap_ci95"][0] > 0
    assert claims["H2"]["claim"] == "PASS"
    assert claims["H2"]["sse_share"] == pytest.approx(1.0)
    assert claims["H2b"]["claim"] == "PASS"
    assert claims["H2b"]["delta_rmse_db"] == pytest.approx(0.5)
    assert claims["H3"]["claim"] == "PASS"
    assert claims["H3"]["seconds"] == pytest.approx(0.01)
    text = (tmp_path / "hypotheses.md").read_text(encoding="utf-8")
    assert "Claim: PASS" in text
    assert "Seed variance is not included" in text


def test_sse_drop_in_los_core_fails_h2(tmp_path):
    """The whole SSE drop is in LoS-core, so the NLOS share is zero."""
    root = tmp_path / "eval"
    _maps(root / "E3_58_s0", 2.0, (100.0, 10.0, 10.0))
    _maps(root / "E4_58_s0", 1.0, (0.0, 10.0, 10.0))
    claims = write_report(root, tmp_path / "hypotheses.md")
    assert claims["H2"]["claim"] == "FAIL"
    assert claims["H2"]["sse_share"] == pytest.approx(0.0)


def test_missing_run_is_tbd(tmp_path):
    """A pair with no CSV does not invent a delta."""
    claims = write_report(tmp_path / "empty", tmp_path / "hypotheses.md")
    assert claims["H1"]["claim"] == "TBD"
    assert "delta_rmse_db" not in claims["H1"]
    text = (tmp_path / "hypotheses.md").read_text(encoding="utf-8")
    assert "Claim: TBD" in text
    assert "9.99" not in text


def test_table_and_figures_copy_the_summary(tmp_path):
    """The table, the figure CSV, and README use the summary value. The other rows stay TBD."""
    eval_dir = tmp_path / "eval" / "E4_58_s0"
    eval_dir.mkdir(parents=True)
    (eval_dir / "val_summary.json").write_text(json.dumps(_summary(1.25)), encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text("<!-- results:start -->\nTBD\n<!-- results:end -->\n", encoding="utf-8")
    write_results(tmp_path / "eval", tmp_path / "results.md", readme)
    text = (tmp_path / "results.md").read_text(encoding="utf-8")
    assert "1.250" in text
    assert "| E3 | 58 | TBD |" in text
    assert "0-25" in text
    readme_text = readme.read_text(encoding="utf-8")
    assert "1.250" in readme_text
    assert "<!-- results:start -->" in readme_text
    curves = tmp_path / "runs" / "E4_58_s0"
    curves.mkdir(parents=True)
    (curves / "metrics.csv").write_text(
        "epoch,train_loss,dev_rmse_db,lr,time_s,samples_per_s\n1,0.1,1.5,0.001,1,1\n",
        encoding="utf-8",
    )
    written = write_figures(tmp_path / "eval", tmp_path / "figures", tmp_path / "runs")
    assert "rmse_by_region.png" in written
    assert "rmse_by_distance.png" in written
    assert "coverage_by_threshold.png" in written
    assert "training_curves.png" in written
    region_csv = (tmp_path / "figures" / "rmse_by_region.csv").read_text(encoding="utf-8")
    assert "1.25" in region_csv
    timing = write_timing(tmp_path / "runs", tmp_path / "timing.json")
    assert timing["runs"]["E4_58_s0"]["torch_cpu_s"] is None
    assert timing["runs"]["E3_58_s0"]["reason"] == "no checkpoint"


def test_median_seconds_counts_warmup_and_repeats():
    """The clock helper calls the function warmup + repeats times."""
    seen = {"n": 0}

    def tick():
        seen["n"] += 1

    value = median_seconds(tick, warmup=2, repeats=3)
    assert seen["n"] == 5
    assert value >= 0


def test_h3_without_onnx_time_stays_tbd(tmp_path):
    """A torch time is not the H3 clock. ONNX seconds have to be filled in later."""
    root = tmp_path / "eval"
    _maps(root / "E0_58_s0", 3.0, (10.0, 90.0, 40.0))
    _maps(root / "E4_58_s0", 1.0, (10.0, 20.0, 10.0))
    timing = {"runs": {"E4_58_s0": {"torch_cpu_s": 0.01, "onnx_cpu_s": None}}}
    (tmp_path / "timing.json").write_text(json.dumps(timing), encoding="utf-8")
    claims = write_report(root, tmp_path / "hypotheses.md", tmp_path / "timing.json")
    assert claims["H3"]["claim"] == "TBD"
    assert claims["H3"]["speed_claim"] == "TBD"


def test_add_onnx_times_keeps_the_torch_measurement(tmp_path, monkeypatch):
    """Filling ONNX seconds does not run the torch timing again."""
    monkeypatch.setattr("raynet.timing.measure_onnx", lambda *_args, **_kwargs: 0.02)
    (tmp_path / "raynet_58.onnx").write_bytes(b"x")
    (tmp_path / "raynet_415.onnx").write_bytes(b"x")
    timing = tmp_path / "timing.json"
    timing.write_text(
        json.dumps({"runs": {"E4_58_s0": {"torch_cpu_s": 1.5, "onnx_cpu_s": None}}}),
        encoding="utf-8",
    )
    add_onnx_times(timing, tmp_path, warmup=0, repeats=1)
    row = json.loads(timing.read_text(encoding="utf-8"))["runs"]["E4_58_s0"]
    assert row["torch_cpu_s"] == 1.5
    assert row["onnx_cpu_s"] == 0.02

