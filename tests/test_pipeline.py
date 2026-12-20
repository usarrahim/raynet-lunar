"""Pipeline order, skip, time limit, and a failing stage. No training."""

from pathlib import Path

from tests.test_data import write_tiny_dataset

from raynet.pipeline import DEFAULT_RUNS, main, planned_stages


def test_stage_order_interleaves_train_and_eval():
    """Train of a run is followed by its eval. Later stages stay at the end."""
    names = [stage.name for stage in planned_stages(list(DEFAULT_RUNS))]
    assert names[:6] == ["env", "check_data", "dev_split", "calibrate", "eval_priors", "smoke"]
    assert names[6:14] == [
        "train:E4_58_s0",
        "eval:E4_58_s0",
        "train:E3_58_s0",
        "eval:E3_58_s0",
        "train:E5a_58_s0",
        "eval:E5a_58_s0",
        "train:E4_415_s0",
        "eval:E4_415_s0",
    ]
    assert names[14:] == [
        "e0",
        "analysis",
        "decision",
        "export",
        "terrain",
        "web_assets",
        "package",
    ]


def test_list_marks_later_stages(tmp_path, capsys):
    """--list does not run stages. Every stage is either always or not done."""
    code = main(["--work", str(tmp_path / "work"), "--list"])
    assert code == 0
    text = capsys.readouterr().out
    assert "env: always" in text
    assert "train:E4_58_s0: not done" in text
    assert "analysis: not done" in text
    assert "decision: not done" in text
    assert "export: not done" in text
    assert "terrain: not done" in text
    assert "web_assets: not done" in text
    assert "package: not done" in text
    assert "not available" not in text
    assert not (tmp_path / "work" / "status.txt").exists()


def test_done_stage_is_skipped(tmp_path, monkeypatch):
    """The second run skips dev_split. env still runs, because it has no output file."""
    root = tmp_path / "data"
    write_tiny_dataset(root)
    (root / "metadata.json").write_text("{}\n", encoding="utf-8")
    repo = tmp_path / "repo"
    (repo / "configs").mkdir(parents=True)
    monkeypatch.setattr("raynet.pipeline.REPO", repo)
    real = Path("splits/dev_terrains.txt")
    before = real.read_bytes() if real.is_file() else None
    work = tmp_path / "work"
    argv = ["--work", str(work), "--data", str(root), "--stages", "env,dev_split"]
    assert main(argv) == 0
    assert main(argv) == 0
    text = (work / "status.txt").read_text(encoding="utf-8")
    assert text.count("START env") == 2
    assert text.count("DONE dev_split") == 1
    assert "SKIP dev_split" in text
    assert (work / "splits" / "dev_terrains.txt").is_file()
    after = real.read_bytes() if real.is_file() else None
    assert before == after


def test_max_hours_zero_does_not_start_training(tmp_path, capsys):
    """A zero hour budget prints the stop line and does not create a run."""
    root = tmp_path / "data"
    root.mkdir()
    (root / "metadata.json").write_text("{}\n", encoding="utf-8")
    work = tmp_path / "work"
    code = main(
        [
            "--work",
            str(work),
            "--data",
            str(root),
            "--stages",
            "env,train:E4_58_s0",
            "--max-hours",
            "0",
        ]
    )
    assert code == 0
    text = (work / "status.txt").read_text(encoding="utf-8")
    assert "START env" in text
    assert "START train:E4_58_s0" not in text
    assert "stopped for time; run the same command again in a new session" in text
    assert "stopped for time" in capsys.readouterr().out
    assert not (work / "runs" / "E4_58_s0" / "DONE").exists()


def test_failure_stops_the_pipeline(tmp_path, monkeypatch):
    """A failed check writes FAIL and does not start the next stage."""
    monkeypatch.setattr("raynet.pipeline.REPO", tmp_path / "repo")
    root = tmp_path / "data"
    root.mkdir()
    (root / "metadata.json").write_text("{}\n", encoding="utf-8")
    work = tmp_path / "work"
    code = main(
        ["--work", str(work), "--data", str(root), "--stages", "check_data,dev_split"]
    )
    assert code == 1
    text = (work / "status.txt").read_text(encoding="utf-8")
    assert "FAIL check_data" in text
    assert "START dev_split" not in text


def test_smoke_deletes_a_partial_run(tmp_path, monkeypatch):
    """A leftover smoke folder is removed before train, so train does not exit 2."""
    import time

    from raynet.pipeline import Context, SmokeStage

    work = tmp_path / "work"
    partial = work / "smoke_run" / "smoke"
    partial.mkdir(parents=True)
    (partial / "last.pt").write_bytes(b"partial")
    seen = {}

    def fake_train(_ctx, _run_name, out, extra):
        seen["gone"] = not (out / "smoke").exists()
        return 0

    monkeypatch.setattr("raynet.pipeline._train", fake_train)
    ctx = Context(work=work, data=None, repo=tmp_path, max_hours=1.0, started=time.monotonic())
    SmokeStage().run(ctx)
    assert seen["gone"] is True
    assert (work / "results" / "smoke_ok.txt").is_file()


def test_finished_official_phases(tmp_path):
    """epoch 11 finishes firstU. epoch 3 finishes secondU. A secondU file also skips firstU."""
    import torch

    from raynet.pipeline import first_u_done, second_u_done

    out = tmp_path
    torch.save({"epoch": 10}, out / "radiownet_58_masked_firstU_last.pt")
    assert first_u_done(out) is False
    torch.save({"epoch": 11}, out / "radiownet_58_masked_firstU_last.pt")
    assert first_u_done(out) is True
    torch.save({"epoch": 1}, out / "radiownet_58_masked_secondU_last.pt")
    (out / "radiownet_58_masked_firstU_last.pt").unlink()
    assert second_u_done(out) is False
    assert first_u_done(out) is True
    torch.save({"epoch": 3}, out / "radiownet_58_masked_secondU_last.pt")
    assert second_u_done(out) is True


def test_prepare_data_deletes_only_the_copy(tmp_path):
    """The unpacked copy under the local folder is removed. The Drive zip stays."""
    import zipfile

    from raynet.pipeline import prepare_data

    source = tmp_path / "drive" / "LunarRM.zip"
    source.parent.mkdir()
    meta = tmp_path / "pack"
    meta.mkdir()
    (meta / "metadata.json").write_text("{}\n", encoding="utf-8")
    with zipfile.ZipFile(source, "w") as archive:
        archive.write(meta / "metadata.json", "metadata.json")
    local = tmp_path / "data"
    root = prepare_data(source, local)
    assert (root / "metadata.json").is_file()
    assert source.is_file()
    assert not (local / "LunarRM.zip").exists()


def test_missing_terrain_is_skip_not_fail(tmp_path):
    """No LOLA folder is a skip. The next session can try again."""
    root = tmp_path / "data"
    root.mkdir()
    (root / "metadata.json").write_text("{}\n", encoding="utf-8")
    work = tmp_path / "work"
    code = main(
        [
            "--work",
            str(work),
            "--data",
            str(root),
            "--stages",
            "terrain",
            "--terrain",
            str(tmp_path / "no_such_folder"),
        ]
    )
    assert code == 0
    text = (work / "status.txt").read_text(encoding="utf-8")
    assert "SKIP terrain" in text
    assert "FAIL" not in text
    assert not (work / "results" / "terrain_gap.md").exists()


def test_web_assets_and_package_run(tmp_path):
    """The two stages write index.json and a zip, then skip themselves."""
    root = tmp_path / "data"
    root.mkdir()
    (root / "metadata.json").write_text("{}\n", encoding="utf-8")
    work = tmp_path / "work"
    dest = tmp_path / "out" / "raynet_results.zip"
    argv = [
        "--work",
        str(work),
        "--data",
        str(root),
        "--stages",
        "web_assets,package",
        "--results-zip",
        str(dest),
    ]
    assert main(argv) == 0
    assert (work / "web_assets" / "index.json").is_file()
    assert dest.is_file()
    assert main(argv) == 0
    text = (work / "status.txt").read_text(encoding="utf-8")
    assert "SKIP web_assets" in text
    assert "SKIP package" in text
