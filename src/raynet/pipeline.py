"""Resumable Colab job. Each stage skips itself when its output is already there.

Heavy stages run on Colab, not on the laptop. A missing terrain folder is SKIP, not FAIL.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import shutil
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import torch

from raynet.calibrate import main as calibrate_main
from raynet.check_data import main as check_main
from raynet.evaluate import main as evaluate_main
from raynet.index import find_data_root, read_index
from raynet.run_info import git_commit
from raynet.run_official import main as official_main
from raynet.splits import DEV_FRACTION, DEV_SEED, make_dev_split, save_terrains, terrain_groups
from raynet.train import main as train_main

REPO = Path(__file__).resolve().parents[2]
DEFAULT_RUNS = ("E4_58_s0", "E3_58_s0", "E5a_58_s0", "E4_415_s0")
DEFAULT_TERRAIN = "/content/drive/MyDrive/raynet/data/terrain"
DEFAULT_RESULTS_ZIP = "/content/drive/MyDrive/raynet-crc/raynet_results.zip"
RUN_CONFIG = {
    "E4_58_s0": "e4_raynet_58.yaml",
    "E3_58_s0": "e3_residual_58.yaml",
    "E5a_58_s0": "e5a_noscan_58.yaml",
    "E4_415_s0": "e4_raynet_415.yaml",
    "E3_415_s0": "e3_residual_415.yaml",
    "E2_58_s0": "e2_unet_58.yaml",
}
PRIOR_MODELS = ("e1", "e1b")
BANDS = ("58", "415")
SPLITS = ("dev", "val")
OFFICIAL_URL = "https://github.com/anderspearson206/lunar-radiomap-challenge"
OFFICIAL_COMMIT = "fa3ef9b"
TIME_MESSAGE = "stopped for time; run the same command again in a new session"


class StageSkipped(Exception):
    """The stage did not run and should be tried again next time. Not a failure."""


@dataclass
class Stage:
    """One pipeline step. `trains` is true when starting it spends GPU hours."""

    name: str
    trains: bool = False
    available: bool = True

    def done(self, ctx: Context) -> bool:
        """True when this stage's output is already on disk."""
        return False

    def run(self, ctx: Context) -> None:
        """Do the work. Raise to fail the pipeline."""
        raise NotImplementedError(self.name)


@dataclass
class Context:
    """Paths and the clock for one pipeline process."""

    work: Path
    data: Path | None
    repo: Path
    max_hours: float
    started: float
    terrain: str = DEFAULT_TERRAIN
    results_zip: str = DEFAULT_RESULTS_ZIP
    decision_terrains: int | None = None
    decision_sites: int | None = None

    def hours(self) -> float:
        """Hours since this process started."""
        return (time.monotonic() - self.started) / 3600.0

    @property
    def device(self) -> str:
        """cuda when this machine has a GPU, otherwise cpu."""
        return "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def dev_file(self) -> Path:
        """Dev terrain list written under the work folder."""
        return self.work / "splits" / "dev_terrains.txt"

    @property
    def coeffs(self) -> Path:
        """E1b fit written under the work folder."""
        return self.work / "results" / "e1b_coeffs.json"


def prepare_data(drive_zip: Path | str, local_dir: Path | str = "/content/data") -> Path:
    """Copy a Drive zip onto local disk, unpack it, and return the data root.

    If metadata.json is already under local_dir, the zip is left alone.
    """
    local = Path(local_dir)
    if _has_metadata(local):
        return find_data_root(local)
    source = Path(drive_zip)
    if not source.is_file():
        raise FileNotFoundError(f"missing data zip {source}")
    local.mkdir(parents=True, exist_ok=True)
    parent = Path("/content") if local == Path("/content/data") else local
    parent.mkdir(parents=True, exist_ok=True)
    copied = parent / source.name
    made_copy = copied.resolve() != source.resolve()
    if made_copy:
        shutil.copy2(source, copied)
    else:
        copied = source
    with zipfile.ZipFile(copied) as archive:
        archive.extractall(local)
    if made_copy and copied.is_file():
        copied.unlink()
    return find_data_root(local)


def _has_metadata(path: Path) -> bool:
    """True when path or a sub-folder already holds metadata.json."""
    if (path / "metadata.json").is_file():
        return True
    return path.is_dir() and any(path.rglob("metadata.json"))


def _stamp() -> str:
    """UTC time used on status lines."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_status(ctx: Context, kind: str, name: str, detail: str = "") -> None:
    """Append one UTC line to status.txt and print it."""
    line = f"{_stamp()} {kind} {name}"
    if detail:
        line = f"{line}: {detail}"
    print(line, flush=True)
    path = ctx.work / "status.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


class EnvStage(Stage):
    """Print the GPU, torch, and the bundle commit. It runs every time."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("env")

    def run(self, ctx: Context) -> None:
        """Print the environment. There is no output file."""
        print(f"torch {torch.__version__}")
        cuda = torch.cuda.is_available()
        print(f"cuda {cuda} build {torch.version.cuda}")
        if cuda:
            print(f"gpu {torch.cuda.get_device_name(0)}")
        else:
            print("gpu none")
        print(f"commit {bundle_commit(ctx.repo)}")


class CheckDataStage(Stage):
    """Run check_data on 500 maps and keep the report."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("check_data")

    def done(self, ctx: Context) -> bool:
        """True when the saved report ends in PASS."""
        path = ctx.work / "results" / "check_data.txt"
        if not path.is_file():
            return False
        return "RESULT: PASS" in path.read_text(encoding="utf-8")

    def run(self, ctx: Context) -> None:
        """Write results/check_data.txt. Fail when the checker does."""
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = check_main(["--root", str(ctx.data), "--max-samples", "500"])
        text = buffer.getvalue()
        print(text, end="" if text.endswith("\n") else "\n")
        path = ctx.work / "results" / "check_data.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if code != 0 or "RESULT: PASS" not in text:
            raise RuntimeError("check_data did not pass")


class DevSplitStage(Stage):
    """Write the dev terrain list under the work folder and into the code tree."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("dev_split")

    def done(self, ctx: Context) -> bool:
        """True when work/splits/dev_terrains.txt exists."""
        return ctx.dev_file.is_file()

    def run(self, ctx: Context) -> None:
        """Same split as scripts/make_dev_split.py, seed 0."""
        rows = read_index(find_data_root(ctx.data) / "train_index.csv")
        ids = make_dev_split(rows)
        groups = terrain_groups(rows)
        counts = Counter(row["terrain_id"] for row in rows)
        lines = [f"Dev split: fraction {DEV_FRACTION}, seed {DEV_SEED}."]
        total = 0
        for name in ("multi", "single"):
            chosen = [terrain_id for terrain_id in ids if groups[terrain_id] == name]
            maps = sum(counts[terrain_id] for terrain_id in chosen)
            total += maps
            lines.append(f"{name}: {len(chosen)} terrains, {maps} maps")
        lines.append(f"maps per band: {total}")
        save_terrains(ctx.dev_file, ids, "\n".join(lines))
        code_copy = ctx.repo / "splits" / "dev_terrains.txt"
        code_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ctx.dev_file, code_copy)
        print(f"wrote {ctx.dev_file} and {code_copy}")


class CalibrateStage(Stage):
    """Fit E1b on the dev split. The json lands in the work folder."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("calibrate")

    def done(self, ctx: Context) -> bool:
        """True when the coefficient file exists."""
        return ctx.coeffs.is_file()

    def run(self, ctx: Context) -> None:
        """Call raynet.calibrate. Paths point at the work folder."""
        code = calibrate_main(
            [
                "--data-root",
                str(ctx.data),
                "--dev-file",
                str(ctx.dev_file),
                "--out",
                str(ctx.coeffs),
                "--device",
                ctx.device,
            ]
        )
        if code != 0:
            raise RuntimeError(f"calibrate exited {code}")


class EvalPriorsStage(Stage):
    """E1 and E1b, both bands, dev and val. Eight summary files."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("eval_priors")

    def done(self, ctx: Context) -> bool:
        """True when all eight summaries exist."""
        paths = [
            _summary(ctx, f"{model}_{band}", split)
            for model in PRIOR_MODELS
            for band in BANDS
            for split in SPLITS
        ]
        return all(path.is_file() for path in paths)

    def run(self, ctx: Context) -> None:
        """Evaluate each prior. A summary that already exists is left in place."""
        for model in PRIOR_MODELS:
            for band in BANDS:
                for split in SPLITS:
                    _eval_prior(ctx, model, band, split)


class SmokeStage(Stage):
    """Three batches of E4, one epoch, into a scratch folder."""

    def __init__(self) -> None:
        """Name the stage. This one trains."""
        super().__init__("smoke", trains=True)

    def done(self, ctx: Context) -> bool:
        """True when results/smoke_ok.txt exists."""
        return (ctx.work / "results" / "smoke_ok.txt").is_file()

    def run(self, ctx: Context) -> None:
        """Train E4 for one short epoch, then mark the smoke test done.

        A half-written smoke folder makes train.py exit 2 ("already exists"),
        so the folder is removed before the run starts.
        """
        shutil.rmtree(ctx.work / "smoke_run", ignore_errors=True)
        code = _train(
            ctx,
            "E4_58_s0",
            ctx.work / "smoke_run",
            extra=[
                "--epochs",
                "1",
                "--limit-batches",
                "3",
                "--dev-max-batches",
                "2",
                "--run-name",
                "smoke",
            ],
        )
        if code != 0:
            raise RuntimeError(f"smoke train exited {code}")
        path = ctx.work / "results" / "smoke_ok.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("ok\n", encoding="utf-8")


class TrainRunStage(Stage):
    """One configured run, resumed from last.pt when it exists."""

    def __init__(self, run_name: str) -> None:
        """Name the stage train:<run>."""
        super().__init__(f"train:{run_name}", trains=True)
        self.run_name = run_name

    def done(self, ctx: Context) -> bool:
        """True when the run folder contains DONE."""
        return (ctx.work / "runs" / self.run_name / "DONE").is_file()

    def run(self, ctx: Context) -> None:
        """Train with the work-folder dev file and coefficients."""
        code = _train(ctx, self.run_name, ctx.work / "runs", extra=["--resume", "auto"])
        if code != 0:
            raise RuntimeError(f"train exited {code}")


class EvalRunStage(Stage):
    """Dev and val evaluation of one run's last.pt."""

    def __init__(self, run_name: str) -> None:
        """Name the stage eval:<run>."""
        super().__init__(f"eval:{run_name}")
        self.run_name = run_name

    def done(self, ctx: Context) -> bool:
        """True when the val summary exists."""
        return _summary(ctx, self.run_name, "val").is_file()

    def run(self, ctx: Context) -> None:
        """Evaluate dev, then val. A split that already has a summary is skipped."""
        run_dir = ctx.work / "runs" / self.run_name
        out = ctx.work / "results" / "eval" / self.run_name
        for split in SPLITS:
            if _summary(ctx, self.run_name, split).is_file():
                continue
            code = evaluate_main(
                [
                    "--data-root",
                    str(ctx.data),
                    "--split",
                    split,
                    "--run",
                    str(run_dir),
                    "--out",
                    str(out),
                    "--dev-file",
                    str(ctx.dev_file),
                    "--device",
                    ctx.device,
                ]
            )
            if code != 0:
                raise RuntimeError(f"evaluate {split} exited {code}")


def _checkpoint_epoch(path: Path) -> int | None:
    """Epoch stored in an official checkpoint, or None when the file is absent."""
    if not path.is_file():
        return None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    if "epoch" not in payload:
        return None
    return int(payload["epoch"])


def first_u_done(out: Path) -> bool:
    """True when firstU finished 12 epochs (epoch 11) or secondU already has a checkpoint.

    A finished official run rewrites summary.json with "best inf". Do not call it again.
    """
    if (out / "radiownet_58_masked_secondU_last.pt").is_file():
        return True
    return _checkpoint_epoch(out / "radiownet_58_masked_firstU_last.pt") == 11


def second_u_done(out: Path) -> bool:
    """True when secondU finished 4 epochs (the saved epoch is 3)."""
    return _checkpoint_epoch(out / "radiownet_58_masked_secondU_last.pt") == 3


class E0Stage(Stage):
    """Clone the official repo, train both phases, and evaluate the second."""

    def __init__(self) -> None:
        """Name the stage. This one trains."""
        super().__init__("e0", trains=True)

    def done(self, ctx: Context) -> bool:
        """True when the E0 val summary exists."""
        return _summary(ctx, "E0_58_s0", "val").is_file()

    def run(self, ctx: Context) -> None:
        """Stage 1 is 12 epochs, stage 2 is 4, both with resume auto."""
        repo = _clone_official(ctx.work / "official" / "repo")
        out = ctx.work / "official" / "runs"
        common = [
            "--official",
            str(repo),
            "--dev-file",
            str(ctx.dev_file),
            "--",
            "--data-root",
            str(ctx.data),
            "--band",
            "58",
            "--loss",
            "masked",
            "--seed",
            "0",
            "--resume",
            "auto",
            "--panels",
            "0",
            "--num-workers",
            "2",
            "--device",
            ctx.device,
            "--out",
            str(out),
        ]
        if first_u_done(out):
            print("skip firstU: checkpoint already finished")
        else:
            code = official_main([*common, "--phase", "firstU", "--epochs", "12"])
            if code != 0:
                raise RuntimeError(f"official stage 1 exited {code}")
        init = out / "radiownet_58_masked_firstU_last.pt"
        if second_u_done(out):
            print("skip secondU: checkpoint already finished")
        else:
            code = official_main(
                [*common, "--phase", "secondU", "--epochs", "4", "--init-from", str(init)]
            )
            if code != 0:
                raise RuntimeError(f"official stage 2 exited {code}")
        ckpt = out / "radiownet_58_masked_secondU_last.pt"
        dest = ctx.work / "results" / "eval" / "E0_58_s0"
        for split in SPLITS:
            if (dest / f"{split}_summary.json").is_file():
                continue
            code = evaluate_main(
                [
                    "--data-root",
                    str(ctx.data),
                    "--split",
                    split,
                    "--official",
                    str(ckpt),
                    "--official-repo",
                    str(repo),
                    "--band",
                    "58",
                    "--out",
                    str(dest),
                    "--dev-file",
                    str(ctx.dev_file),
                    "--device",
                    ctx.device,
                ]
            )
            if code != 0:
                raise RuntimeError(f"official eval {split} exited {code}")


class AnalysisStage(Stage):
    """Tables, hypothesis tests, figures, and a timing file. Missing runs stay TBD."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("analysis")

    def done(self, ctx: Context) -> bool:
        """True when the report files exist."""
        results = ctx.work / "results"
        needed = ("results.md", "hypotheses.md", "timing.json")
        return all((results / name).is_file() for name in needed)

    def run(self, ctx: Context) -> None:
        """Read eval summaries and per-map CSVs. Do not invent a missing number."""
        from raynet.figures import write_figures
        from raynet.hypotheses import write_report as write_hypotheses
        from raynet.results_table import write_results
        from raynet.timing import write_timing

        results = ctx.work / "results"
        eval_dir = results / "eval"
        write_timing(ctx.work / "runs", results / "timing.json", ctx.work / "models")
        write_results(eval_dir, results / "results.md", ctx.repo / "README.md")
        write_hypotheses(eval_dir, results / "hypotheses.md", results / "timing.json")
        write_figures(eval_dir, results / "figures", ctx.work / "runs")


class ExportStage(Stage):
    """ONNX for the two E4 runs, plus priors when the coefficient file exists."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("export")

    def done(self, ctx: Context) -> bool:
        """True when both RayNet files passed the parity check and the times are measured."""
        from raynet.export_onnx import passed_parity

        models = ctx.work / "models"
        if not all(passed_parity(models / f"raynet_{band}.onnx") for band in BANDS):
            return False
        return _onnx_timed(ctx)

    def run(self, ctx: Context) -> None:
        """Export last.pt. A missing checkpoint fails the stage instead of writing a fake file."""
        from raynet.export_onnx import export_prior, export_run, passed_parity

        models = ctx.work / "models"
        models.mkdir(parents=True, exist_ok=True)
        jobs = (("E4_58_s0", "raynet_58.onnx"), ("E4_415_s0", "raynet_415.onnx"))
        for run_name, filename in jobs:
            run_dir = ctx.work / "runs" / run_name
            if passed_parity(models / filename):
                continue
            if not (run_dir / "last.pt").is_file():
                raise RuntimeError(f"missing {run_dir / 'last.pt'}")
            export_run(
                run_dir,
                models / filename,
                data_root=ctx.data,
                dev_file=ctx.dev_file,
                results_dir=ctx.work / "results",
            )
        if ctx.coeffs.is_file():
            for band in BANDS:
                if passed_parity(models / f"prior_{band}.onnx"):
                    continue
                export_prior(
                    band,
                    ctx.coeffs,
                    models / f"prior_{band}.onnx",
                    data_root=ctx.data,
                    dev_file=ctx.dev_file,
                    results_dir=ctx.work / "results",
                )
        from raynet.hypotheses import write_report
        from raynet.timing import add_onnx_times

        results = ctx.work / "results"
        add_onnx_times(results / "timing.json", models)
        write_report(results / "eval", results / "hypotheses.md", results / "timing.json")


def _onnx_timed(ctx: Context) -> bool:
    """True when both E4 ONNX clocks are already in timing.json."""
    path = ctx.work / "results" / "timing.json"
    if not path.is_file():
        return False
    import json

    payload = json.loads(path.read_text(encoding="utf-8"))
    runs = payload.get("runs", {})
    for name in ("E4_58_s0", "E4_415_s0"):
        if runs.get(name, {}).get("onnx_cpu_s") is None:
            return False
    return True


class DecisionStage(Stage):
    """Regret of TX-picking rules on dev terrains that have 51 sites."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("decision")

    def done(self, ctx: Context) -> bool:
        """True when the dev report exists."""
        return (ctx.work / "results" / "decision_dev.md").is_file()

    def run(self, ctx: Context) -> None:
        """Score the runs that are on disk. A missing checkpoint is left out of the table."""
        from raynet.decision_eval import write_decision

        runs = [ctx.work / "runs" / name for name in ("E4_58_s0", "E3_58_s0", "E5a_58_s0")]
        write_decision(
            ctx.data,
            ctx.work / "results",
            split="dev",
            dev_file=ctx.dev_file,
            band="58",
            runs=runs,
            coeffs=ctx.coeffs,
            max_terrains=ctx.decision_terrains,
            max_sites=ctx.decision_sites,
            device=ctx.device,
        )


class TerrainStage(Stage):
    """Demo windows from LOLA. A missing folder is skipped, not failed."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("terrain")

    def done(self, ctx: Context) -> bool:
        """True when the gap note has been written."""
        return (ctx.work / "results" / "terrain_gap.md").is_file()

    def run(self, ctx: Context) -> None:
        """Read --terrain. No GeoTIFF means try again next session."""
        folder = Path(ctx.terrain)
        found = list(folder.glob("*.tif")) if folder.is_dir() else []
        if not found:
            raise StageSkipped(
                f"no GeoTIFF in {folder}. Put Site01 and Site04 LOLA files there, or pass --terrain"
            )
        from raynet.demos import write_terrain_outputs

        write_terrain_outputs(folder, ctx.work / "results", data_root=ctx.data, device=ctx.device)


class WebAssetsStage(Stage):
    """Files the website will publish. Missing inputs are listed in index.json."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("web_assets")

    def done(self, ctx: Context) -> bool:
        """True when index.json exists."""
        return (ctx.work / "web_assets" / "index.json").is_file()

    def run(self, ctx: Context) -> None:
        """Copy what is already in the work folder."""
        from raynet.web_assets import build_web_assets

        build_web_assets(ctx.work)


class PackageStage(Stage):
    """Zip results for the laptop. last.pt stays in the work folder."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("package")

    def done(self, ctx: Context) -> bool:
        """True when the results zip is already at the destination or in the work folder."""
        return Path(ctx.results_zip).is_file() or (ctx.work / "raynet_results.zip").is_file()

    def run(self, ctx: Context) -> None:
        """Write the zip. A Colab path on Windows falls back to the work folder."""
        from raynet.package import build_results_zip

        dest = _results_dest(ctx)
        build_results_zip(ctx.work, dest)
        print(f"wrote {dest}")


def _results_dest(ctx: Context) -> Path:
    """Where the results zip goes. The default path is a Colab path."""
    dest = Path(ctx.results_zip)
    if dest.as_posix().startswith("/content") and not Path("/content").is_dir():
        fallback = ctx.work / "raynet_results.zip"
        print(f"cannot write {dest}; writing {fallback}")
        return fallback
    dest.parent.mkdir(parents=True, exist_ok=True)
    return dest


def planned_stages(runs: list[str]) -> list[Stage]:
    """Stages in run order. Train and eval of one run sit next to each other."""
    stages: list[Stage] = [
        EnvStage(),
        CheckDataStage(),
        DevSplitStage(),
        CalibrateStage(),
        EvalPriorsStage(),
        SmokeStage(),
    ]
    for run_name in runs:
        if run_name not in RUN_CONFIG:
            known = ", ".join(RUN_CONFIG)
            raise ValueError(f"unknown run {run_name}. Known runs: {known}")
        stages.append(TrainRunStage(run_name))
        stages.append(EvalRunStage(run_name))
    stages.append(E0Stage())
    stages.append(AnalysisStage())
    stages.append(DecisionStage())
    stages.append(ExportStage())
    stages.append(TerrainStage())
    stages.append(WebAssetsStage())
    stages.append(PackageStage())
    return stages


def bundle_commit(repo: Path) -> str:
    """Commit from BUNDLE_INFO.json when the code came from a bundle, else git."""
    for path in (repo / "BUNDLE_INFO.json", Path("BUNDLE_INFO.json")):
        if path.is_file():
            import json

            return str(json.loads(path.read_text(encoding="utf-8")).get("commit", "unknown"))
    return git_commit(repo)


def _summary(ctx: Context, name: str, split: str) -> Path:
    """Path of one evaluation summary."""
    return ctx.work / "results" / "eval" / name / f"{split}_summary.json"


def _eval_prior(ctx: Context, model: str, band: str, split: str) -> None:
    """Evaluate one prior on one split unless that summary is already there."""
    if _summary(ctx, f"{model}_{band}", split).is_file():
        return
    out = ctx.work / "results" / "eval" / f"{model}_{band}"
    code = evaluate_main(
        [
            "--data-root",
            str(ctx.data),
            "--split",
            split,
            "--model",
            model,
            "--band",
            band,
            "--out",
            str(out),
            "--dev-file",
            str(ctx.dev_file),
            "--coeffs",
            str(ctx.coeffs),
            "--device",
            ctx.device,
        ]
    )
    if code != 0:
        raise RuntimeError(f"evaluate {model} {band} {split} exited {code}")


def _train(ctx: Context, run_name: str, out: Path, extra: list[str]) -> int:
    """Train one config. Dev file and coefficients are the work-folder copies."""
    config = ctx.repo / "configs" / RUN_CONFIG[run_name]
    return train_main(
        [
            "--config",
            str(config),
            "--data-root",
            str(ctx.data),
            "--out",
            str(out),
            "--device",
            ctx.device,
            "--num-workers",
            "2",
            "--dev-file",
            str(ctx.dev_file),
            "--e1b-coeffs",
            str(ctx.coeffs),
            *extra,
        ]
    )


def _clone_official(dest: Path) -> Path:
    """Clone the official repo and check out the pinned commit."""
    import subprocess

    if (dest / "train.py").is_file():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.rmtree(dest)
    subprocess.run(
        ["git", "clone", OFFICIAL_URL, str(dest)],
        check=True,
        timeout=600,
    )
    subprocess.run(
        ["git", "-C", str(dest), "checkout", OFFICIAL_COMMIT],
        check=True,
        timeout=120,
    )
    return dest


def _select(stages: list[Stage], requested: str | None) -> list[Stage]:
    """`all` keeps every stage. A comma list keeps those names, in plan order."""
    if requested in (None, "", "all"):
        return stages
    wanted = [part.strip() for part in requested.split(",") if part.strip()]
    by_name = {stage.name: stage for stage in stages}
    missing = [name for name in wanted if name not in by_name]
    if missing:
        raise ValueError(f"unknown stage {missing[0]}")
    return [by_name[name] for name in wanted]


def list_stages(ctx: Context, stages: list[Stage]) -> None:
    """Print done, not done, or not available for every stage."""
    for stage in stages:
        if not stage.available:
            state = "not available"
        elif stage.name == "env":
            state = "always"
        elif stage.done(ctx):
            state = "done"
        else:
            state = "not done"
        print(f"{stage.name}: {state}")


def execute(ctx: Context, stages: list[Stage]) -> int:
    """Run the stages. A failure stops the pipeline. A time limit skips new training."""
    for stage in stages:
        if not stage.available:
            log_status(ctx, "SKIP", stage.name, "not available")
            continue
        if stage.name != "env" and stage.done(ctx):
            log_status(ctx, "SKIP", stage.name)
            continue
        if stage.trains and ctx.hours() >= ctx.max_hours:
            print(TIME_MESSAGE)
            log_status(ctx, "STOP", stage.name, TIME_MESSAGE)
            return 0
        log_status(ctx, "START", stage.name)
        try:
            stage.run(ctx)
        except StageSkipped as exc:
            log_status(ctx, "SKIP", stage.name, str(exc))
            continue
        except Exception as exc:
            log_status(ctx, "FAIL", stage.name, str(exc))
            return 1
        log_status(ctx, "DONE", stage.name)
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry. Returns 0 when the run stops cleanly, 1 after FAIL."""
    parser = argparse.ArgumentParser(description="Run the RayNet Colab pipeline.")
    parser.add_argument("--work", required=True)
    parser.add_argument("--data", default=None)
    parser.add_argument("--data-zip", default=None)
    parser.add_argument("--plan", choices=("main", "large", "true"), default="main")
    parser.add_argument("--stages", default="all")
    parser.add_argument("--runs", default=",".join(DEFAULT_RUNS))
    parser.add_argument("--max-hours", type=float, default=11.0)
    parser.add_argument("--terrain", default=DEFAULT_TERRAIN)
    parser.add_argument("--results-zip", default=DEFAULT_RESULTS_ZIP)
    parser.add_argument("--decision-terrains", type=int, default=None)
    parser.add_argument("--decision-sites", type=int, default=None)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args(argv)
    runs = [part.strip() for part in args.runs.split(",") if part.strip()]
    try:
        if args.plan == "large":
            from raynet.pipeline_large import large_stages

            planned = large_stages()
        elif args.plan == "true":
            from raynet.pipeline_true import true_stages

            planned = true_stages()
        else:
            planned = planned_stages(runs)
        stages = _select(planned, args.stages)
    except ValueError as exc:
        print(exc)
        return 2
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    data: Path | None = None
    if args.list and args.data is None and args.data_zip is None:
        data = None
    elif args.data_zip:
        data = prepare_data(args.data_zip)
    elif args.data:
        data = find_data_root(args.data)
    else:
        print("pass --data or --data-zip")
        return 2
    ctx = Context(
        work=work,
        data=data,
        repo=REPO,
        max_hours=args.max_hours,
        started=time.monotonic(),
        terrain=args.terrain,
        results_zip=args.results_zip,
        decision_terrains=args.decision_terrains,
        decision_sites=args.decision_sites,
    )
    if args.list:
        list_stages(ctx, stages)
        return 0
    if ctx.data is None:
        print("pass --data or --data-zip")
        return 2
    return execute(ctx, stages)


if __name__ == "__main__":
    raise SystemExit(main())
