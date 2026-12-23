"""Second training plan: faster ONNX, two pilots, RayNet-L, and its partner without rays.

The rules are fixed in DECISIONS.md (2026-12-23, "RayNet-L") before any of these runs start.
Pilots are compared on dev only. Val is opened once per final model.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch

from raynet.hypotheses import evaluate_pair, render
from raynet.pipeline import (
    RUN_CONFIG,
    Context,
    EnvStage,
    EvalRunStage,
    PackageStage,
    Stage,
    TrainRunStage,
    _train,
)

PILOTS = {"wide": "e4l_wide_58.yaml", "wide_rays": "e4l_wide_rays_58.yaml"}
PILOT_EPOCHS = 4
MIN_GAIN_DB = 0.03  # the slower candidate must win by this much on dev
LARGE, PARTNER, SMALL = "E4L_58_s0", "E3L_58_s0", "E4_58_s0"
LARGE_PAIRS = (("H4", SMALL, LARGE, 0.3), ("H5", PARTNER, LARGE, None))


def _pilot_file(ctx: Context) -> Path:
    """Where the choice is stored. It is written once and never changed."""
    return ctx.work / "results" / "pilot.json"


class SpeedStage(Stage):
    """Export E4 again without the double physics, and measure H3 again."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("speed")

    def done(self, ctx: Context) -> bool:
        """True when the new times are written."""
        return (ctx.work / "results" / "speed_ok.txt").is_file()

    def run(self, ctx: Context) -> None:
        """Same weights and same parity rule. The first times and report are kept."""
        from raynet.export_onnx import export_run
        from raynet.hypotheses import write_report
        from raynet.timing import add_onnx_times

        results, models = ctx.work / "results", ctx.work / "models"
        for old, kept in (
            ("timing.json", "timing_double_physics.json"),
            ("hypotheses.md", "hypotheses_first.md"),
        ):
            if not (results / kept).is_file():
                shutil.copy2(results / old, results / kept)
        for name, filename in ((SMALL, "raynet_58.onnx"), ("E4_415_s0", "raynet_415.onnx")):
            export_run(
                ctx.work / "runs" / name,
                models / filename,
                data_root=ctx.data,
                dev_file=ctx.dev_file,
                results_dir=results,
            )
        times = add_onnx_times(results / "timing.json", models)["runs"]
        write_report(results / "eval", results / "hypotheses.md", results / "timing.json")
        print(f"ONNX CPU seconds: {times[SMALL]['onnx_cpu_s']:.3f}")
        (results / "speed_ok.txt").write_text("ok\n", encoding="utf-8")


class PilotStage(Stage):
    """Train one candidate for a few epochs."""

    def __init__(self, name: str) -> None:
        """Name the stage pilot:<name>."""
        super().__init__(f"pilot:{name}", trains=True)
        self.pilot = name

    def folder(self, ctx: Context) -> Path:
        """Run folder of this pilot."""
        return ctx.work / "pilots" / self.pilot

    def done(self, ctx: Context) -> bool:
        """True when it finished, did not fit on the GPU, or the choice is already made."""
        folder = self.folder(ctx)
        marks = (folder / "DONE", folder / "OUT_OF_MEMORY", _pilot_file(ctx))
        return any(path.is_file() for path in marks)

    def run(self, ctx: Context) -> None:
        """A candidate that does not fit in GPU memory is out. It does not stop the pipeline."""
        RUN_CONFIG[self.name] = PILOTS[self.pilot]
        extra = ["--epochs", str(PILOT_EPOCHS), "--run-name", self.pilot, "--resume", "auto"]
        try:
            code = _train(ctx, self.name, ctx.work / "pilots", extra=extra)
        except torch.cuda.OutOfMemoryError:
            self.folder(ctx).mkdir(parents=True, exist_ok=True)
            (self.folder(ctx) / "OUT_OF_MEMORY").write_text("yes\n", encoding="utf-8")
            print(f"{self.pilot} does not fit on this GPU")
            code = 0
        torch.cuda.empty_cache()
        if code != 0:
            raise RuntimeError(f"pilot exited {code}")


def choose(dev_rmse: dict[str, float | None]) -> str:
    """`wide_rays` only when it is at least MIN_GAIN_DB better. None means it did not fit."""
    wide, rays = dev_rmse["wide"], dev_rmse["wide_rays"]
    if wide is None and rays is None:
        raise RuntimeError("no candidate fits on this GPU")
    if wide is None:
        return "wide_rays"
    if rays is None:
        return "wide"
    return "wide_rays" if wide - rays >= MIN_GAIN_DB else "wide"


class ChooseStage(Stage):
    """Pick the RayNet-L config from the pilots, on dev."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("choose")

    def done(self, ctx: Context) -> bool:
        """True when the choice is stored."""
        return _pilot_file(ctx).is_file()

    def run(self, ctx: Context) -> None:
        """Read the two summaries and store the choice."""
        summaries = {}
        for name in PILOTS:
            path = ctx.work / "pilots" / name / "summary.json"
            is_file = path.is_file()
            summaries[name] = json.loads(path.read_text(encoding="utf-8")) if is_file else None
        dev = {name: row and row["final_dev_rmse_db"] for name, row in summaries.items()}
        payload = {
            "epochs": PILOT_EPOCHS,
            "min_gain_db": MIN_GAIN_DB,
            "dev_rmse_db": dev,
            "chosen": choose(dev),
            "summaries": summaries,
        }
        _pilot_file(ctx).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"pilots {dev}, chosen {payload['chosen']}")


class TrainLargeStage(TrainRunStage):
    """RayNet-L with the chosen config."""

    def run(self, ctx: Context) -> None:
        """The stored choice names the config, so a resumed run uses the same one."""
        chosen = json.loads(_pilot_file(ctx).read_text(encoding="utf-8"))["chosen"]
        RUN_CONFIG[LARGE] = PILOTS[chosen]
        super().run(ctx)


class LargeReportStage(Stage):
    """H4 and H5 on val."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("large_report")

    def done(self, ctx: Context) -> bool:
        """True when the report exists."""
        return (ctx.work / "results" / "hypotheses_large.md").is_file()

    def run(self, ctx: Context) -> None:
        """Same tests as H1 and H2b."""
        results = ctx.work / "results"
        claims = {
            name: evaluate_pair(results / "eval", base, new, "val", effect)
            for name, base, new, effect in LARGE_PAIRS
        }
        text = render(claims, tuple(claims))
        text += "\nH4 passes when RayNet-L is at least 0.3 dB better than E4 and p is below 0.05."
        text += "\nH5 passes when RayNet-L is better than E3-L with p below 0.05.\n"
        body = json.dumps(claims, indent=2) + "\n"
        (results / "hypotheses_large.json").write_text(body, encoding="utf-8")
        (results / "hypotheses_large.md").write_text(text, encoding="utf-8")


def large_stages() -> list[Stage]:
    """The stages of this plan, in order."""
    RUN_CONFIG[PARTNER] = "e3l_wide_58.yaml"
    return [
        EnvStage(),
        SpeedStage(),
        *(PilotStage(name) for name in PILOTS),
        ChooseStage(),
        TrainLargeStage(LARGE),
        EvalRunStage(LARGE),
        TrainRunStage(PARTNER),
        EvalRunStage(PARTNER),
        LargeReportStage(),
        PackageStage(),
    ]
