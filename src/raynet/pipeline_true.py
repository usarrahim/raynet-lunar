"""Third training plan: every model again, with the true TX height and position.

The rules are fixed in DECISIONS.md (2026-12-24, "True TX") before any of these runs start.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from raynet.calibrate import main as calibrate_main
from raynet.evaluate import main as evaluate_main
from raynet.hypotheses import evaluate_pair, render
from raynet.pipeline import (
    BANDS,
    RUN_CONFIG,
    SPLITS,
    Context,
    EnvStage,
    EvalRunStage,
    PackageStage,
    Stage,
    TrainRunStage,
    _summary,
    _train,
)

RUNS = {
    "E4T_58_s0": "e4t_58.yaml",
    "E3T_58_s0": "e3t_58.yaml",
    "E4T_415_s0": "e4t_415.yaml",
    "E3T_415_s0": "e3t_415.yaml",
    "E4X_58_s0": "e4x_58.yaml",
    "E4X_415_s0": "e4x_415.yaml",
}
PAIRS = (
    ("H6", "E4_58_s0", "E4T_58_s0", 0.5),
    ("H7", "E3T_58_s0", "E4T_58_s0", None),
    ("H8", "E4T_58_s0", "E4X_58_s0", None),
)
HEIGHT_FILES = ("train_tx_heights.csv", "val_tx_heights.csv")
UPLOADS = Path("/content")  # giris.sh puts new files here


def _coeffs(ctx: Context) -> Path:
    """E1b fit with the true TX. The first fit stays in its own file."""
    return ctx.work / "results" / "e1b_true_coeffs.json"


class HeightsStage(Stage):
    """Put the TX height files next to the data. A copy stays in the work folder."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("tx_heights")

    def done(self, ctx: Context) -> bool:
        """True when this machine already has both files."""
        return ctx.data is not None and all((ctx.data / name).is_file() for name in HEIGHT_FILES)

    def run(self, ctx: Context) -> None:
        """Take each file from the work folder, or from the first upload."""
        store = ctx.work / "tx_heights"
        store.mkdir(parents=True, exist_ok=True)
        for name in HEIGHT_FILES:
            if not (store / name).is_file():
                shutil.copy2(UPLOADS / name, store / name)
            shutil.copy2(store / name, ctx.data / name)


class PriorStage(Stage):
    """Fit E1b on dev with the true TX, then evaluate it on dev and val."""

    def __init__(self) -> None:
        """Name the stage."""
        super().__init__("prior_true")

    def done(self, ctx: Context) -> bool:
        """True when all four summaries exist."""
        return all(_summary(ctx, f"e1b_true_{b}", s).is_file() for b in BANDS for s in SPLITS)

    def run(self, ctx: Context) -> None:
        """Same fit and same evaluation as the first round."""
        common = ["--data-root", str(ctx.data), "--dev-file", str(ctx.dev_file), "--tx-height"]
        common += ["--device", ctx.device]
        if calibrate_main([*common, "--out", str(_coeffs(ctx))]) != 0:
            raise RuntimeError("calibrate failed")
        for band in BANDS:
            out = ctx.work / "results" / "eval" / f"e1b_true_{band}"
            for split in SPLITS:
                args = ["--model", "e1b", "--band", band, "--split", split, "--out", str(out)]
                if evaluate_main([*common, *args, "--coeffs", str(_coeffs(ctx))]) != 0:
                    raise RuntimeError(f"evaluate prior {band} {split} failed")


class TrainTrueStage(TrainRunStage):
    """One run on top of the new prior."""

    def run(self, ctx: Context) -> None:
        """The last --e1b-coeffs wins, so the new fit replaces the first one."""
        extra = ["--resume", "auto", "--e1b-coeffs", str(_coeffs(ctx))]
        code = _train(ctx, self.run_name, ctx.work / "runs", extra=extra)
        if code != 0:
            raise RuntimeError(f"train exited {code}")


class ReportStage(Stage):
    """H6, H7, H8 on val. It runs again until the last claim is known."""

    def __init__(self, name: str) -> None:
        """Name the stage."""
        super().__init__(name)

    def run(self, ctx: Context) -> None:
        """A pair whose runs are not finished stays TBD."""
        results = ctx.work / "results"
        claims = {
            name: evaluate_pair(results / "eval", base, new, "val", effect)
            for name, base, new, effect in PAIRS
        }
        text = render(claims, tuple(claims))
        text += "\nH6 passes when E4T is at least 0.5 dB better than E4 and p is below 0.05."
        text += "\nH7 passes when E4T is better than E3T with p below 0.05."
        text += "\nH8 passes when E4X is better than E4T with p below 0.05.\n"
        body = json.dumps(claims, indent=2) + "\n"
        (results / "hypotheses_true.json").write_text(body, encoding="utf-8")
        (results / "hypotheses_true.md").write_text(text, encoding="utf-8")


def true_stages() -> list[Stage]:
    """The stages of this plan, in order. The report is written after the small runs too."""
    RUN_CONFIG.update(RUNS)
    stages: list[Stage] = [EnvStage(), HeightsStage(), PriorStage()]
    for name in RUNS:
        stages += [TrainTrueStage(name), EvalRunStage(name)]
        if name == "E3T_58_s0":
            stages.append(ReportStage("report_small"))
    return [*stages, ReportStage("report_true"), PackageStage()]
