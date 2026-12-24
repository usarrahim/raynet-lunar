"""Evaluate E1 or E1b on the dev or val split.

Trained runs and the official baseline are added in later phases.
Full val evaluation runs on Colab, not on the laptop.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from raynet.data import LunarRMDataset, dihedral_point, make_datasets
from raynet.index import find_data_root
from raynet.metrics import COVERAGE_ACC_DB, MetricAccumulator
from raynet.models.official import load_official
from raynet.models.prior import PriorModel
from raynet.models.wrapper import PathlossNet
from raynet.physics import BAND_HZ, PhysicsFeatures
from raynet.run_info import device_name, git_commit

CSV_COLUMNS = (
    "sample_id",
    "terrain_id",
    "n_valid",
    "rmse_all",
    "rmse_los_core",
    "rmse_nlos_core",
    "rmse_border",
    "sse_los_core",
    "sse_nlos_core",
    "sse_border",
    "coverage_acc",
)


def count_params(model: torch.nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _dihedral_torch(x: torch.Tensor, k: int) -> torch.Tensor:
    """Apply dihedral k to a (B, C, H, W) tensor. Same rule as raynet.data.dihedral."""
    if k >= 4:
        x = torch.flip(x, dims=[-1])
    return torch.rot90(x, k % 4, dims=(-2, -1))


def _undihedral_torch(x: torch.Tensor, k: int) -> torch.Tensor:
    """Undo dihedral k."""
    x = torch.rot90(x, -(k % 4), dims=(-2, -1))
    if k >= 4:
        x = torch.flip(x, dims=[-1])
    return x


def _move_tx(tx: torch.Tensor, k: int, n: int) -> torch.Tensor:
    """Move each TX pixel with dihedral k."""
    moved = []
    for row, col, *rest in tx.detach().cpu().tolist():
        moved.append([*dihedral_point(row, col, k, n), *rest])
    return torch.tensor(moved, dtype=torch.float32, device=tx.device)


def _model_pathloss(
    model: torch.nn.Module,
    height: torch.Tensor,
    tx: torch.Tensor,
    freq_hz: torch.Tensor,
) -> torch.Tensor:
    """Call a prior (height, tx, freq) or a trained net (height, tx)."""
    if model.forward.__code__.co_argcount >= 4:
        return model(height, tx, freq_hz)
    return model(height, tx)


def predict_db(
    model: torch.nn.Module,
    height: torch.Tensor,
    tx: torch.Tensor,
    freq_hz: torch.Tensor,
    tta: bool,
) -> torch.Tensor:
    """Pathloss dB. TTA averages the 8 dihedral views of the prediction."""
    if not tta:
        return _model_pathloss(model, height, tx, freq_hz)
    total = torch.zeros_like(height)
    for k in range(8):
        moved = _move_tx(tx, k, height.shape[-1])
        pred = _model_pathloss(model, _dihedral_torch(height, k), moved, freq_hz)
        total = total + _undihedral_torch(pred, k)
    return total / 8.0


def region_los(
    physics: PhysicsFeatures,
    height: torch.Tensor,
    tx: torch.Tensor,
    freq_hz: torch.Tensor,
) -> torch.Tensor:
    """LoS from PhysicsFeatures (T=720, dr=1), not from the model under test."""
    device_type = height.device.type
    with torch.autocast(device_type=device_type, enabled=False):
        feats = physics(height.float(), tx.float(), freq_hz.float())
    return feats[:, 1:2]


def _cell(n: int, sse: float) -> str:
    """RMSE text for the CSV. Empty when the region has no valid pixels."""
    if n <= 0:
        return ""
    return f"{math.sqrt(sse / n):.6f}"


def _csv_row(sample_id: str, terrain_id: str, sums: dict) -> dict[str, str]:
    """One per-map CSV row from the accumulator sums."""
    acc_key = str(int(COVERAGE_ACC_DB))
    counts = sums["coverage"][acc_key]
    total = counts["tp"] + counts["tn"] + counts["fp"] + counts["fn"]
    accuracy = "" if total == 0 else f"{(counts['tp'] + counts['tn']) / total:.6f}"
    return {
        "sample_id": sample_id,
        "terrain_id": terrain_id,
        "n_valid": str(sums["n"]),
        "rmse_all": _cell(sums["n"], sums["sse"]),
        "rmse_los_core": _cell(
            sums["regions"]["los_core"]["n"],
            sums["regions"]["los_core"]["sse"],
        ),
        "rmse_nlos_core": _cell(
            sums["regions"]["nlos_core"]["n"],
            sums["regions"]["nlos_core"]["sse"],
        ),
        "rmse_border": _cell(sums["regions"]["border"]["n"], sums["regions"]["border"]["sse"]),
        "sse_los_core": f"{sums['regions']['los_core']['sse']:.6f}",
        "sse_nlos_core": f"{sums['regions']['nlos_core']['sse']:.6f}",
        "sse_border": f"{sums['regions']['border']['sse']:.6f}",
        "coverage_acc": accuracy,
    }


def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    freq_hz: float,
    device: str,
    tta: bool,
    max_batches: int | None,
) -> tuple[list[dict[str, str]], dict]:
    """Run the model and return CSV rows plus the pooled summary.

    Region LoS always comes from a fresh PhysicsFeatures grid (T=720, dr=1).
    """
    model = model.to(device)
    model.eval()
    physics = PhysicsFeatures().to(device)
    physics.eval()
    acc = MetricAccumulator()
    rows: list[dict[str, str]] = []
    for step, batch in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        height = batch["height"].to(device)
        tx = batch["tx"].to(device)
        freq = torch.full((height.shape[0],), freq_hz, device=device)
        with torch.no_grad():
            pred = predict_db(model, height, tx, freq, tta)
            los = region_los(physics, height, tx, freq)
        sums = acc.update(pred, batch["pl"].to(device), batch["mask"].to(device), los, tx)
        for sample_id, terrain_id, one in zip(
            batch["sample_id"],
            batch["terrain_id"],
            sums,
            strict=True,
        ):
            rows.append(_csv_row(sample_id, terrain_id, one))
    return rows, acc.summary()


def write_report(out: Path, split: str, rows: list[dict[str, str]], summary: dict) -> None:
    """Write `<split>_per_map.csv` and `<split>_summary.json`."""
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{split}_per_map.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    text = json.dumps(summary, indent=2) + "\n"
    (out / f"{split}_summary.json").write_text(text, encoding="utf-8")


def load_split(
    root: Path, split: str, band: str, dev_file: str, tx_height: bool = False
) -> LunarRMDataset:
    """Val is the val folder. Dev is the train rows listed in the dev file."""
    if split == "val":
        return LunarRMDataset(root, "val", band, tx_height=tx_height)
    return make_datasets(root, band, dev_file, augment=False, tx_height=tx_height)["dev"]


def load_band_hz(root: Path, band: str) -> float:
    """Read the band frequency from metadata.json, with the built-in value as fallback."""
    meta = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    return float(meta.get("bands_hz", BAND_HZ)[band])


def _torch_load(path: Path) -> dict:
    """Load a checkpoint onto CPU."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def build_run(run_dir: Path, device: str) -> tuple[PathlossNet, str]:
    """PathlossNet from last.pt. The band comes from model_config."""
    payload = _torch_load(run_dir / "last.pt")
    model = PathlossNet.from_config(payload["model_config"])
    model.load_state_dict(payload["model"])
    return model.to(device), str(payload["model_config"]["band"])


def run_uses_tx_height(run_dir: Path) -> bool:
    """True when the run was trained with the true TX height and position."""
    config = _torch_load(run_dir / "last.pt").get("config") or {}
    return bool(config.get("data", {}).get("tx_height", False))


def build_prior(kind: str, coeffs_path: Path, band: str) -> PriorModel:
    """E1 has no coefficients. E1b reads the five numbers for this band."""
    if kind == "e1":
        return PriorModel()
    payload = json.loads(coeffs_path.read_text(encoding="utf-8"))
    return PriorModel(coeffs=payload[band]["coeffs"])


def main(argv: list[str] | None = None) -> int:
    """CLI entry. Returns 0 after the report files are written."""
    parser = argparse.ArgumentParser(description="Evaluate a prior on dev or val.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", required=True, choices=("dev", "val"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run", help="Trained run folder (reads last.pt).")
    group.add_argument("--model", choices=("e1", "e1b"))
    group.add_argument("--official", help="Official RadioWNet checkpoint.")
    parser.add_argument("--official-repo", default=None)
    parser.add_argument("--band", choices=("58", "415"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--dev-file", default="splits/dev_terrains.txt")
    parser.add_argument("--coeffs", default="results/e1b_coeffs.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--tx-height", action="store_true", help="Priors only: true TX height.")
    args = parser.parse_args(argv)
    if args.official is not None and not args.official_repo:
        parser.error("--official-repo is required with --official")
    if args.model is not None and args.band is None:
        parser.error("--band is required with --model e1 or e1b")
    if args.official is not None and args.band is None:
        parser.error("--band is required with --official")
    root = find_data_root(args.data_root)
    if args.run is not None:
        model, band = build_run(Path(args.run), args.device)
        label = Path(args.run).name
        if args.band is not None and args.band != band:
            parser.error(f"--band {args.band} does not match the run band {band}")
    elif args.official is not None:
        model = load_official(args.official, args.official_repo, root, args.device)
        band = args.band
        label = f"E0_{band}_s0"
    else:
        band = args.band
        model = build_prior(args.model, Path(args.coeffs), band)
        label = f"{args.model}_{band}"
        summary_model = args.model
    if args.run is not None or args.official is not None:
        summary_model = label
    tx_height = args.tx_height if args.run is None else run_uses_tx_height(Path(args.run))
    data = load_split(root, args.split, band, args.dev_file, tx_height)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    started = time.perf_counter()
    rows, pooled = evaluate_loader(
        model,
        loader,
        load_band_hz(root, band),
        args.device,
        args.tta,
        args.max_batches,
    )
    summary = {
        "model": summary_model,
        "band": band,
        "split": args.split,
        "tx_height": tx_height,
        "params": count_params(model),
        "commit": git_commit(),
        "device": device_name(args.device),
        "eval_seconds": round(time.perf_counter() - started, 3),
        "n_maps": len(rows),
        **pooled,
    }
    out = Path(args.out) if args.out else Path("results") / "eval" / label
    write_report(out, args.split, rows, summary)
    rmse = summary["rmse_db"]
    text = "n/a" if rmse is None else f"{rmse:.3f} dB"
    print(f"{label} {band} {args.split}: RMSE {text} on {len(rows)} maps")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
