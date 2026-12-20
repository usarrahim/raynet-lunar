"""Export a net to one ONNX file and check it against PyTorch."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from raynet.engine import NetWithLos, PriorNet
from raynet.models.wrapper import PathlossNet
from raynet.run_info import git_commit

LIMIT_DB = 0.01
BIG_BYTES = 25 * 1024 * 1024


def _load(path: Path) -> dict:
    """Load a checkpoint onto CPU."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def export_module(
    module: torch.nn.Module,
    out: Path,
    height: torch.Tensor,
    tx: torch.Tensor,
) -> None:
    """Export with the ONNX-safe scan, then save the weights inside the one .onnx file.

    optimize=False keeps arange grids as ops. The optimizer would bake them in as constants.
    """
    import onnx

    module.eval()
    if hasattr(module, "set_export_mode"):
        module.set_export_mode(True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out.parent / f".{out.stem}_export"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / "model.onnx"
    torch.onnx.export(
        module,
        (height, tx),
        str(tmp),
        dynamo=True,
        opset_version=18,
        input_names=["height", "tx"],
        output_names=["pathloss_db", "los"],
        external_data=True,
        optimize=False,
    )
    model = onnx.load(str(tmp), load_external_data=True)
    onnx.save_model(model, str(out), save_as_external_data=False)
    for path in tmp_dir.glob("*"):
        path.unlink()
    tmp_dir.rmdir()
    stray = out.parent / f"{out.name}.data"
    if stray.is_file():
        stray.unlink()


def parity(
    module: torch.nn.Module,
    onnx_path: Path,
    samples: list[tuple[torch.Tensor, torch.Tensor]],
) -> float:
    """Max |ONNX - PyTorch| in dB over the samples. Raises when it is above 0.01 dB."""
    import onnxruntime as ort

    if hasattr(module, "set_export_mode"):
        module.set_export_mode(True)
    module.eval()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    worst = 0.0
    with torch.no_grad():
        for height, tx in samples:
            ref, _los = module(height, tx)
            pred = session.run(None, {"height": height.numpy(), "tx": tx.numpy()})[0]
            worst = max(worst, float(abs(pred - ref.numpy()).max()))
    if worst > LIMIT_DB:
        raise RuntimeError(f"ONNX parity {worst:.6f} dB is above {LIMIT_DB} dB")
    return worst


def random_samples(
    n: int = 3,
    size: int = 256,
    seed: int = 0,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """n random windows. The test uses these so it does not need the dataset."""
    gen = torch.Generator().manual_seed(seed)
    samples = []
    for _ in range(n):
        height = torch.rand(1, 1, size, size, generator=gen)
        row = int(torch.randint(0, size, (1,), generator=gen))
        col = int(torch.randint(0, size, (1,), generator=gen))
        tx = torch.tensor([[float(row), float(col)]])
        samples.append((height, tx))
    return samples


def dev_samples(
    data_root: Path,
    band: str,
    dev_file: Path,
    n: int = 3,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """The first n dev maps, as export tensors (metres, not shifted)."""
    from raynet.evaluate import load_split
    from raynet.index import find_data_root

    data = load_split(find_data_root(data_root), "dev", band, str(dev_file))
    samples = []
    for index in range(min(n, len(data))):
        item = data[index]
        height = torch.from_numpy(item["height"]).unsqueeze(0)
        tx = torch.from_numpy(item["tx"]).view(1, 2)
        samples.append((height, tx))
    if len(samples) < 1:
        raise RuntimeError("dev split has no maps for the parity check")
    return samples


def _val_rmse(results_dir: Path | None, folder: str) -> float | None:
    """Val RMSE from the summary, or None when that file does not exist."""
    if results_dir is None:
        return None
    path = Path(results_dir) / "eval" / folder / "val_summary.json"
    if not path.is_file():
        return None
    value = json.loads(path.read_text(encoding="utf-8")).get("rmse_db")
    return None if value is None else float(value)


def _card_entry(name: str, band: str, path: Path, params: int, rmse: float | None) -> dict:
    """One model-card record. fp16 is only attempted above 25 MB."""
    size = path.stat().st_size
    entry = {
        "run": name,
        "band": band,
        "file": path.name,
        "params": params,
        "val_rmse_db": rmse,
        "commit": git_commit(),
        "bytes": size,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fp16": "not needed",
    }
    if size > BIG_BYTES:
        entry["fp16"] = _try_fp16(path)
    return entry


def _try_fp16(path: Path) -> str:
    """Convert a large file to fp16 when the optional converter is installed."""
    try:
        import onnx
        from onnxconverter_common import float16
    except ImportError:
        return "skipped: onnxconverter_common is not installed"
    model = float16.convert_float_to_float16(onnx.load(str(path)))
    dest = path.with_name(path.stem + "_fp16.onnx")
    onnx.save_model(model, str(dest), save_as_external_data=False)
    return str(dest)


def _write_card(folder: Path, entry: dict, parity_db: float) -> None:
    """Add this model to model_card.json and record the parity error."""
    card_path = folder / "model_card.json"
    if card_path.is_file():
        card = json.loads(card_path.read_text(encoding="utf-8"))
    else:
        card = {"models": []}
    card["models"] = [item for item in card.get("models", []) if item.get("file") != entry["file"]]
    card["models"].append(entry)
    card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    parity_path = folder / "parity.json"
    if parity_path.is_file():
        report = json.loads(parity_path.read_text(encoding="utf-8"))
    else:
        report = {"models": []}
    kept = [item for item in report.get("models", []) if item.get("file") != entry["file"]]
    report["models"] = kept
    report["models"].append({"file": entry["file"], "max_abs_db": parity_db, "limit_db": LIMIT_DB})
    parity_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _count(module: torch.nn.Module) -> int:
    """Parameter count of the exported module."""
    return sum(item.numel() for item in module.parameters())


def export_loaded(
    module: torch.nn.Module,
    out: Path,
    name: str,
    band: str,
    samples: list[tuple[torch.Tensor, torch.Tensor]],
    rmse: float | None,
) -> float:
    """Export, check parity, and update the card next to the file."""
    example_h, example_tx = samples[0]
    export_module(module, out, example_h, example_tx)
    error = parity(module, out, samples)
    entry = _card_entry(name, band, Path(out), _count(module), rmse)
    _write_card(Path(out).parent, entry, error)
    return error


def export_run(
    run_dir: Path | str,
    out: Path | str,
    data_root: Path | str | None = None,
    dev_file: Path | str | None = None,
    results_dir: Path | str | None = None,
    samples: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> float:
    """Export last.pt. Dev samples are used for parity when the data root is given."""
    run_dir = Path(run_dir)
    payload = _load(run_dir / "last.pt")
    net = PathlossNet.from_config(payload["model_config"])
    net.load_state_dict(payload["model"])
    wrapped = NetWithLos(net)
    band = net.band
    if samples is None and data_root is not None:
        samples = dev_samples(Path(data_root), band, Path(dev_file or "splits/dev_terrains.txt"))
    if samples is None:
        samples = random_samples()
    rmse = _val_rmse(None if results_dir is None else Path(results_dir), run_dir.name)
    return export_loaded(wrapped, Path(out), run_dir.name, band, samples, rmse)


def export_prior(
    band: str,
    coeffs_path: Path | str,
    out: Path | str,
    data_root: Path | str | None = None,
    dev_file: Path | str | None = None,
    results_dir: Path | str | None = None,
    samples: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    size: int = 256,
) -> float:
    """Export the E1b prior for one band."""
    payload = json.loads(Path(coeffs_path).read_text(encoding="utf-8"))
    module = PriorNet(band, payload[band]["coeffs"], size)
    if samples is None and data_root is not None and size == 256:
        samples = dev_samples(Path(data_root), band, Path(dev_file or "splits/dev_terrains.txt"))
    if samples is None:
        samples = random_samples(size=size)
    rmse = _val_rmse(None if results_dir is None else Path(results_dir), f"e1b_{band}")
    return export_loaded(module, Path(out), f"E1b_{band}", band, samples, rmse)


def main(argv: list[str] | None = None) -> int:
    """CLI. `--run` exports a trained net. `--prior` exports E1b."""
    import argparse

    parser = argparse.ArgumentParser(description="Export a pathloss model to ONNX.")
    parser.add_argument("--run", default=None)
    parser.add_argument("--prior", action="store_true")
    parser.add_argument("--band", choices=("58", "415"))
    parser.add_argument("--coeffs", default="results/e1b_coeffs.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--dev-file", default="splits/dev_terrains.txt")
    parser.add_argument("--results", default="results")
    args = parser.parse_args(argv)
    if args.prior:
        if args.band is None:
            parser.error("--band is required with --prior")
        error = export_prior(
            args.band,
            args.coeffs,
            args.out,
            data_root=args.data_root,
            dev_file=args.dev_file,
            results_dir=args.results,
        )
    elif args.run:
        error = export_run(
            args.run,
            args.out,
            data_root=args.data_root,
            dev_file=args.dev_file,
            results_dir=args.results,
        )
    else:
        parser.error("pass --run or --prior")
    print(f"parity max |ONNX - PyTorch| = {error:.6f} dB")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
