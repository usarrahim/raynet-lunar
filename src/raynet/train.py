"""Train a pathloss net. Checkpoints are atomic and a run can resume mid-epoch.

Heavy training runs on Colab. The laptop only smoke-tests a couple of batches.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler

from raynet.config import load_config, save_config
from raynet.data import make_datasets
from raynet.index import find_data_root
from raynet.models.wrapper import PathlossNet, Ranges
from raynet.run_info import default_device, device_name, git_commit, set_seed

METRIC_FIELDS = ("epoch", "train_loss", "dev_rmse_db", "lr", "time_s", "samples_per_s")
SKIPPED_FILE = "skipped_batches.csv"


def lr_factor(step: int, warmup_steps: int, total_steps: int, lr: float, lr_min: float) -> float:
    """Linear warm-up to 1, then cosine from 1 down to lr_min / lr."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    t = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    floor = lr_min / lr
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over valid pixels only."""
    return (((pred - target) ** 2) * mask).sum() / mask.sum().clamp(min=1.0)


def train_step(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    loss: torch.Tensor,
    grad_clip: float,
) -> bool:
    """One optimizer update. A batch with a non-finite loss is skipped: returns False.

    Without this guard, repeated NaN losses halve the AMP scale until it is 0,
    and then the weights become NaN (this broke the first E5a run).
    The LR schedule still steps, so the schedule does not shift.
    """
    if not bool(torch.isfinite(loss.detach())):
        sched.step()
        return False
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(opt)
    scaler.update()
    sched.step()
    return True


def _append_skipped(path: Path, epoch: int, skipped: int) -> None:
    """Append how many batches of this epoch had a non-finite loss."""
    new = not path.is_file()
    with path.open("a", encoding="utf-8") as handle:
        if new:
            handle.write("epoch,skipped\n")
        handle.write(f"{epoch},{skipped}\n")


def _count_skipped(path: Path) -> int:
    """Total skipped batches over all epochs (0 when the file is missing)."""
    if not path.is_file():
        return 0
    rows = path.read_text(encoding="utf-8").splitlines()[1:]
    return sum(int(row.split(",")[1]) for row in rows if row.strip())


def _pairs(n: int, seed: int, epoch: int, augment: bool) -> list[tuple[int, int]]:
    """Permutation and one dihedral index k per map, from the epoch generator."""
    generator = torch.Generator().manual_seed(seed * 100_003 + epoch)
    order = torch.randperm(n, generator=generator).tolist()
    pairs: list[tuple[int, int]] = []
    for idx in order:
        if augment:
            draw = torch.randint(0, 8, (1,), generator=generator)
            k = int(draw.item())
        else:
            k = 0
        pairs.append((idx, k))
    return pairs


class DihedralSampler(Sampler[tuple[int, int]]):
    """Epoch order plus k. Both come from the same seeded generator.

    The last incomplete batch is dropped. `start_step` skips finished batches, but k
    for those batches is still drawn so a resumed epoch sees the same tail.
    """

    def __init__(
        self,
        n: int,
        seed: int,
        epoch: int,
        batch_size: int,
        start_step: int = 0,
        augment: bool = True,
        limit_batches: int | None = None,
    ) -> None:
        """`limit_batches` caps the epoch. None means every full batch."""
        super().__init__()
        self.n = n
        self.seed = seed
        self.epoch = epoch
        self.batch_size = batch_size
        self.start_step = start_step
        self.augment = augment
        full = n // batch_size
        self.end_step = full if limit_batches is None else min(full, limit_batches)

    def __len__(self) -> int:
        """Number of samples yielded, not the number of batches."""
        return max(self.end_step - self.start_step, 0) * self.batch_size

    def __iter__(self):
        """Yield (idx, k) for the batches this epoch still has to run."""
        usable = (self.n // self.batch_size) * self.batch_size
        pairs = _pairs(self.n, self.seed, self.epoch, self.augment)[:usable]
        start = self.start_step * self.batch_size
        end = self.end_step * self.batch_size
        yield from pairs[start:end]


def _count_params(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _atomic_save(payload: dict, path: Path) -> None:
    """Write a checkpoint via a temp file so a crash cannot leave a half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _load_checkpoint(path: Path) -> dict:
    """Load a checkpoint onto CPU."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _budget(cfg: dict) -> dict:
    """The part of a config that must match on resume. `num_workers` may change."""
    train = {key: value for key, value in cfg["train"].items() if key != "num_workers"}
    return {
        "id": cfg["id"],
        "band": str(cfg["band"]),
        "seed": cfg["seed"],
        "model": cfg["model"],
        "data": cfg["data"],
        "train": train,
        "eval": cfg.get("eval", {}),
        "device": cfg.get("device"),
    }


def _same(left: dict, right: dict) -> bool:
    """True when two JSON-like dicts match, including nested values."""
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _apply_overrides(cfg: dict, updates: dict) -> dict:
    """Copy command-line overrides into the loaded config."""
    if updates.get("seed") is not None:
        cfg["seed"] = updates["seed"]
    if updates.get("epochs") is not None:
        cfg["train"]["epochs"] = updates["epochs"]
    if updates.get("batch_size") is not None:
        cfg["train"]["batch_size"] = updates["batch_size"]
    if updates.get("num_workers") is not None:
        cfg["train"]["num_workers"] = updates["num_workers"]
    if updates.get("limit_batches") is not None:
        cfg["train"]["limit_batches"] = updates["limit_batches"]
    if updates.get("dev_max_batches") is not None:
        cfg["eval"]["dev_max_batches"] = updates["dev_max_batches"]
    if updates.get("dev_file"):
        cfg["data"]["dev_file"] = updates["dev_file"]
    if updates.get("e1b_coeffs"):
        cfg["data"]["e1b_coeffs"] = updates["e1b_coeffs"]
    cfg["device"] = updates["device"]
    return cfg


def _loader_kwargs(device: str, workers: int) -> dict:
    """Pinned pages on CUDA, and workers that stay alive between epochs."""
    cuda = str(device).startswith("cuda")
    extra = {"num_workers": workers, "pin_memory": cuda}
    if cuda and workers > 0:
        extra["persistent_workers"] = True
    return extra


def _to(value: torch.Tensor, device: str) -> torch.Tensor:
    """Move a batch tensor. Overlaps the copy with compute when the pages are pinned."""
    return value.to(device, non_blocking=str(device).startswith("cuda"))


def _build_model(cfg: dict, root: Path, device: str) -> PathlossNet:
    """Ranges from metadata.json, E1b coefficients from the json in the config."""
    ranges = Ranges.from_metadata(root, str(cfg["band"]))
    payload = json.loads(Path(cfg["data"]["e1b_coeffs"]).read_text(encoding="utf-8"))
    coeffs = payload[str(cfg["band"])]["coeffs"]
    model = PathlossNet(
        cfg["model"]["kind"],
        str(cfg["band"]),
        ranges,
        coeffs,
        width=int(cfg["model"].get("width", 24)),
        polar=cfg["model"].get("polar"),
        geometry=bool(cfg["model"].get("geometry", False)),
    )
    return model.to(device)


def dev_rmse(
    model: PathlossNet,
    loader: DataLoader,
    device: str,
    max_batches: int | None,
) -> float | None:
    """Pooled masked RMSE in dB. None when the loader has no valid pixels."""
    model.eval()
    sse = 0.0
    count = 0.0
    with torch.no_grad():
        for step, batch in enumerate(loader):
            if max_batches is not None and step >= max_batches:
                break
            height = _to(batch["height"], device)
            tx = _to(batch["tx"], device)
            pl = _to(batch["pl"], device)
            mask = _to(batch["mask"], device)
            pred = model(height, tx)
            err = (pred - pl).double()
            weights = mask.double()
            sse += float((err.square() * weights).sum())
            count += float(weights.sum())
    model.train()
    if count <= 0:
        return None
    return math.sqrt(sse / count)


def _append_metrics(path: Path, row: dict) -> None:
    """Append one epoch. Write the header when the file is new."""
    new_file = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def _read_metrics(path: Path) -> list[dict[str, str]]:
    """Rows already written to metrics.csv."""
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_summary(path: Path, summary: dict) -> None:
    """Write summary.json."""
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def _finish_summary(
    run_dir: Path,
    cfg: dict,
    run_name: str,
    steps_per_epoch: int,
    params: int,
    device: str,
) -> None:
    """summary.json from metrics.csv, then the DONE file."""
    rows = _read_metrics(run_dir / "metrics.csv")
    dev_values = []
    for row in rows:
        text = row["dev_rmse_db"]
        if text not in ("", "None"):
            dev_values.append((int(row["epoch"]), float(text)))
    rates = [float(row["samples_per_s"]) for row in rows]
    hours = sum(float(row["time_s"]) for row in rows) / 3600.0
    if dev_values:
        best_epoch, best_rmse = min(dev_values, key=lambda item: item[1])
    else:
        best_epoch, best_rmse = None, None
    final = dev_values[-1][1] if dev_values else None
    if str(device).startswith("cuda") and torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    else:
        peak_gb = 0.0
    summary = {
        "run": run_name,
        "id": cfg["id"],
        "band": str(cfg["band"]),
        "seed": cfg["seed"],
        "kind": cfg["model"]["kind"],
        "width": cfg["model"].get("width", 24),
        "params": params,
        "epochs": cfg["train"]["epochs"],
        "steps_per_epoch": steps_per_epoch,
        "final_dev_rmse_db": final,
        "best_dev_rmse_db": best_rmse,
        "best_dev_epoch": best_epoch,
        "train_hours": hours,
        "median_samples_per_s": _median(rates),
        "gpu": device_name(device),
        "peak_gpu_mem_gb": peak_gb,
        "commit": git_commit(),
        "skipped_nonfinite_batches": _count_skipped(run_dir / SKIPPED_FILE),
    }
    _write_summary(run_dir / "summary.json", summary)
    (run_dir / "DONE").write_text("ok\n", encoding="utf-8")


def _median(values: list[float]) -> float | None:
    """Median of a list. None when the list is empty."""
    if not values:
        return None
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _resume_checkpoint(resume: str | None, last_path: Path) -> dict | None:
    """Load last.pt, or None when this call starts from scratch."""
    if resume is None:
        return None
    source = last_path if resume == "auto" else Path(resume)
    if not source.is_file():
        if resume == "auto":
            print("no last.pt; starting from scratch")
            return None
        raise FileNotFoundError(f"missing checkpoint {source}")
    return _load_checkpoint(source)


def _refuse_resume(cfg: dict, model: PathlossNet, ckpt: dict, steps_per_epoch: int) -> int:
    """Return 2 when the checkpoint does not belong to this run. 0 means it matches."""
    if not _same(_budget(cfg), _budget(ckpt["config"])):
        print("resume refused: the budget differs (only num_workers may change)")
        return 2
    if not _same(model.config(), ckpt["model_config"]):
        print("resume refused: model_config differs")
        return 2
    if int(ckpt["steps_per_epoch"]) != steps_per_epoch:
        print("resume refused: steps per epoch differ")
        return 2
    return 0


def run(
    config_path: Path | str,
    data_root: Path | str,
    out: Path | str,
    *,
    seed: int | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    limit_batches: int | None = None,
    dev_max_batches: int | None = None,
    resume: str | None = None,
    device: str | None = None,
    log_every: int = 50,
    save_every_steps: int = 300,
    run_name: str | None = None,
    stop_after_updates: int | None = None,
    dev_file: str | None = None,
    e1b_coeffs: str | None = None,
) -> int:
    """Train or resume. `stop_after_updates` is for the mid-epoch resume test."""
    cfg = load_config(config_path)
    chosen = device if device is not None else default_device()
    cfg = _apply_overrides(
        cfg,
        {
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "limit_batches": limit_batches,
            "dev_max_batches": dev_max_batches,
            "device": chosen,
            "dev_file": dev_file,
            "e1b_coeffs": e1b_coeffs,
        },
    )
    name = run_name or f"{cfg['id']}_{cfg['band']}_s{cfg['seed']}"
    run_dir = Path(out) / name
    if resume == "auto" and (run_dir / "DONE").is_file():
        print(f"already finished: {run_dir}")
        return 0
    root = find_data_root(data_root)
    run_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_dir / "last.pt"
    if resume is None and last_path.is_file():
        print(f"{last_path} already exists; pass --resume auto to continue")
        return 2

    set_seed(int(cfg["seed"]))
    if str(chosen).startswith("cuda"):
        torch.backends.cudnn.benchmark = True
    parts = make_datasets(
        root,
        str(cfg["band"]),
        cfg["data"]["dev_file"],
        augment=bool(cfg["train"]["augment"]),
        tx_height=bool(cfg["data"].get("tx_height", False)),
    )
    batch = int(cfg["train"]["batch_size"])
    full_steps = len(parts["train"]) // batch
    if full_steps < 1:
        print("the training split has fewer maps than the batch size")
        return 2
    cap = cfg["train"].get("limit_batches")
    steps_this_epoch = full_steps if cap is None else min(full_steps, int(cap))
    epochs_n = int(cfg["train"]["epochs"])
    workers = int(cfg["train"]["num_workers"])
    model = _build_model(cfg, root, chosen)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    warmup_steps = int(cfg["train"]["warmup_epochs"]) * full_steps
    total_steps = epochs_n * full_steps
    lr = float(cfg["train"]["lr"])
    lr_min = float(cfg["train"]["lr_min"])

    def lr_lambda(step: int) -> float:
        """LambdaLR multiplies the base learning rate by this factor."""
        return lr_factor(step, warmup_steps, total_steps, lr, lr_min)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = bool(cfg["train"]["amp"]) and str(chosen).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda" if use_amp else "cpu", enabled=use_amp)
    dev_loader = DataLoader(
        parts["dev"],
        batch_size=batch,
        shuffle=False,
        **_loader_kwargs(chosen, workers),
    )
    dev_cap = cfg["eval"].get("dev_max_batches")
    dev_every = int(cfg["eval"].get("dev_every", 1))

    start_epoch = 0
    start_step = 0
    best_rmse = math.inf
    best_epoch: int | None = None
    try:
        ckpt = _resume_checkpoint(resume, last_path)
    except FileNotFoundError as exc:
        print(exc)
        return 2
    if ckpt is None:
        save_config(cfg, run_dir / "config.yaml")
        (run_dir / "git_commit.txt").write_text(git_commit() + "\n", encoding="utf-8")
    else:
        refused = _refuse_resume(cfg, model, ckpt, full_steps)
        if refused:
            return refused
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"])
        start_step = int(ckpt["step_in_epoch"])
        if start_step >= steps_this_epoch:
            start_epoch += 1
            start_step = 0
        if ckpt["best_dev_rmse"] is not None:
            best_rmse = float(ckpt["best_dev_rmse"])
        best_epoch = ckpt["best_dev_epoch"]

    if start_epoch >= epochs_n:
        if not (run_dir / "DONE").is_file():
            _finish_summary(run_dir, cfg, name, full_steps, _count_params(model), chosen)
        print(f"already finished: {run_dir}")
        return 0

    updates = 0
    for epoch in range(start_epoch, epochs_n):
        step0 = start_step if epoch == start_epoch else 0
        sampler = DihedralSampler(
            len(parts["train"]),
            int(cfg["seed"]),
            epoch,
            batch,
            start_step=step0,
            augment=bool(cfg["train"]["augment"]),
            limit_batches=int(cap) if cap is not None else None,
        )
        loader = DataLoader(
            parts["train"],
            batch_size=batch,
            sampler=sampler,
            **_loader_kwargs(chosen, workers),
        )
        model.train()
        losses: list[float] = []
        skipped = 0
        seen = 0
        used_lr = float(opt.param_groups[0]["lr"])
        started = time.perf_counter()
        for local, batch_item in enumerate(loader):
            step_in_epoch = step0 + local
            height = _to(batch_item["height"], chosen)
            tx = _to(batch_item["tx"], chosen)
            pl = _to(batch_item["pl"], chosen)
            mask = _to(batch_item["mask"], chosen)
            opt.zero_grad(set_to_none=True)
            used_lr = float(opt.param_groups[0]["lr"])
            device_type = "cuda" if use_amp else "cpu"
            with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=use_amp):
                pred = model.forward_norm(height, tx)
                loss = masked_mse(pred, model.norm_pl(pl), mask)
            if train_step(model, opt, sched, scaler, loss, float(cfg["train"]["grad_clip"])):
                losses.append(float(loss.detach()))
            else:
                skipped += 1
            seen += int(height.shape[0])
            done = step_in_epoch + 1
            updates += 1
            if log_every and done % log_every == 0:
                print(f"epoch {epoch + 1} step {done}/{steps_this_epoch} loss {float(loss):.6f}")
            if save_every_steps and done % save_every_steps == 0 and done < steps_this_epoch:
                _save_last(
                    last_path, model, opt, sched, scaler, cfg, epoch, done,
                    best_rmse, best_epoch, full_steps,
                )
            if stop_after_updates is not None and updates >= stop_after_updates:
                _save_last(
                    last_path, model, opt, sched, scaler, cfg, epoch, done,
                    best_rmse, best_epoch, full_steps,
                )
                print(f"stopped after {updates} update(s) at epoch {epoch} step {done}")
                return 0
        elapsed = time.perf_counter() - started
        rmse = None
        if dev_every and (epoch + 1) % dev_every == 0:
            rmse = dev_rmse(model, dev_loader, chosen, None if dev_cap is None else int(dev_cap))
        mean_loss = sum(losses) / len(losses) if losses else 0.0
        rate = seen / elapsed if elapsed > 0 else 0.0
        _append_metrics(
            run_dir / "metrics.csv",
            {
                "epoch": epoch + 1,
                "train_loss": f"{mean_loss:.8f}",
                "dev_rmse_db": "" if rmse is None else f"{rmse:.8f}",
                "lr": f"{used_lr:.8e}",
                "time_s": f"{elapsed:.3f}",
                "samples_per_s": f"{rate:.4f}",
            },
        )
        _append_skipped(run_dir / SKIPPED_FILE, epoch + 1, skipped)
        rmse_text = "n/a" if rmse is None else f"{rmse:.3f} dB"
        print(
            f"epoch {epoch + 1}: train_loss {mean_loss:.6f}  dev RMSE {rmse_text}"
            f"  ({elapsed:.0f} s, {rate:.0f} maps/s, skipped {skipped})"
        )
        if rmse is not None and rmse < best_rmse:
            best_rmse = rmse
            best_epoch = epoch + 1
            _atomic_save(
                {
                    "model": model.state_dict(),
                    "model_config": model.config(),
                    "epoch": best_epoch,
                    "dev_rmse_db": best_rmse,
                },
                run_dir / "best_dev.pt",
            )
        _save_last(
            last_path, model, opt, sched, scaler, cfg, epoch + 1, 0,
            best_rmse, best_epoch, full_steps,
        )
        start_step = 0
        del loader

    _finish_summary(run_dir, cfg, name, full_steps, _count_params(model), chosen)
    print(f"wrote {run_dir}")
    return 0


def _save_last(
    path: Path,
    model: PathlossNet,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    cfg: dict,
    epoch: int,
    step_in_epoch: int,
    best_rmse: float,
    best_epoch: int | None,
    steps_per_epoch: int,
) -> None:
    """Atomic last.pt. At an epoch boundary epoch is the next epoch and step is 0."""
    stored_best = None if not math.isfinite(best_rmse) else best_rmse
    _atomic_save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "step_in_epoch": step_in_epoch,
            "best_dev_rmse": stored_best,
            "best_dev_epoch": best_epoch,
            "config": cfg,
            "model_config": model.config(),
            "commit": git_commit(),
            "steps_per_epoch": steps_per_epoch,
        },
        path,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry. Returns 0 when the run finishes or pauses at a checkpoint."""
    parser = argparse.ArgumentParser(description="Train a RayNet pathloss model.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--limit-batches", type=int, default=None)
    parser.add_argument("--dev-max-batches", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-every-steps", type=int, default=300)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--dev-file", default=None)
    parser.add_argument("--e1b-coeffs", default=None)
    args = parser.parse_args(argv)
    return run(
        args.config,
        args.data_root,
        args.out,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        limit_batches=args.limit_batches,
        dev_max_batches=args.dev_max_batches,
        resume=args.resume,
        device=args.device,
        log_every=args.log_every,
        save_every_steps=args.save_every_steps,
        run_name=args.run_name,
        dev_file=args.dev_file,
        e1b_coeffs=args.e1b_coeffs,
    )


if __name__ == "__main__":
    raise SystemExit(main())
