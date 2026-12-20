"""Inference time. A missing checkpoint is recorded as null, not as a made-up time."""

from __future__ import annotations

import json
from pathlib import Path

import torch

RUNS = ("E4_58_s0", "E3_58_s0", "E5a_58_s0", "E4_415_s0", "E0_58_s0")


def median_seconds(fn, warmup: int, repeats: int, sync=None) -> float:
    """Median seconds of `fn`. `sync` runs after each call (CUDA synchronize)."""
    import time

    for _ in range(warmup):
        fn()
        if sync is not None:
            sync()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        if sync is not None:
            sync()
        samples.append(time.perf_counter() - started)
    samples.sort()
    mid = len(samples) // 2
    if len(samples) % 2:
        return samples[mid]
    return 0.5 * (samples[mid - 1] + samples[mid])


def _blank(reason: str) -> dict:
    """One run with no measurement."""
    return {"torch_cpu_s": None, "torch_gpu_s": None, "onnx_cpu_s": None, "reason": reason}


def measure_module(module, device: str, warmup: int, repeats: int) -> float:
    """Batch-1 forward, physics included, on a random 256 window."""
    module = module.to(device).eval()
    height = torch.zeros(1, 1, 256, 256, device=device)
    tx = torch.tensor([[128.0, 100.0]], device=device)
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else None
    previous = torch.get_num_threads()
    if not str(device).startswith("cuda"):
        torch.set_num_threads(4)

    def once():
        with torch.no_grad():
            module(height, tx)

    try:
        return median_seconds(once, warmup, repeats, sync)
    finally:
        torch.set_num_threads(previous)


def measure_onnx(path: Path, warmup: int, repeats: int) -> float:
    """ONNX Runtime on CPU, batch 1."""
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    height = np.zeros((1, 1, 256, 256), dtype=np.float32)
    tx = np.array([[128.0, 100.0]], dtype=np.float32)

    def once():
        session.run(None, {"height": height, "tx": tx})

    return median_seconds(once, warmup, repeats, None)


def write_timing(
    runs_dir: Path,
    out: Path,
    models_dir: Path | None = None,
    warmup: int = 20,
    repeats: int = 200,
) -> dict:
    """Write timing.json. Checkpoints that are not on disk stay null."""
    from raynet.engine import NetWithLos
    from raynet.models.wrapper import PathlossNet

    runs_dir = Path(runs_dir)
    payload = {
        "note": (
            "Median seconds per map, batch 1, physics included. "
            "CPU uses 4 threads. Seed variance is not included."
        ),
        "warmup": warmup,
        "repeats": repeats,
        "runs": {},
    }
    for name in RUNS:
        last = runs_dir / name / "last.pt"
        row = _blank("no checkpoint")
        if name == "E0_58_s0":
            row = _blank("E0 is not a PathlossNet; time the ONNX file when it exists")
        elif last.is_file():
            try:
                ckpt = torch.load(last, map_location="cpu", weights_only=False)
            except TypeError:
                ckpt = torch.load(last, map_location="cpu")
            net = PathlossNet.from_config(ckpt["model_config"])
            net.load_state_dict(ckpt["model"])
            wrapped = NetWithLos(net)
            row = _blank("")
            row["reason"] = ""
            if torch.cuda.is_available():
                row["torch_gpu_s"] = measure_module(wrapped, "cuda", warmup, repeats)
            row["torch_cpu_s"] = measure_module(wrapped, "cpu", warmup, repeats)
        if models_dir is not None:
            band = "415" if "415" in name else "58"
            onnx_path = Path(models_dir) / f"raynet_{band}.onnx"
            if name.startswith("E4") and onnx_path.is_file():
                row["onnx_cpu_s"] = measure_onnx(onnx_path, warmup, repeats)
                if row["reason"] == "no checkpoint":
                    row["reason"] = ""
        payload["runs"][name] = row
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def add_onnx_times(
    timing_path: Path,
    models_dir: Path,
    warmup: int = 20,
    repeats: int = 200,
) -> dict:
    """Fill onnx_cpu_s on an existing timing file. Torch times already recorded stay put."""
    path = Path(timing_path)
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = {
            "note": "ONNX Runtime CPU, batch 1. Torch times stay as already measured.",
            "warmup": warmup,
            "repeats": repeats,
            "runs": {},
        }
    payload.setdefault("runs", {})
    files = (("E4_58_s0", "raynet_58.onnx"), ("E4_415_s0", "raynet_415.onnx"))
    for name, filename in files:
        onnx_path = Path(models_dir) / filename
        row = payload["runs"].setdefault(name, _blank("no checkpoint"))
        if not onnx_path.is_file():
            continue
        row["onnx_cpu_s"] = measure_onnx(onnx_path, warmup, repeats)
        if row.get("reason") == "no checkpoint":
            row["reason"] = ""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
