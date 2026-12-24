"""Fit the five E1b coefficients on the dev split and write results/e1b_coeffs.json.

The heavy fit runs on Colab. This module is the code; do not launch it on the laptop
for the full dev split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from raynet.data import BANDS, make_datasets
from raynet.index import find_data_root
from raynet.models.prior import E1B_TERMS, PriorModel, e1b_design
from raynet.physics import BAND_HZ
from raynet.run_info import git_commit


def normal_terms(
    design: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Float64 XtX (5, 5), Xty (5,), yty, and the number of valid pixels."""
    keep = (mask > 0.5).reshape(-1)
    x = design.detach().to(dtype=torch.float64).permute(0, 2, 3, 1).reshape(-1, 5)[keep]
    y = target.detach().to(dtype=torch.float64).reshape(-1)[keep]
    if y.numel() == 0:
        zeros = torch.zeros(5, 5, dtype=torch.float64)
        return zeros, torch.zeros(5, dtype=torch.float64), torch.zeros((), dtype=torch.float64), 0
    return x.T @ x, x.T @ y, torch.dot(y, y), int(y.shape[0])


def solve_normal(xtx: torch.Tensor, xty: torch.Tensor) -> torch.Tensor:
    """Solve XtX a = Xty with torch.linalg.lstsq and driver gelsd."""
    solution = torch.linalg.lstsq(xtx, xty.unsqueeze(1), driver="gelsd").solution
    return solution.reshape(-1)


def fit_rmse(
    xtx: torch.Tensor,
    xty: torch.Tensor,
    yty: torch.Tensor,
    n: int,
    coeffs: torch.Tensor,
) -> float:
    """RMSE in dB from the accumulated sums. Negative roundoff is clipped to zero."""
    a = coeffs.reshape(-1).to(dtype=torch.float64)
    rss = yty - 2.0 * torch.dot(a, xty) + torch.dot(a, xtx @ a)
    return float(torch.sqrt(torch.clamp(rss, min=0.0) / max(n, 1)))


def fit_loader(
    loader: DataLoader,
    freq_hz: float,
    device: str,
    max_batches: int | None,
) -> dict:
    """Accumulate the normal equations over a loader and return one band's fit block."""
    model = PriorModel().to(device)
    model.eval()
    xtx = torch.zeros(5, 5, dtype=torch.float64)
    xty = torch.zeros(5, dtype=torch.float64)
    yty = torch.zeros((), dtype=torch.float64)
    n_pixels = 0
    for step, batch in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        height = batch["height"].to(device)
        tx = batch["tx"].to(device)
        freq = torch.full((height.shape[0],), freq_hz, device=device)
        with torch.no_grad():
            _, feats = model.forward_with_features(height, tx, freq)
        design = e1b_design(feats)
        pl = batch["pl"].to(device)
        mask = batch["mask"].to(device)
        d_xtx, d_xty, d_yty, dn = normal_terms(design, pl, mask)
        # Keep the float64 sums on CPU. normal_terms follows the batch device.
        xtx = xtx + d_xtx.cpu()
        xty = xty + d_xty.cpu()
        yty = yty + d_yty.cpu()
        n_pixels += dn
    if n_pixels == 0:
        raise RuntimeError("no valid pixels in the fit")
    coeffs = solve_normal(xtx, xty)
    return {
        "terms": list(E1B_TERMS),
        "coeffs": [float(v) for v in coeffs],
        "fit_rmse_db": fit_rmse(xtx, xty, yty, n_pixels, coeffs),
        "n_pixels": n_pixels,
    }


def main(argv: list[str] | None = None) -> int:
    """Fit both bands on the dev split and write the coefficient file."""
    parser = argparse.ArgumentParser(description="Fit E1b coefficients on the dev split.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--dev-file", default="splits/dev_terrains.txt")
    parser.add_argument("--out", default="results/e1b_coeffs.json")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--tx-height", action="store_true", help="True TX height and position.")
    args = parser.parse_args(argv)
    root = find_data_root(args.data_root)
    meta_path = root / "metadata.json"
    bands_hz = json.loads(meta_path.read_text(encoding="utf-8")).get("bands_hz", BAND_HZ)
    payload: dict = {"fit_split": "dev", "tx_height": args.tx_height, "commit": git_commit()}
    for band in BANDS:
        parts = make_datasets(root, band, args.dev_file, augment=False, tx_height=args.tx_height)
        data = parts["dev"]
        loader = DataLoader(data, batch_size=args.batch_size, shuffle=False, num_workers=0)
        freq = float(bands_hz[band])
        payload[band] = fit_loader(loader, freq, args.device, args.max_batches)
        rmse = payload[band]["fit_rmse_db"]
        pixels = payload[band]["n_pixels"]
        print(f"{band}: rmse {rmse:.3f} dB, pixels {pixels}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
