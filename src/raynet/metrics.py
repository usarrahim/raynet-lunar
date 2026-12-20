"""Masked metrics. Every mean divides by the valid-pixel count, never by the map size."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

REGION_NAMES = ("los_core", "nlos_core", "border")
DIST_BINS = (
    ("0-25", 0.0, 25.0),
    ("25-50", 25.0, 50.0),
    ("50-100", 50.0, 100.0),
    ("100-150", 100.0, 150.0),
    ("150-200", 150.0, 200.0),
    ("200-363", 200.0, 363.0),
)
COVERAGE_DB = (90.0, 100.0, 110.0, 120.0, 130.0)
BORDER_PX = 3
COVERAGE_ACC_DB = 120.0


def combined_score(r415: float, r58: float) -> float:
    """Equal-weight mean of the 415 MHz and 5.8 GHz RMSE values."""
    return 0.5 * float(r415) + 0.5 * float(r58)


def disk_kernel(radius: int = BORDER_PX) -> torch.Tensor:
    """Binary Euclidean disk, shape (1, 1, K, K). The centre pixel is included."""
    axis = torch.arange(-radius, radius + 1, dtype=torch.float32)
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    disk = (yy * yy + xx * xx) <= float(radius * radius)
    return disk.float().view(1, 1, 2 * radius + 1, 2 * radius + 1)


def boundary_mask(los: torch.Tensor) -> torch.Tensor:
    """True where LoS differs from a 4-neighbour. Shape matches `los`."""
    los_on = los > 0.5
    diff = torch.zeros_like(los_on)
    diff[:, :, 1:, :] = diff[:, :, 1:, :] | (los_on[:, :, 1:, :] != los_on[:, :, :-1, :])
    diff[:, :, :-1, :] = diff[:, :, :-1, :] | (los_on[:, :, 1:, :] != los_on[:, :, :-1, :])
    diff[:, :, :, 1:] = diff[:, :, :, 1:] | (los_on[:, :, :, 1:] != los_on[:, :, :, :-1])
    diff[:, :, :, :-1] = diff[:, :, :, :-1] | (los_on[:, :, :, 1:] != los_on[:, :, :, :-1])
    return diff


def region_masks(los: torch.Tensor, mask: torch.Tensor) -> dict[str, torch.Tensor]:
    """Disjoint los_core, nlos_core, and border masks. Together they cover the valid pixels."""
    valid = mask > 0.5
    los_on = los > 0.5
    kernel = disk_kernel().to(device=los.device)
    near = F.conv2d(boundary_mask(los).float(), kernel, padding=BORDER_PX) > 0
    border = near & valid
    return {
        "los_core": los_on & valid & ~near,
        "nlos_core": (~los_on) & valid & ~near,
        "border": border,
    }


def horizontal_distance(tx: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Horizontal metres from each pixel to the TX. Shape (B, 1, H, W)."""
    ys = torch.arange(height, device=tx.device, dtype=torch.float32)
    xs = torch.arange(width, device=tx.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    dy = yy.view(1, 1, height, width) - tx[:, 0].view(-1, 1, 1, 1)
    dx = xx.view(1, 1, height, width) - tx[:, 1].view(-1, 1, 1, 1)
    return torch.sqrt(dy * dy + dx * dx)


def _sums(err: torch.Tensor, take: torch.Tensor) -> tuple[int, float, float]:
    """Valid count, sum of errors, and sum of squared errors on `take`."""
    n = int(take.sum().item())
    if n == 0:
        return 0, 0.0, 0.0
    values = err[take]
    return n, float(values.sum().item()), float((values * values).sum().item())


def _coverage_counts(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor, thr: float) -> dict:
    """tp/tn/fp/fn for the class 'not covered' (pathloss above `thr`)."""
    pred_out = pred > thr
    gt_out = gt > thr
    return {
        "tp": int((pred_out & gt_out & valid).sum().item()),
        "tn": int((~pred_out & ~gt_out & valid).sum().item()),
        "fp": int((pred_out & ~gt_out & valid).sum().item()),
        "fn": int((~pred_out & gt_out & valid).sum().item()),
    }


class MetricAccumulator:
    """Pooled sums over maps. Call update once per batch, then summary."""

    def __init__(self) -> None:
        """Start with an empty list of per-map sums."""
        self.rows: list[dict] = []

    def update(
        self,
        pred: torch.Tensor,
        gt: torch.Tensor,
        mask: torch.Tensor,
        los: torch.Tensor,
        tx: torch.Tensor,
    ) -> list[dict]:
        """Add a batch and return one sum-dict per map."""
        pred = pred.detach().double()
        gt = gt.detach().double()
        mask = mask.detach()
        los = los.detach()
        tx = tx.detach()
        regions = region_masks(los, mask)
        dist = horizontal_distance(tx, pred.shape[-2], pred.shape[-1])
        added = []
        for index in range(pred.shape[0]):
            one_region = {name: regions[name][index] for name in REGION_NAMES}
            row = _one_map(pred[index], gt[index], mask[index], one_region, dist[index])
            self.rows.append(row)
            added.append(row)
        return added

    def summary(self) -> dict:
        """Pooled RMSE, bias, regions, distance bins, and coverage."""
        n_valid = sum(row["n"] for row in self.rows)
        sse = sum(row["sse"] for row in self.rows)
        sum_err = sum(row["sum_err"] for row in self.rows)
        n_all = sum(row["n_all"] for row in self.rows)
        sse_all = sum(row["sse_all"] for row in self.rows)
        per_map = [math.sqrt(row["sse"] / row["n"]) for row in self.rows if row["n"] > 0]
        out = {
            "rmse_db": _rmse(sse, n_valid),
            "bias_db": (sum_err / n_valid) if n_valid else None,
            "rmse_db_allpx_diagnostic": _rmse(sse_all, n_all),
            "mean_per_map_rmse_db": (sum(per_map) / len(per_map)) if per_map else None,
            "regions": {},
            "distance_bins": {},
            "coverage": {},
        }
        for name in REGION_NAMES:
            out["regions"][name] = _pool_block(self.rows, ("regions", name), n_valid, sse)
        for name, _, _ in DIST_BINS:
            out["distance_bins"][name] = _pool_block(self.rows, ("bins", name), n_valid, sse)
        for thr in COVERAGE_DB:
            key = str(int(thr))
            counts = {
                part: sum(row["coverage"][key][part] for row in self.rows)
                for part in ("tp", "tn", "fp", "fn")
            }
            total = counts["tp"] + counts["tn"] + counts["fp"] + counts["fn"]
            f1_den = 2 * counts["tp"] + counts["fp"] + counts["fn"]
            out["coverage"][key] = {
                "accuracy": (counts["tp"] + counts["tn"]) / total if total else None,
                "f1_not_covered": (2 * counts["tp"] / f1_den) if f1_den else None,
            }
        return out


def _one_map(
    pred: torch.Tensor,
    gt: torch.Tensor,
    mask: torch.Tensor,
    regions: dict[str, torch.Tensor],
    dist: torch.Tensor,
) -> dict:
    """Sums for a single map. `pred` and `gt` are (1, H, W) float64."""
    err = (pred - gt).reshape(-1)
    valid = (mask > 0.5).reshape(-1)
    n, sum_err, sse = _sums(err, valid)
    row: dict = {
        "n": n,
        "sum_err": sum_err,
        "sse": sse,
        "n_all": int(err.numel()),
        "sse_all": float((err * err).sum().item()),
        "regions": {},
        "bins": {},
        "coverage": {},
    }
    for name in REGION_NAMES:
        rn, rs, rss = _sums(err, regions[name].reshape(-1))
        row["regions"][name] = {"n": rn, "sum_err": rs, "sse": rss}
    flat_dist = dist.reshape(-1)
    last = len(DIST_BINS) - 1
    for index, (name, lo, hi) in enumerate(DIST_BINS):
        if index == last:
            inside = (flat_dist >= lo) & (flat_dist <= hi)
        else:
            inside = (flat_dist >= lo) & (flat_dist < hi)
        bn, bs, bss = _sums(err, valid & inside)
        row["bins"][name] = {"n": bn, "sum_err": bs, "sse": bss}
    valid_map = mask > 0.5
    for thr in COVERAGE_DB:
        row["coverage"][str(int(thr))] = _coverage_counts(pred, gt, valid_map, thr)
    return row


def _rmse(sse: float, n: int) -> float | None:
    """Square root of sse / n, or None when n is zero."""
    if n <= 0:
        return None
    return math.sqrt(sse / n)


def _pool_block(rows: list[dict], path: tuple[str, str], n_valid: int, sse_all: float) -> dict:
    """Pool one region or distance bin across maps."""
    group, name = path
    n = sum(row[group][name]["n"] for row in rows)
    sum_err = sum(row[group][name]["sum_err"] for row in rows)
    sse = sum(row[group][name]["sse"] for row in rows)
    return {
        "rmse_db": _rmse(sse, n),
        "bias_db": (sum_err / n) if n else None,
        "pixel_share": (n / n_valid) if n_valid else None,
        "sse_share": (sse / sse_all) if sse_all else None,
    }
