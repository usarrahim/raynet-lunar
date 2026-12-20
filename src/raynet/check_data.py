"""Check that a LunarRM folder matches the rules in BUILD_PLAN section 3.

The last line of the report is `RESULT: PASS` or `RESULT: FAIL`.
Value checks (ranges, masks, free-space loss) use a random subset.
File lengths and terrain counts always use the full index.

The free-space formula here is the numpy copy of BUILD_PLAN section 6.2.
Phase B puts the same formula in `raynet.physics` for the models.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from raynet.data import BANDS, GRID
from raynet.index import find_data_root, read_index

# Full-dataset valid-pixel shares from BUILD_PLAN section 3.2.
REF_VALID_SHARE = {"415": 0.9927, "58": 0.8957}
REF_VALID_TOL = {"415": 0.01, "58": 0.02}
SHARE_MIN_MAPS = 500
FILL_DB = 145.0
FILL_ATOL_DB = 0.0625  # half of the float16 step at 145 dB
FILL_SHARE_MIN = 0.99
NEAR_M = 2.0
NEAR_TOL_DB = 15.0
NEAR_PASS_FRACTION = 0.95
TX_H_M = 3.0
RX_H_M = 1.0
FSPL_CONST = 147.55
TX_COUNTS = (1, 51)
SAMPLE_SEED = 0
FIG_SEED = 1
N_FIG = 6


def fspl_db(distance_m: np.ndarray | float, freq_hz: float) -> np.ndarray:
    """Free-space pathloss in dB. Distance is at least 1 m."""
    dist = np.maximum(np.asarray(distance_m, dtype=np.float64), 1.0)
    return 20.0 * np.log10(dist) + 20.0 * np.log10(float(freq_hz)) - FSPL_CONST


def main(argv: list[str] | None = None) -> int:
    """CLI entry. Returns 0 on PASS and 1 on FAIL."""
    parser = argparse.ArgumentParser(description="Check a LunarRM data folder.")
    parser.add_argument("--root", required=True, help="Folder that contains metadata.json")
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--fig", default=None, help="Save 6 example maps to this PNG path")
    args = parser.parse_args(argv)
    try:
        root = find_data_root(args.root)
    except FileNotFoundError as exc:
        print(exc)
        print("RESULT: FAIL")
        return 1
    ok = run_checks(root, max_samples=args.max_samples, fig=args.fig)
    print("RESULT: PASS" if ok else "RESULT: FAIL")
    return 0 if ok else 1


def run_checks(root: Path, max_samples: int = 2000, fig: str | None = None) -> bool:
    """Print the report and return True when every check passed."""
    print(f"root: {root}")
    meta_path = root / "metadata.json"
    with meta_path.open(encoding="utf-8") as handle:
        meta = json.load(handle)
    problems: list[str] = []
    for key in ("heightmap_range_m", "pathloss_range_db_per_band", "bands_hz"):
        if key not in meta:
            problems.append(f"metadata.json has no {key}")

    train_rows: list[dict[str, str]] | None = None
    for split in ("train", "val"):
        rows = _check_split(root, split, meta, max_samples, problems)
        if split == "train":
            train_rows = rows
    _check_test_if_present(root, meta, problems)

    if fig and train_rows:
        try:
            _save_figure(root, train_rows, Path(fig))
            print(f"figure: {fig}")
        except OSError as exc:
            problems.append(f"could not write figure: {exc}")

    for text in problems:
        print(f"FAIL: {text}")
    if not problems:
        print("all checks passed")
    return not problems


def _check_split(
    root: Path,
    split: str,
    meta: dict,
    max_samples: int,
    problems: list[str],
) -> list[dict[str, str]] | None:
    """Check one split. Return its index rows, or None when the index is missing."""
    index_path = root / f"{split}_index.csv"
    if not index_path.is_file():
        problems.append(f"missing {index_path.name}")
        return None
    rows = read_index(index_path)
    if not rows:
        problems.append(f"{split} index is empty")
        return None
    _check_terrains(split, rows, meta, problems)
    _check_lengths(root, split, rows, problems)
    if not _files_ok(root, split):
        return rows
    _check_values(root, split, rows, meta, max_samples, problems)
    return rows


def _files_ok(root: Path, split: str) -> bool:
    """True when the height, pathloss, and mask files for this split all exist."""
    names = [f"{split}_hm.npy"]
    for band in BANDS:
        names.append(f"{split}_pl{band}.npy")
        names.append(f"{split}_mask{band}.npy")
    return all((root / name).is_file() for name in names)


def _check_terrains(
    split: str,
    rows: list[dict[str, str]],
    meta: dict,
    problems: list[str],
) -> None:
    """Check transmitter counts, groups, and one heightmap row per terrain."""
    counts: dict[str, int] = {}
    hm_of: dict[str, int] = {}
    group_of: dict[str, str] = {}
    for row in rows:
        terrain_id = row["terrain_id"]
        counts[terrain_id] = counts.get(terrain_id, 0) + 1
        hm_row = int(row["hm_row"])
        tx_row, tx_col = int(row["tx_row"]), int(row["tx_col"])
        if not (0 <= tx_row < GRID and 0 <= tx_col < GRID):
            problems.append(f"{split} {row.get('sample_id', '?')}: TX is outside the map")
        if terrain_id in hm_of and hm_of[terrain_id] != hm_row:
            problems.append(f"{split} terrain {terrain_id} uses two heightmap rows")
        hm_of[terrain_id] = hm_row
        if "group" not in row:
            continue
        seen = group_of.get(terrain_id)
        if seen is None:
            group_of[terrain_id] = row["group"]
        elif seen != row["group"]:
            problems.append(f"{split} terrain {terrain_id} has two group labels")
    n_multi = sum(1 for n in counts.values() if n > 1)
    n_single = sum(1 for n in counts.values() if n == 1)
    print(f"{split}: {len(rows)} maps, {len(counts)} terrains ({n_multi} multi, {n_single} single)")
    if len(set(hm_of.values())) != len(hm_of):
        problems.append(f"{split}: two terrains share one heightmap row")
    for terrain_id, n in counts.items():
        if terrain_id not in group_of:
            continue
        expect = "multi" if n > 1 else "single"
        if group_of[terrain_id] != expect:
            problems.append(
                f"{split} terrain {terrain_id}: group is {group_of[terrain_id]}, count is {n}"
            )
            break
    summary = meta.get("split", {}).get("summary")
    if not summary or split not in summary.get("multi", {}):
        return
    if n_multi != summary["multi"][split] or n_single != summary["single"][split]:
        problems.append(
            f"{split} terrain counts {n_multi} multi / {n_single} single, "
            f"metadata says {summary['multi'][split]} / {summary['single'][split]}"
        )
    weird = sorted({n for n in counts.values() if n not in TX_COUNTS})
    if weird:
        problems.append(f"{split}: transmitter counts that are not 1 or 51: {weird}")
    expected_n = meta.get("splits", {}).get(split, {}).get("samples_per_band")
    if expected_n is not None and len(rows) != int(expected_n):
        problems.append(f"{split}: {len(rows)} maps, metadata says {expected_n}")


def _check_lengths(root: Path, split: str, rows: list[dict[str, str]], problems: list[str]) -> None:
    """Check that array lengths match the index and the heightmap row count."""
    n = len(rows)
    hm_path = root / f"{split}_hm.npy"
    if not hm_path.is_file():
        problems.append(f"missing {hm_path.name}")
        return
    hm = np.load(hm_path, mmap_mode="r")
    hm_rows = [int(row["hm_row"]) for row in rows]
    if min(hm_rows) < 0 or max(hm_rows) >= hm.shape[0]:
        problems.append(f"{split}: hm_row is outside {hm_path.name}")
    n_terrains = len({row["terrain_id"] for row in rows})
    if hm.shape[0] != n_terrains:
        problems.append(f"{split}: heightmap rows {hm.shape[0]} != terrains {n_terrains}")
    if hm.ndim != 3 or hm.shape[1:] != (GRID, GRID):
        problems.append(f"{split}: heightmap shape is {hm.shape}, expected (N, {GRID}, {GRID})")
    for band in BANDS:
        for kind in (f"pl{band}", f"mask{band}"):
            path = root / f"{split}_{kind}.npy"
            if not path.is_file():
                problems.append(f"missing {path.name}")
                continue
            arr = np.load(path, mmap_mode="r")
            if arr.shape[0] != n:
                problems.append(f"{path.name} has {arr.shape[0]} rows, index has {n}")
            if kind.startswith("pl") and arr.shape[1:] != (GRID, GRID):
                problems.append(f"{path.name} shape is {arr.shape}")
            if kind.startswith("mask") and arr.shape[1] != GRID * GRID // 8:
                problems.append(f"{path.name} packed width is {arr.shape[1]}, expected 8192")


def _check_values(
    root: Path,
    split: str,
    rows: list[dict[str, str]],
    meta: dict,
    max_samples: int,
    problems: list[str],
) -> None:
    """Check height, pathloss range, masks, the 145 dB fill, and near-TX loss."""
    rng = np.random.default_rng(SAMPLE_SEED)
    chosen = _sample_indices(len(rows), max_samples, rng)
    hm = np.load(root / f"{split}_hm.npy", mmap_mode="r")
    hm_index = np.array([int(rows[i]["hm_row"]) for i in chosen])
    txs = np.array([[int(rows[i]["tx_row"]), int(rows[i]["tx_col"])] for i in chosen])
    heights = np.asarray(hm[hm_index], dtype=np.float32)
    hm_max = float(meta["heightmap_range_m"][1])
    h_min = float(heights.min())
    h_max = float(heights.max())
    print(f"{split} height: min {h_min:.3f} m, max {h_max:.3f} m (limit {hm_max:.1f})")
    if h_min < -1e-3 or h_max > hm_max + 1e-3:
        problems.append(f"{split} height {h_min:.3f}..{h_max:.3f} is outside 0..{hm_max}")

    official_n = meta.get("splits", {}).get(split, {}).get("samples_per_band")
    judge_share = (
        official_n is not None and len(rows) == int(official_n) and len(chosen) >= SHARE_MIN_MAPS
    )
    for band in BANDS:
        pl_path = root / f"{split}_pl{band}.npy"
        mask_path = root / f"{split}_mask{band}.npy"
        pl = np.asarray(np.load(pl_path, mmap_mode="r")[chosen], dtype=np.float32)
        packed = np.asarray(np.load(mask_path, mmap_mode="r")[chosen])
        masks = np.unpackbits(packed, axis=1).reshape(-1, GRID, GRID)
        _check_band(split, band, pl, masks, heights, txs, meta, judge_share, problems)


def _check_band(
    split: str,
    band: str,
    pl: np.ndarray,
    masks: np.ndarray,
    heights: np.ndarray,
    txs: np.ndarray,
    meta: dict,
    judge_share: bool,
    problems: list[str],
) -> None:
    """Check one band of the sampled maps and append any failures."""
    uniq = set(np.unique(masks).tolist())
    if not uniq <= {0, 1}:
        problems.append(f"{split} {band}: mask values {sorted(uniq)}")
    lo, hi = meta["pathloss_range_db_per_band"][band]
    pl_min, pl_max = float(np.min(pl)), float(np.max(pl))
    if pl_min < lo - 1e-3 or pl_max > hi + 1e-3:
        problems.append(f"{split} {band}: PL {pl_min:.2f}..{pl_max:.2f} is outside {lo}..{hi}")
    share = float(masks.mean())
    per_map = masks.reshape(len(masks), -1).mean(axis=1)
    ref = REF_VALID_SHARE[band]
    note = "checked" if judge_share else "sample only, not judged"
    print(
        f"{split} {band}: valid share {share:.4f} (reference {ref:.4f}, {note}), "
        f"lowest map {float(per_map.min()):.4f}, n={len(masks)}"
    )
    if judge_share and abs(share - ref) > REF_VALID_TOL[band]:
        problems.append(f"{split} {band}: valid share {share:.4f} is far from {ref:.4f}")

    if band == "58":
        invalid = masks == 0
        n_invalid = int(invalid.sum())
        if n_invalid == 0:
            print(f"{split} 58: no invalid pixels in the checked maps")
        else:
            filled = int(np.count_nonzero(invalid & (np.abs(pl - FILL_DB) <= FILL_ATOL_DB)))
            fill_share = filled / n_invalid
            print(f"{split} 58: invalid pixels at {FILL_DB:.1f} dB: {fill_share:.4f}")
            if fill_share < FILL_SHARE_MIN:
                problems.append(f"{split} 58: only {fill_share:.4f} of invalid pixels are 145 dB")

    freq = float(meta["bands_hz"][band])
    errors = _near_errors(heights, pl, masks, txs, freq)
    if errors.size == 0:
        problems.append(f"{split} {band}: no valid pixel within {NEAR_M:.0f} m of a TX")
        return
    close = float(np.mean(errors <= NEAR_TOL_DB))
    print(
        f"{split} {band}: near-TX |PL - FSPL| median {float(np.median(errors)):.2f} dB, "
        f"within {NEAR_TOL_DB:.0f} dB: {close:.3f} of {errors.size} pixels"
    )
    if close < NEAR_PASS_FRACTION:
        problems.append(
            f"{split} {band}: only {close:.3f} of near-TX pixels are within "
            f"{NEAR_TOL_DB:.0f} dB of FSPL"
        )


def _near_errors(
    heights: np.ndarray,
    pls: np.ndarray,
    masks: np.ndarray,
    txs: np.ndarray,
    freq_hz: float,
) -> np.ndarray:
    """Absolute PL error on valid pixels within 2 m of the TX."""
    ys = np.arange(GRID, dtype=np.float64)[:, None]
    xs = np.arange(GRID, dtype=np.float64)[None, :]
    parts: list[np.ndarray] = []
    for height, pl, mask, tx in zip(heights, pls, masks, txs, strict=True):
        row = int(tx[0])
        col = int(tx[1])
        rr = np.sqrt((ys - row) ** 2 + (xs - col) ** 2)
        near = rr <= NEAR_M
        z_tx = float(height[row, col]) + TX_H_M
        dist = np.sqrt(rr * rr + (height + RX_H_M - z_tx) ** 2)
        err = np.abs(pl - fspl_db(dist, freq_hz))
        take = near & (mask >= 0.5)
        if np.any(take):
            parts.append(err[take].reshape(-1))
    if not parts:
        return np.zeros((0,), dtype=np.float64)
    return np.concatenate(parts)


def _sample_indices(n: int, max_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Row indices to check. `max_samples` <= 0 or >= n means every row."""
    if max_samples <= 0 or max_samples >= n:
        return np.arange(n)
    return np.sort(rng.choice(n, size=max_samples, replace=False))


def _check_test_if_present(root: Path, meta: dict, problems: list[str]) -> None:
    """Check test inputs when test_index.csv exists. Missing test data is allowed."""
    index_path = root / "test_index.csv"
    if not index_path.is_file():
        print("test: no test_index.csv (inputs are optional in this copy)")
        return
    rows = read_index(index_path)
    print(f"test: {len(rows)} maps (inputs only)")
    _check_terrains("test", rows, meta, problems)
    hm_path = root / "test_hm.npy"
    if not hm_path.is_file():
        problems.append("missing test_hm.npy")
        return
    hm = np.load(hm_path, mmap_mode="r")
    n_terrains = len({row["terrain_id"] for row in rows})
    if hm.shape[0] != n_terrains:
        problems.append(f"test heightmap rows {hm.shape[0]} != terrains {n_terrains}")


def _save_figure(root: Path, rows: list[dict[str, str]], path: Path) -> None:
    """Save 6 train samples: height, both pathloss maps, both masks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(FIG_SEED)
    chosen = rng.choice(len(rows), size=min(N_FIG, len(rows)), replace=False)
    hm = np.load(root / "train_hm.npy", mmap_mode="r")
    pl415 = np.load(root / "train_pl415.npy", mmap_mode="r")
    pl58 = np.load(root / "train_pl58.npy", mmap_mode="r")
    mask415 = np.load(root / "train_mask415.npy", mmap_mode="r")
    mask58 = np.load(root / "train_mask58.npy", mmap_mode="r")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(chosen), 5, figsize=(12, 2.2 * len(chosen)), squeeze=False)
    titles = ("height", "PL 415", "mask 415", "PL 58", "mask 58")
    for row_i, index in enumerate(chosen):
        row = rows[int(index)]
        panels = [
            np.asarray(hm[int(row["hm_row"])], dtype=np.float32),
            np.asarray(pl415[int(index)], dtype=np.float32),
            np.unpackbits(np.asarray(mask415[int(index)])).reshape(GRID, GRID),
            np.asarray(pl58[int(index)], dtype=np.float32),
            np.unpackbits(np.asarray(mask58[int(index)])).reshape(GRID, GRID),
        ]
        for col, (image, title) in enumerate(zip(panels, titles, strict=True)):
            axes[row_i, col].imshow(image, cmap="viridis" if col % 2 == 0 else "gray")
            axes[row_i, col].set_title(title if row_i == 0 else "")
            axes[row_i, col].set_xticks([])
            axes[row_i, col].set_yticks([])
        axes[row_i, 0].set_ylabel(row["sample_id"], fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
