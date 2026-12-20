"""LunarRM dataset and the 8 dihedral transforms.

Normalization is not done here. The model wrapper scales the inputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import numpy as np
from torch.utils.data import Dataset

from raynet.index import read_index
from raynet.splits import load_terrains

GRID, BANDS = 256, ("415", "58")


def dihedral(a: np.ndarray, k: int) -> np.ndarray:
    """Transform k (0..7) of the last two axes: optional left-right flip, then k%4 x rot90."""
    if k >= 4:
        a = a[..., :, ::-1]
    return np.ascontiguousarray(np.rot90(a, k % 4, axes=(-2, -1)))


def dihedral_point(row: int, col: int, k: int, n: int = GRID) -> tuple[int, int]:
    """Where pixel (row, col) goes under dihedral(., k)."""
    if k >= 4:
        col = n - 1 - col
    for _ in range(k % 4):  # np.rot90 counter-clockwise: (r, c) -> (n-1-c, r)
        row, col = n - 1 - col, row
    return row, col


class Sample(TypedDict):
    """One map returned by LunarRMDataset."""

    height: np.ndarray
    tx: np.ndarray
    pl: np.ndarray
    mask: np.ndarray
    band: str
    sample_id: str
    terrain_id: str
    k: int


class LunarRMDataset(Dataset):
    """One band of flat LunarRM arrays. Arrays are memory-mapped on first read."""

    def __init__(
        self,
        root: Path | str,
        split: str,
        band: str,
        terrains: set[str] | list[str] | None = None,
        exclude: set[str] | list[str] | None = None,
        augment: bool = False,
        max_items: int | None = None,
    ) -> None:
        """Keep rows whose terrain is allowed, then drop the dev terrains when asked."""
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be train, val, or test, got {split!r}")
        if band not in BANDS:
            raise ValueError(f"band must be one of {BANDS}, got {band!r}")
        if split == "test":
            raise ValueError("the test split has no targets")

        self.root = Path(root)
        self.split = split
        self.band = band
        self.augment = augment
        index_path = self.root / f"{split}_index.csv"
        if not index_path.is_file():
            raise FileNotFoundError(f"missing {index_path}")

        keep = set(terrains) if terrains is not None else None
        drop = set(exclude) if exclude is not None else None
        self.rows: list[dict[str, str]] = []
        self.indices: list[int] = []
        for index, row in enumerate(read_index(index_path)):
            terrain_id = row["terrain_id"]
            if keep is not None and terrain_id not in keep:
                continue
            if drop is not None and terrain_id in drop:
                continue
            self.rows.append(row)
            self.indices.append(index)
        if max_items is not None:
            self.rows = self.rows[:max_items]
            self.indices = self.indices[:max_items]
        if not self.rows:
            raise ValueError(f"no rows left in {split} band {band}")

        self._hm = None
        self._pl = None
        self._mask = None

    def __len__(self) -> int:
        """Number of maps left after the terrain filter."""
        return len(self.rows)

    def __getstate__(self) -> dict:
        """Drop open memory maps so Windows DataLoader workers can pickle the dataset."""
        state = dict(self.__dict__)
        state["_hm"] = None
        state["_pl"] = None
        state["_mask"] = None
        return state

    def __setstate__(self, state: dict) -> None:
        """Restore a worker copy with the memory maps still closed."""
        self.__dict__.update(state)
        self._hm = None
        self._pl = None
        self._mask = None

    def _open(self) -> None:
        """Open the three arrays once per process."""
        if self._hm is not None:
            return
        hm_path = self.root / f"{self.split}_hm.npy"
        pl_path = self.root / f"{self.split}_pl{self.band}.npy"
        mask_path = self.root / f"{self.split}_mask{self.band}.npy"
        for path in (hm_path, pl_path, mask_path):
            if not path.is_file():
                raise FileNotFoundError(f"missing {path}")
        self._hm = np.load(hm_path, mmap_mode="r")
        self._pl = np.load(pl_path, mmap_mode="r")
        self._mask = np.load(mask_path, mmap_mode="r")

    def get(self, idx: int, k: int = 0) -> Sample:
        """Return one sample after dihedral transform `k` (0 means no change)."""
        self._open()
        assert self._hm is not None and self._pl is not None and self._mask is not None
        row = self.rows[idx]
        source = self.indices[idx]
        tx_row = int(row["tx_row"])
        tx_col = int(row["tx_col"])
        # np.array(..., copy=True): a memmap view is not writable, and numpy 2
        # does not copy when the dtype already matches. DataLoader warns on that.
        height = np.array(self._hm[int(row["hm_row"])], dtype=np.float32, copy=True)
        pl = np.array(self._pl[source], dtype=np.float32, copy=True)
        packed = np.array(self._mask[source], copy=True)
        mask = np.unpackbits(packed).reshape(GRID, GRID).astype(np.float32)
        height = dihedral(height, k)[None]
        pl = dihedral(pl, k)[None]
        mask = dihedral(mask, k)[None]
        new_row, new_col = dihedral_point(tx_row, tx_col, k)
        return {
            "height": height,
            "tx": np.array([new_row, new_col], dtype=np.float32),
            "pl": pl,
            "mask": mask,
            "band": self.band,
            "sample_id": row["sample_id"],
            "terrain_id": row["terrain_id"],
            "k": int(k),
        }

    def __getitem__(self, index: int | tuple[int, int]) -> Sample:
        """Return one sample. A pair (idx, k) selects the dihedral transform."""
        if isinstance(index, tuple):
            idx, k = index
            return self.get(int(idx), int(k))
        return self.get(int(index), 0)


def make_datasets(
    root: Path | str,
    band: str,
    dev_file: Path | str,
    augment: bool = True,
) -> dict[str, LunarRMDataset]:
    """Train (augmented, dev terrains removed), dev, and val (no augmentation)."""
    dev_ids = load_terrains(dev_file)
    return {
        "train": LunarRMDataset(root, "train", band, exclude=dev_ids, augment=augment),
        "dev": LunarRMDataset(root, "train", band, terrains=dev_ids, augment=False),
        "val": LunarRMDataset(root, "val", band, augment=False),
    }
