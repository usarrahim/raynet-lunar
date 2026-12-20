"""Dihedral transforms and a tiny synthetic dataset."""

import pickle
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from raynet.data import (
    GRID,
    LunarRMDataset,
    dihedral,
    dihedral_point,
    make_datasets,
)


def test_dihedral_keeps_height_at_tx():
    """All 8 transforms keep the height value that sits on the transmitter."""
    rng = np.random.default_rng(0)
    height = rng.normal(size=(1, 32, 32)).astype(np.float32)
    row, col = 10, 20
    for k in range(8):
        moved = dihedral(height, k)
        new_row, new_col = dihedral_point(row, col, k, n=32)
        assert moved[0, new_row, new_col] == height[0, row, col]


def test_dihedral_point_matches_one_hot():
    """dihedral_point lands on the single 1 of a transformed one-hot map."""
    n = 16
    row, col = 3, 5
    one_hot = np.zeros((n, n), dtype=np.float32)
    one_hot[row, col] = 1.0
    for k in range(8):
        moved = dihedral(one_hot, k)
        new_row, new_col = dihedral_point(row, col, k, n=n)
        assert moved.sum() == 1.0
        assert moved[new_row, new_col] == 1.0


def _write_split(root: Path, split: str, terrains: list[tuple[str, list[tuple[int, int]]]]) -> None:
    """Write one flat split. Each terrain is (terrain_id, [(tx_row, tx_col), ...])."""
    rows = []
    heights = []
    pls = []
    masks = []
    for hm_row, (terrain_id, sites) in enumerate(terrains):
        height = np.full((GRID, GRID), hm_row + 1.0, dtype=np.float32)
        for tx_row, tx_col in sites:
            height[tx_row, tx_col] = 40.0 + hm_row
        heights.append(height)
        for tx_index, (tx_row, tx_col) in enumerate(sites):
            sample_id = f"{terrain_id}_{tx_index:02d}"
            rows.append(
                f"{sample_id},{terrain_id},{tx_index},single,{tx_row},{tx_col},"
                f"pl415/{sample_id}.npy,pl58/{sample_id}.npy,{hm_row}"
            )
            pl = np.full((GRID, GRID), 50.0 + tx_index, dtype=np.float16)
            pls.append(pl.astype(np.float32))
            mask = np.ones((GRID, GRID), dtype=np.uint8)
            masks.append(np.packbits(mask.reshape(-1)))
    header = "sample_id,terrain_id,tx_index,group,tx_row,tx_col,pl415,pl58,hm_row\n"
    (root / f"{split}_index.csv").write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    np.save(root / f"{split}_hm.npy", np.stack(heights))
    for band in ("415", "58"):
        np.save(root / f"{split}_pl{band}.npy", np.stack(pls).astype(np.float16))
        np.save(root / f"{split}_mask{band}.npy", np.stack(masks))


def write_tiny_dataset(root: Path) -> None:
    """Two training terrains (one with two TX) and one val terrain."""
    root.mkdir(parents=True, exist_ok=True)
    _write_split(
        root,
        "train",
        [("00010", [(10, 20), (30, 40)]), ("00011", [(50, 60)])],
    )
    _write_split(root, "val", [("00099", [(8, 9)])])


def test_dataset_item_shape_and_dtype(tmp_path):
    """A sample has the documented shapes and float32 arrays."""
    write_tiny_dataset(tmp_path)
    data = LunarRMDataset(tmp_path, "train", "415")
    item = data.get(0, k=0)
    assert item["height"].shape == (1, GRID, GRID)
    assert item["pl"].shape == (1, GRID, GRID)
    assert item["mask"].shape == (1, GRID, GRID)
    assert item["tx"].shape == (2,)
    assert item["height"].dtype == np.float32
    assert item["pl"].dtype == np.float32
    assert item["mask"].dtype == np.float32
    assert item["tx"].dtype == np.float32
    assert item["k"] == 0
    assert item["terrain_id"] == "00010"
    row, col = int(item["tx"][0]), int(item["tx"][1])
    assert (row, col) == (10, 20)
    assert item["height"][0, row, col] == np.float32(40.0)


def test_get_keeps_tx_height_for_every_k(tmp_path):
    """After a transform, the height at the new TX equals the old height."""
    write_tiny_dataset(tmp_path)
    data = LunarRMDataset(tmp_path, "train", "58")
    original = data.get(0, k=0)
    old_row, old_col = 10, 20
    for k in range(8):
        item = data.get(0, k=k)
        row, col = int(item["tx"][0]), int(item["tx"][1])
        assert item["height"][0, row, col] == original["height"][0, old_row, old_col]
        assert item["k"] == k


def test_filter_and_make_datasets(tmp_path):
    """exclude and terrains filter rows. Train and dev do not share a terrain."""
    write_tiny_dataset(tmp_path)
    only = LunarRMDataset(tmp_path, "train", "415", terrains={"00011"})
    assert len(only) == 1
    assert only.get(0)["terrain_id"] == "00011"
    dropped = LunarRMDataset(tmp_path, "train", "415", exclude={"00010"})
    assert len(dropped) == 1

    dev_file = tmp_path / "dev.txt"
    dev_file.write_text("# comment\n\n00010\n", encoding="utf-8")
    parts = make_datasets(tmp_path, "415", dev_file, augment=False)
    train_ids = {parts["train"].get(i)["terrain_id"] for i in range(len(parts["train"]))}
    dev_ids = {parts["dev"].get(i)["terrain_id"] for i in range(len(parts["dev"]))}
    assert train_ids == {"00011"}
    assert dev_ids == {"00010"}
    assert train_ids.isdisjoint(dev_ids)
    assert len(parts["val"]) == 1


def test_pickle_drops_open_arrays(tmp_path):
    """A pickled dataset does not keep memory maps, and still returns a sample."""
    write_tiny_dataset(tmp_path)
    data = LunarRMDataset(tmp_path, "train", "415", max_items=1)
    _ = data[0]
    restored = pickle.loads(pickle.dumps(data))
    assert restored._hm is None
    item = restored[0]
    assert item["pl"].shape == (1, GRID, GRID)


def test_getitem_pair_selects_k(tmp_path):
    """An int index keeps k at 0. A pair (idx, k) selects that transform."""
    write_tiny_dataset(tmp_path)
    data = LunarRMDataset(tmp_path, "train", "415", augment=True)
    assert data[0]["k"] == 0
    turned = data[(0, 1)]
    assert turned["k"] == 1
    assert not np.array_equal(turned["height"], data[0]["height"])


def test_dataloader_batch_has_no_writable_warning(tmp_path):
    """A DataLoader batch does not warn that the numpy arrays are not writable."""
    write_tiny_dataset(tmp_path)
    data = LunarRMDataset(tmp_path, "train", "415")
    loader = DataLoader(data, batch_size=2, num_workers=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        batch = next(iter(loader))
    texts = [str(item.message) for item in caught]
    assert not any("not writable" in text for text in texts)
    assert batch["height"].shape == (2, 1, GRID, GRID)
    assert batch["height"].dtype == torch.float32


def test_test_split_is_refused(tmp_path):
    """The hidden test targets cannot be loaded as a training split."""
    write_tiny_dataset(tmp_path)
    with pytest.raises(ValueError):
        LunarRMDataset(tmp_path, "test", "415")
