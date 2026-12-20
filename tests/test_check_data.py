"""Data checks on a tiny synthetic folder, plus the free-space test vectors."""

from pathlib import Path

import numpy as np

from raynet.check_data import fspl_db, main
from raynet.data import GRID


def _metadata() -> str:
    return """{
      "heightmap_range_m": [0.0, 496.0],
      "pathloss_range_db": [20.0, 228.0],
      "pathloss_range_db_per_band": {"415": [20.0, 193.0], "58": [43.0, 228.0]},
      "bands_hz": {"415": 415000000.0, "58": 5775000000.0}
    }"""


def _write_split(root: Path, split: str, height0: float, freq: dict[str, float]) -> None:
    n = 2
    rows = []
    heights = []
    yy = np.arange(GRID, dtype=np.float64)[:, None]
    xx = np.arange(GRID, dtype=np.float64)[None, :]
    pls = {band: [] for band in freq}
    masks = {band: [] for band in freq}
    for i in range(n):
        tx_row, tx_col = 128, 120 + i
        height = np.full((GRID, GRID), 5.0, dtype=np.float32)
        height[0, 0] = height0
        heights.append(height)
        terrain_id = f"{i:05d}"
        rows.append(
            f"{terrain_id}_00,{terrain_id},0,single,{tx_row},{tx_col},"
            f"pl415/x.npy,pl58/x.npy,{i}"
        )
        rr = np.sqrt((yy - tx_row) ** 2 + (xx - tx_col) ** 2)
        z_tx = float(height[tx_row, tx_col]) + 3.0
        dist = np.sqrt(rr**2 + (height + 1.0 - z_tx) ** 2)
        for band, hz in freq.items():
            pl = fspl_db(dist, hz).astype(np.float32)
            mask = np.ones((GRID, GRID), dtype=np.uint8)
            if band == "58":
                mask[:8, :] = 0
                pl[:8, :] = 145.0
            pls[band].append(pl)
            masks[band].append(np.packbits(mask.reshape(-1)))
    header = "sample_id,terrain_id,tx_index,group,tx_row,tx_col,pl415,pl58,hm_row\n"
    (root / f"{split}_index.csv").write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    np.save(root / f"{split}_hm.npy", np.stack(heights))
    for band in freq:
        np.save(root / f"{split}_pl{band}.npy", np.stack(pls[band]).astype(np.float16))
        np.save(root / f"{split}_mask{band}.npy", np.stack(masks[band]))


def write_synth(root: Path, height0: float = 5.0) -> None:
    """A small train and val folder whose pathloss is free-space loss."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "metadata.json").write_text(_metadata(), encoding="utf-8")
    freq = {"415": 415e6, "58": 5.775e9}
    _write_split(root, "train", height0, freq)
    _write_split(root, "val", height0, freq)


def test_fspl_vectors():
    """Free-space values from BUILD_PLAN section 6.3, within 0.01 dB."""
    got = [float(fspl_db(d, 415e6)) for d in (1, 2, 10, 100)]
    assert np.allclose(got, [24.811, 30.832, 44.811, 64.811], atol=0.01)
    got = [float(fspl_db(d, 5.775e9)) for d in (1, 2, 10, 100)]
    assert np.allclose(got, [47.681, 53.702, 67.681, 87.681], atol=0.01)


def test_synth_passes(tmp_path, capsys):
    """A consistent tiny folder passes, including the figure."""
    write_synth(tmp_path)
    fig = tmp_path / "samples.png"
    code = main(["--root", str(tmp_path), "--max-samples", "10", "--fig", str(fig)])
    out = capsys.readouterr().out
    assert code == 0
    assert out.strip().splitlines()[-1] == "RESULT: PASS"
    assert fig.is_file()


def test_negative_height_fails(tmp_path, capsys):
    """A height below zero is a failure."""
    write_synth(tmp_path, height0=-1.0)
    code = main(["--root", str(tmp_path), "--max-samples", "10"])
    out = capsys.readouterr().out
    assert code == 1
    assert "RESULT: FAIL" in out
    assert "height" in out


def test_missing_root_fails(tmp_path, capsys):
    """No metadata file is a failure, not a traceback."""
    code = main(["--root", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 1
    assert out.strip().splitlines()[-1] == "RESULT: FAIL"
