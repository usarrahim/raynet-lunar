"""Dev split: groups, fraction, seed, and no train/dev overlap."""

from collections import Counter

from raynet.index import read_index
from raynet.splits import load_terrains, make_dev_split, save_terrains, terrain_groups


def _rows(n_multi: int, n_single: int, tx_multi: int = 3) -> list[dict[str, str]]:
    rows = []
    for i in range(n_multi):
        for k in range(tx_multi):
            rows.append({"terrain_id": f"m{i:04d}", "tx_index": str(k)})
    for i in range(n_single):
        rows.append({"terrain_id": f"s{i:04d}", "tx_index": "0"})
    return rows


def test_groups_and_fraction():
    """5% of each group is taken, and at least one terrain when the group is small."""
    rows = _rows(40, 100)
    groups = terrain_groups(rows)
    assert groups["m0000"] == "multi"
    assert groups["s0000"] == "single"
    dev = make_dev_split(rows)
    assert sum(1 for tid in dev if groups[tid] == "multi") == 2  # round(0.05 * 40)
    assert sum(1 for tid in dev if groups[tid] == "single") == 5  # round(0.05 * 100)


def test_same_seed_same_split():
    """The same seed returns the same ids."""
    rows = _rows(40, 100)
    assert make_dev_split(rows) == make_dev_split(rows)


def test_no_overlap_between_train_and_dev():
    """Dev terrains are a subset of the training terrains and do not overlap the rest."""
    rows = _rows(40, 100)
    groups = terrain_groups(rows)
    dev = set(make_dev_split(rows))
    train = set(groups) - dev
    assert dev.isdisjoint(train)
    assert dev | train == set(groups)


def test_one_draw_keeps_the_whole_id():
    """A group that contributes one terrain must not split the id into characters."""
    rows = [{"terrain_id": f"{i:05d}"} for i in range(10)]
    dev = make_dev_split(rows)
    assert len(dev) == 1
    assert len(dev[0]) == 5


def test_save_and_load_skip_comments(tmp_path):
    """Comment lines and blank lines are not terrain ids."""
    path = tmp_path / "dev_terrains.txt"
    save_terrains(path, ["00010", "00002"], "multi: 1 terrains, 51 maps\n\nsingle: 1")
    text = path.read_text(encoding="utf-8")
    assert text.startswith("#")
    assert load_terrains(path) == {"00010", "00002"}


def test_real_dev_counts(data_root):
    """The training index gives 20 multi and 286 single dev terrains (1,306 maps)."""
    rows = read_index(data_root / "train_index.csv")
    ids = make_dev_split(rows)
    groups = terrain_groups(rows)
    multi = sum(1 for tid in ids if groups[tid] == "multi")
    single = sum(1 for tid in ids if groups[tid] == "single")
    assert (multi, single) == (20, 286)
    counts = Counter(row["terrain_id"] for row in rows)
    assert sum(counts[tid] for tid in ids) == 1306
