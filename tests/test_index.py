"""Index CSV and data-root search."""

import pytest

from raynet.index import find_data_root, read_index


def test_read_index_keeps_strings(tmp_path):
    """terrain_id stays a string, including the leading zeros."""
    path = tmp_path / "train_index.csv"
    path.write_text(
        "sample_id,terrain_id,tx_row,tx_col,hm_row\n00000_00,00007,3,4,1\n",
        encoding="utf-8",
    )
    rows = read_index(path)
    assert rows == [
        {
            "sample_id": "00000_00",
            "terrain_id": "00007",
            "tx_row": "3",
            "tx_col": "4",
            "hm_row": "1",
        }
    ]


def test_find_data_root_direct(tmp_path):
    """The folder that holds metadata.json is the root."""
    (tmp_path / "metadata.json").write_text("{}", encoding="utf-8")
    assert find_data_root(tmp_path) == tmp_path


def test_find_data_root_nested(tmp_path):
    """One extra folder level from a zip is found."""
    folder = tmp_path / "unzipped" / "LunarRM"
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text("{}", encoding="utf-8")
    assert find_data_root(tmp_path) == folder


def test_find_data_root_shallowest(tmp_path):
    """When two metadata files exist, the shallowest folder wins."""
    (tmp_path / "metadata.json").write_text("{}", encoding="utf-8")
    nested = tmp_path / "sub"
    nested.mkdir()
    (nested / "metadata.json").write_text("{}", encoding="utf-8")
    assert find_data_root(tmp_path) == tmp_path


def test_find_data_root_missing(tmp_path):
    """A clear error is raised when no metadata file exists."""
    with pytest.raises(FileNotFoundError):
        find_data_root(tmp_path)
