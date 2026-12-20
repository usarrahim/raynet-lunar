"""Train the official RadioWNet on our dev split, without copying its code.

The real val split is never opened. Official "val" is the dev terrains taken
from the training split.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from raynet.run_info import git_commit
from raynet.splits import load_terrains

OFFICIAL_COMMIT = "fa3ef9b"


def filter_samples(dataset, dev_ids: set[str], keep_dev: bool) -> None:
    """Keep or drop samples by terrain_id. samples are pairs (row index, band)."""
    chosen = []
    for row_index, band in dataset.samples:
        terrain_id = dataset.rows[row_index]["terrain_id"]
        inside = terrain_id in dev_ids
        if inside == keep_dev:
            chosen.append((row_index, band))
    dataset.samples = chosen


def terrains_of(dataset) -> set[str]:
    """Terrain ids still present in dataset.samples."""
    return {dataset.rows[row_index]["terrain_id"] for row_index, _band in dataset.samples}


def fill_official_defaults(args) -> None:
    """Same defaults as the official `if __name__` block. Refuse init-from auto."""
    if args.run_name is None:
        args.run_name = f"radiownet_{args.band}_{args.loss}_{args.phase}"
    if args.init_from is None and args.phase == "secondU":
        args.init_from = "auto"
    if args.init_from in ("none", "scratch", ""):
        args.init_from = None
    if args.init_from == "auto":
        raise SystemExit(
            "refusing --init-from auto: it prefers _best.pt, which was chosen on val. "
            "Pass the firstU _last.pt instead."
        )


def _sha1(path: Path) -> str:
    """SHA1 of a file."""
    digest = hashlib.sha1()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _official_commit(repo: Path) -> str:
    """Short hash of the clone, or the pin when git is not available."""
    import subprocess

    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return OFFICIAL_COMMIT


def load_train_module(repo: Path):
    """Import the clone's train.py as official_train.

    RadioUNet/modules.py imports torchvision. The stub covers a laptop that
    does not have it. Colab already has torchvision, so the stub does nothing there.
    """
    from raynet.models.official import _stub_torchvision

    _stub_torchvision()
    repo = repo.resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    path = repo / "train.py"
    spec = importlib.util.spec_from_file_location("official_train", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["official_train"] = module
    spec.loader.exec_module(module)
    return module


def _install_loaders(official, dev_file: Path, repo: Path) -> None:
    """Replace make_loaders so train excludes dev and 'val' is the dev terrains."""
    dev_ids = load_terrains(dev_file)

    def make_loaders(ld, args):
        """Official loader signature. The real val split is not constructed."""
        common = {"root": args.data_root, "band": args.band, "return_mask": True}
        train_ds = ld.LunarRadioMapDataset(
            split="train",
            augment=not args.no_augment,
            **common,
        )
        dev_ds = ld.LunarRadioMapDataset(split="train", augment=False, **common)
        filter_samples(train_ds, dev_ids, keep_dev=False)
        filter_samples(dev_ds, dev_ids, keep_dev=True)
        train_ids = terrains_of(train_ds)
        held_ids = terrains_of(dev_ds)
        if train_ids & held_ids:
            raise RuntimeError("train and dev share terrains")
        if not held_ids:
            raise RuntimeError("dev split is empty")
        print(f"samples: {len(train_ds)} train / {len(dev_ds)} dev")
        loader_kwargs = {
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "pin_memory": True,
            "persistent_workers": args.num_workers > 0,
            "drop_last": False,
        }
        train_loader = official.DataLoader(train_ds, shuffle=True, **loader_kwargs)
        dev_loader = official.DataLoader(dev_ds, shuffle=False, **loader_kwargs)
        payload = {
            "dev_file": str(dev_file),
            "dev_file_sha1": _sha1(dev_file),
            "our_commit": git_commit(),
            "official_commit": _official_commit(repo),
            "train_samples": len(train_ds),
            "dev_samples": len(dev_ds),
            "run_name": args.run_name,
        }
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        name = f"{args.run_name}_wrapper.json"
        (out / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return train_loader, dev_loader, train_ds

    official.make_loaders = make_loaders


def main(argv: list[str] | None = None) -> int:
    """CLI. Everything after -- is parsed by the official build_parser."""
    parser = argparse.ArgumentParser(description="Train the official model on our dev split.")
    parser.add_argument("--official", required=True, help="Clone of the official repo.")
    parser.add_argument("--dev-file", default="splits/dev_terrains.txt")
    parser.add_argument("official_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    theirs = list(args.official_args)
    if theirs and theirs[0] == "--":
        theirs = theirs[1:]
    repo = Path(args.official)
    official = load_train_module(repo)
    parsed = official.build_parser().parse_args(theirs)
    fill_official_defaults(parsed)
    _install_loaders(official, Path(args.dev_file), repo)
    official.main(parsed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
