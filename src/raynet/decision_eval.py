"""Which TX would each rule pick, and how far is that from the best true site.

Terrains with 51 transmitters are the real question. Tests use a smaller minimum.
Random is the exact average over sites, not one draw. A missing model is left out.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from raynet.index import find_data_root

THRESHOLDS = (90.0, 100.0, 110.0, 120.0)
RECALL_K = (1, 3, 5, 10)


def expected_random_recall(n_sites: int, k: int) -> float:
    """Chance a uniform random site is among the K best."""
    if n_sites <= 0:
        return 0.0
    return min(k, n_sites) / n_sites


def _order(true_share: np.ndarray) -> list[int]:
    """Best true coverage first. Equal coverage keeps the lower index."""
    return sorted(range(len(true_share)), key=lambda index: (-float(true_share[index]), index))


def score_sites(true_share: np.ndarray, picks: dict[str, int]) -> dict:
    """Regret in percentage points, rank, and recall@K for one terrain and one threshold."""
    true_share = np.asarray(true_share, dtype=np.float64)
    n_sites = len(true_share)
    best = float(true_share.max()) if n_sites else 0.0
    ranking = _order(true_share)
    out = {}
    for name, index in picks.items():
        rank = ranking.index(index) + 1
        row = {
            "index": int(index),
            "regret_pp": (best - float(true_share[index])) * 100.0,
            "rank": rank,
        }
        for k in RECALL_K:
            row[f"recall_at_{k}"] = 1.0 if index in ranking[:k] else 0.0
        out[name] = row
    if n_sites:
        out["random"] = {
            "regret_pp": float((best - true_share).mean() * 100.0),
            **{f"recall_at_{k}": expected_random_recall(n_sites, k) for k in RECALL_K},
        }
    return out


def coverage_share(pl: np.ndarray, mask: np.ndarray, threshold: float) -> float:
    """Valid pixels at or under the threshold, divided by every pixel in the map."""
    valid = np.asarray(mask) > 0.5
    covered = valid & (np.asarray(pl) <= threshold)
    return float(np.count_nonzero(covered)) / pl.size


def bootstrap_ci(values: list[float], draws: int = 1000, seed: int = 0) -> list[float] | None:
    """95% CI of the mean, terrains resampled with replacement."""
    if not values:
        return None
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=np.float64)
    means = []
    for _ in range(draws):
        pick = rng.choice(array, size=len(array), replace=True)
        means.append(float(pick.mean()))
    low, high = np.quantile(means, [0.025, 0.975])
    return [float(low), float(high)]


def _selectors_for_maps(height, tx, pl, mask, predictors: dict, threshold: float) -> dict[str, int]:
    """Index each rule would pick. Predictors map a name to a callable (height, tx) -> pl maps."""
    true = np.array([coverage_share(pl[i], mask[i], threshold) for i in range(len(tx))])
    picks = {}
    ground = [float(height[round(site[0]), round(site[1])]) for site in tx]
    picks["highest_ground"] = int(np.argmax(ground)) if ground else 0
    # One terrain, many TX sites: repeat the height map once per site.
    heights = np.broadcast_to(height, (len(tx), *height.shape))
    for name, predict in predictors.items():
        pred = predict(heights, tx)
        shares = [coverage_share(pred[i], mask[i], threshold) for i in range(len(tx))]
        best = -1.0
        choice = 0
        for index, share in enumerate(shares):
            if share > best:
                best = share
                choice = index
        picks[name] = choice
    return true, picks


def evaluate_arrays(true_by_threshold: dict, picks_by_threshold: dict) -> dict:
    """Score precomputed shares. Used by the tests and by the dataset loop."""
    report = {}
    for threshold, true in true_by_threshold.items():
        picks = picks_by_threshold[threshold]
        report[str(int(threshold))] = score_sites(np.asarray(true), picks)
    return report


def _terrain_groups(dataset, min_sites: int, max_terrains: int | None, max_sites: int | None):
    """(terrain id, dataset indices) for terrains that have enough transmitters."""
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(dataset.rows):
        groups.setdefault(row["terrain_id"], []).append(index)
    chosen = []
    for terrain_id in sorted(groups):
        indices = groups[terrain_id]
        if len(indices) < min_sites:
            continue
        if max_sites is not None:
            indices = indices[:max_sites]
        chosen.append((terrain_id, indices))
        if max_terrains is not None and len(chosen) >= max_terrains:
            break
    return chosen


def write_decision(
    data_root: Path | str,
    out_dir: Path | str,
    split: str = "dev",
    dev_file: Path | str = "splits/dev_terrains.txt",
    band: str = "58",
    runs: list[Path] | None = None,
    coeffs: Path | str | None = None,
    min_sites: int = 51,
    max_terrains: int | None = None,
    max_sites: int | None = None,
    device: str = "cpu",
) -> Path:
    """Write decision_<split>.md and the per-terrain CSV. Missing runs are omitted."""
    from raynet.data import LunarRMDataset, make_datasets
    from raynet.engine import prior_predictor, run_predictor

    root = find_data_root(data_root)
    if split == "dev":
        data = make_datasets(root, band, dev_file, augment=False)["dev"]
    else:
        data = LunarRMDataset(root, split, band)
    predictors = {}
    if coeffs is not None and Path(coeffs).is_file():
        prior = prior_predictor(band, coeffs, device)

        def _prior(height, tx, _model=prior):
            pred = _model.predict(height, tx)
            return pred.pl_db

        predictors["E1b"] = _prior
    for run in runs or []:
        run = Path(run)
        if not (run / "last.pt").is_file():
            continue
        model = run_predictor(run, device)

        def _run(height, tx, _model=model):
            return _model.predict(height, tx).pl_db

        predictors[run.name] = _run
    groups = _terrain_groups(data, min_sites, max_terrains, max_sites)
    per_terrain = []
    regrets: dict[str, dict[str, list[float]]] = {}
    for terrain_id, indices in groups:
        items = [data.get(index) for index in indices]
        height = items[0]["height"][0]
        tx = np.stack([item["tx"] for item in items])
        pl = np.stack([item["pl"][0] for item in items])
        mask = np.stack([item["mask"][0] for item in items])
        for threshold in THRESHOLDS:
            true, picks = _selectors_for_maps(height, tx, pl, mask, predictors, threshold)
            scored = score_sites(true, picks)
            for name, row in scored.items():
                key = str(int(threshold))
                regrets.setdefault(key, {}).setdefault(name, []).append(row["regret_pp"])
                per_terrain.append(
                    {
                        "terrain_id": terrain_id,
                        "threshold_db": int(threshold),
                        "selector": name,
                        "regret_pp": row["regret_pp"],
                        "rank": row.get("rank", ""),
                        **{key: row[key] for key in row if key.startswith("recall_at_")},
                    }
                )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"decision_{split}_per_terrain.csv"
    _write_csv(csv_path, per_terrain)
    summary = {}
    for threshold, by_name in regrets.items():
        summary[threshold] = {}
        for name, values in by_name.items():
            summary[threshold][name] = {
                "mean_regret_pp": float(np.mean(values)) if values else None,
                "ci95": bootstrap_ci(values),
                "n_terrains": len(values),
            }
    text = _render(split, band, min_sites, len(groups), summary, list(predictors))
    md_path = out_dir / f"decision_{split}.md"
    md_path.write_text(text, encoding="utf-8")
    payload = json.dumps(summary, indent=2) + "\n"
    (out_dir / f"decision_{split}.json").write_text(payload, encoding="utf-8")
    return md_path


def _write_csv(path: Path, rows: list[dict]) -> None:
    """Per-terrain rows. An empty study still gets a header."""
    import csv

    fields = [
        "terrain_id",
        "threshold_db",
        "selector",
        "regret_pp",
        "rank",
        "recall_at_1",
        "recall_at_3",
        "recall_at_5",
        "recall_at_10",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _render(split, band, min_sites, n_terrains, summary, models) -> str:
    """Markdown. No terrains means TBD, not a zero."""
    lines = [
        f"# Decision evaluation ({split}, band {band})",
        "",
        f"Terrains with at least {min_sites} transmitters: {n_terrains}.",
        "Random regret and recall are exact expectations, not one draw.",
        "Denominator of coverage is every pixel. Invalid pixels are not covered.",
        "",
    ]
    if n_terrains == 0:
        lines.append("TBD")
        lines.append("")
        return "\n".join(lines)
    if not models:
        lines.append("No checkpoint was available. highest_ground and random are still scored.")
        lines.append("")
    for threshold, by_name in summary.items():
        lines.append(f"## {threshold} dB")
        lines.append("")
        lines.append("| selector | mean regret pp | 95% CI |")
        lines.append("|---|---|---|")
        for name, row in by_name.items():
            mean = "TBD" if row["mean_regret_pp"] is None else f"{row['mean_regret_pp']:.3f}"
            ci = "TBD" if row["ci95"] is None else row["ci95"]
            lines.append(f"| {name} | {mean} | {ci} |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI. `--max-terrains` keeps a run short."""
    parser = argparse.ArgumentParser(description="Regret of TX-picking rules on multi-TX terrains.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split", default="dev", choices=("dev", "val"))
    parser.add_argument("--dev-file", default="splits/dev_terrains.txt")
    parser.add_argument("--band", default="58", choices=("58", "415"))
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--coeffs", default=None)
    parser.add_argument("--out", default="results")
    parser.add_argument("--min-sites", type=int, default=51)
    parser.add_argument("--max-terrains", type=int, default=None)
    parser.add_argument("--max-sites", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    path = write_decision(
        args.data_root,
        args.out,
        split=args.split,
        dev_file=args.dev_file,
        band=args.band,
        runs=[Path(item) for item in args.run],
        coeffs=args.coeffs,
        min_sites=args.min_sites,
        max_terrains=args.max_terrains,
        max_sites=args.max_sites,
        device=args.device,
    )
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
