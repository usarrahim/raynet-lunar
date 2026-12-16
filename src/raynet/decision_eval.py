"""Decision quality: does a predictor pick a good TX site? (P5.4, docs/10_PRODUCT_PLAN.md §7)

Many terrains have 51 transmitters, each with a ray-traced map. On each such terrain:
  - a selector scores the 51 sites and picks the best one (lowest index on a tie),
  - the TRUE coverage of every site comes from the ground truth,
  - regret = best true coverage - true coverage of the picked site (percentage points).
Covered pixel: PL <= threshold. True coverage counts only valid ray-traced pixels
(mask == 1); pixels the ray tracer did not resolve count as NOT covered (conservative).
Both coverages are shares of all 256 x 256 pixels, so every site uses the same denominator.

Usage:
  python -m raynet.decision_eval --data-root data/LunarRM --split dev [--run runs/E3_58_s0 ...]
Writes results/decision_<split>.md and results/decision_<split>_per_terrain.csv.
Tune and decide on dev; val is only for the final report.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from raynet.data import LunarRMDataset, make_datasets
from raynet.engine import Predictor, prior_predictor, run_predictor
from raynet.run_info import git_commit

THRESHOLDS_DB = (90.0, 100.0, 110.0, 120.0)
RECALL_K = (1, 3, 5, 10)
N_TX = 51  # transmitters on a multi-TX terrain

# a selector returns scores (n_sites, n_thresholds): higher = better site
Selector = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass
class Terrain:
    """All sites of one multi-TX terrain."""

    terrain_id: str
    height: np.ndarray  # (256, 256) metres
    tx: np.ndarray  # (n, 2) (row, col)
    pl: np.ndarray  # (n, 256, 256) true pathloss dB
    mask: np.ndarray  # (n, 256, 256) bool, valid ray-traced pixels


def multi_tx_terrains(ds: LunarRMDataset, n_tx: int = N_TX) -> dict[str, list[int]]:
    """Dataset indices grouped by terrain, only for terrains with exactly n_tx maps."""
    groups: dict[str, list[int]] = defaultdict(list)
    for k, (_, row) in enumerate(ds.items):
        groups[row["terrain_id"]].append(k)
    return {t: ks for t, ks in sorted(groups.items()) if len(ks) == n_tx}


def load_terrain(ds: LunarRMDataset, terrain_id: str, idxs: list[int]) -> Terrain:
    """Read the maps of one terrain (no augmentation)."""
    items = [ds.get(k) for k in idxs]
    return Terrain(terrain_id, items[0]["height"][0].numpy(),
                   np.stack([it["tx"].numpy() for it in items]),
                   np.stack([it["pl"][0].numpy() for it in items]),
                   np.stack([it["mask"][0].numpy() > 0.5 for it in items]))


def coverage_share(pl: np.ndarray, thresholds: tuple[float, ...],
                   valid: np.ndarray | None = None) -> np.ndarray:
    """(n, T) share of all pixels with PL <= threshold (and valid, if a mask is given)."""
    n_pix = pl.shape[-1] * pl.shape[-2]
    out = []
    for th in thresholds:
        ok = pl <= th
        if valid is not None:
            ok &= valid
        out.append(ok.reshape(len(pl), -1).sum(axis=1) / n_pix)
    return np.stack(out, axis=1)


def predictor_selector(predictor: Predictor, thresholds: tuple[float, ...]) -> Selector:
    """Score = predicted coverage share (the model does not know the ray-tracer mask)."""
    def score(height: np.ndarray, tx: np.ndarray) -> np.ndarray:
        heights = np.repeat(height[None], len(tx), axis=0)
        return coverage_share(predictor.predict(heights, tx).pl_db, thresholds)
    return score


def highest_site_selector(n_thresholds: int) -> Selector:
    """Rule of thumb: put the TX on the highest ground (same score for every threshold)."""
    def score(height: np.ndarray, tx: np.ndarray) -> np.ndarray:
        h = height[tx[:, 0].astype(int), tx[:, 1].astype(int)]
        return np.repeat(h[:, None], n_thresholds, axis=1)
    return score


def pick(scores: np.ndarray) -> np.ndarray:
    """Index of the best site per threshold; np.argmax keeps the lowest index on a tie."""
    return np.argmax(scores, axis=0)


def terrain_rows(t: Terrain, name: str, scores: np.ndarray, true: np.ndarray,
                 thresholds: tuple[float, ...]) -> list[dict]:
    """One row per threshold: regret, rank of the picked site, recall@K of the true best."""
    rows = []
    for j, th in enumerate(thresholds):
        chosen = int(pick(scores[:, j : j + 1])[0])
        best = float(true[:, j].max())
        rank = int((true[:, j] > true[chosen, j]).sum()) + 1  # 1 = a truly best site
        order = np.argsort(-scores[:, j], kind="stable")
        best_sites = set(np.flatnonzero(true[:, j] == best))
        row = {"terrain_id": t.terrain_id, "selector": name, "threshold_db": th,
               "picked": chosen, "true_cov_picked": float(true[chosen, j]), "true_cov_best": best,
               "regret_pp": 100.0 * (best - float(true[chosen, j])), "rank": rank}
        row.update({f"recall@{k}": int(bool(best_sites & set(order[:k].tolist())))
                    for k in RECALL_K})
        rows.append(row)
    return rows


def random_recall(n: int, n_best: int, k: int) -> float:
    """Chance that k random sites (without repeats) include at least one of n_best best sites."""
    miss = 1.0
    for i in range(min(k, n)):
        miss *= max(n - n_best - i, 0) / (n - i)
    return 1.0 - miss


def random_rows(t: Terrain, true: np.ndarray, thresholds: tuple[float, ...]) -> list[dict]:
    """Expected values for a uniformly random site (exact, no sampling)."""
    rows = []
    for j, th in enumerate(thresholds):
        best = float(true[:, j].max())
        row = {"terrain_id": t.terrain_id, "selector": "random (expected)", "threshold_db": th,
               "picked": -1, "true_cov_picked": float(true[:, j].mean()), "true_cov_best": best,
               "regret_pp": 100.0 * (best - float(true[:, j].mean())),
               "rank": float(np.mean([(true[:, j] > v).sum() + 1 for v in true[:, j]]))}
        n_best = int((true[:, j] == best).sum())
        row.update({f"recall@{k}": random_recall(len(true), n_best, k) for k in RECALL_K})
        rows.append(row)
    return rows


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap interval of the mean (resampling terrains)."""
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarize(rows: list[dict]) -> list[dict]:
    """Mean regret (with 95% CI), share of best picks and recall@K per selector and threshold."""
    groups: dict[tuple[str, float], list[dict]] = defaultdict(list)
    for r in rows:
        groups[(r["selector"], r["threshold_db"])].append(r)
    out = []
    for (name, th), rs in groups.items():
        reg = np.array([r["regret_pp"] for r in rs])
        lo, hi = bootstrap_ci(reg)
        s = {"selector": name, "threshold_db": th, "terrains": len(rs),
             "mean_regret_pp": float(reg.mean()), "ci_low": lo, "ci_high": hi,
             "median_regret_pp": float(np.median(reg)),
             "best_pick_share": float(np.mean([r["rank"] == 1 for r in rs])),
             "mean_true_best_pct": 100.0 * float(np.mean([r["true_cov_best"] for r in rs]))}
        s.update({f"recall@{k}": float(np.mean([r[f"recall@{k}"] for r in rs])) for k in RECALL_K})
        out.append(s)
    return out


def report(summary: list[dict], split: str, band: str, commit: str) -> str:
    """Markdown report; every number comes from `summary`."""
    lines = [f"# Decision quality on {split} ({band}): picking 1 of 51 TX sites (P5.4)", "",
             "Made by `python -m raynet.decision_eval`. Regret = best true coverage minus true",
             "coverage of the picked site, in percentage points of the 256 x 256 tile",
             "(unresolved ray-tracer pixels count as not covered). CI = 95% bootstrap over",
             f"terrains. Commit `{commit}`.", ""]
    for th in sorted({s["threshold_db"] for s in summary}):
        rows = [s for s in summary if s["threshold_db"] == th]
        title = (f"## Threshold PL <= {th:.0f} dB "
                 f"(mean best true coverage {rows[0]['mean_true_best_pct']:.1f}%)")
        lines += [title, "",
                  "| selector | terrains | mean regret (pp) | 95% CI | median | best pick | "
                  + " | ".join(f"recall@{k}" for k in RECALL_K) + " |",
                  "|---|---|---|---|---|---|" + "---|" * len(RECALL_K)]
        for s in rows:
            rec = " | ".join(f"{s[f'recall@{k}']:.2f}" for k in RECALL_K)
            lines.append(f"| {s['selector']} | {s['terrains']} | {s['mean_regret_pp']:.2f} | "
                         f"[{s['ci_low']:.2f}, {s['ci_high']:.2f}] | {s['median_regret_pp']:.2f} | "
                         f"{s['best_pick_share']:.2f} | {rec} |")
        lines.append("")
    return "\n".join(lines)


def run(ds: LunarRMDataset, selectors: dict[str, Selector],
        thresholds: tuple[float, ...] = THRESHOLDS_DB) -> list[dict]:
    """Per-terrain rows for every selector plus the random baseline."""
    rows: list[dict] = []
    for tid, idxs in multi_tx_terrains(ds).items():
        t = load_terrain(ds, tid, idxs)
        true = coverage_share(t.pl, thresholds, t.mask)
        rows += random_rows(t, true, thresholds)
        for name, sel in selectors.items():
            rows += terrain_rows(t, name, sel(t.height, t.tx), true, thresholds)
    return rows


def main(argv: list[str] | None = None) -> list[dict]:
    """Evaluate the selectors on one split and write the report."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "val"], default="dev")
    p.add_argument("--band", choices=["58", "415"], default="58")
    p.add_argument("--run", type=Path, nargs="*", default=[], help="trained runs (last.pt)")
    p.add_argument("--out-dir", type=Path, default=Path("results"))
    args = p.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds = make_datasets(args.data_root, args.band, augment=False)[args.split]
    selectors: dict[str, Selector] = {
        "highest ground": highest_site_selector(len(THRESHOLDS_DB)),
        "E1b prior": predictor_selector(prior_predictor(args.band, device=device), THRESHOLDS_DB),
    }
    for r in args.run:
        pred = run_predictor(r, device)
        if pred.band != args.band:
            raise SystemExit(f"{r} is a {pred.band} model, not {args.band}")
        selectors[r.name] = predictor_selector(pred, THRESHOLDS_DB)
    rows = run(ds, selectors)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"decision_{args.split}" + ("" if args.band == "58" else f"_{args.band}")
    with open(args.out_dir / f"{stem}_per_terrain.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    text = report(summary, args.split, args.band, git_commit())
    (args.out_dir / f"{stem}.md").write_text(text, encoding="utf-8")
    print(text)
    return summary


if __name__ == "__main__":
    main()
