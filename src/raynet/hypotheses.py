"""H1, H2, H2b, and H3 from per-map CSVs. Missing files stay TBD. No filled-in numbers."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

PAIRS = (
    ("H1", "E3_58_s0", "E4_58_s0", 0.3),
    ("H2", "E3_58_s0", "E4_58_s0", None),
    ("H2b", "E5a_58_s0", "E4_58_s0", None),
    ("H3", "E0_58_s0", "E4_58_s0", None),
)
H3_MAX_SECONDS = 0.5
BOOTSTRAP = 1000
BOOTSTRAP_SEED = 0


def read_maps(path: Path) -> list[dict]:
    """Rows of one per-map CSV."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _paired(base_rows: list[dict], new_rows: list[dict]) -> list[tuple[dict, dict]]:
    """Pairs that share a sample_id. Order follows the base file."""
    new_by_id = {row["sample_id"]: row for row in new_rows}
    pairs = []
    for row in base_rows:
        if row["sample_id"] in new_by_id:
            pairs.append((row, new_by_id[row["sample_id"]]))
    return pairs


def _float(text: str) -> float | None:
    """Parse a CSV number. Blank cells are missing."""
    if text is None or str(text).strip() == "":
        return None
    return float(text)


def pooled_rmse(rows: list[dict]) -> float | None:
    """sqrt(sum rmse^2 * n / sum n) over maps that have a finite RMSE."""
    sse = 0.0
    n = 0
    for row in rows:
        rmse = _float(row.get("rmse_all", ""))
        count = _float(row.get("n_valid", ""))
        if rmse is None or count is None or count <= 0:
            continue
        sse += rmse * rmse * count
        n += int(count)
    if n <= 0:
        return None
    return float(np.sqrt(sse / n))


def _wilcoxon(base: np.ndarray, new: np.ndarray) -> float | None:
    """One-sided p that `new` is smaller. None when the test cannot be run."""
    if len(base) == 0 or np.allclose(base, new):
        return None
    try:
        result = wilcoxon(new, base, alternative="less", zero_method="wilcox")
    except ValueError:
        return None
    return float(result.pvalue)


def _terrain_means(pairs: list[tuple[dict, dict]]) -> tuple[np.ndarray, np.ndarray]:
    """Mean per-map RMSE of each terrain, paired."""
    grouped: dict[str, list[tuple[float, float]]] = {}
    for base, new in pairs:
        left = _float(base.get("rmse_all", ""))
        right = _float(new.get("rmse_all", ""))
        if left is None or right is None:
            continue
        grouped.setdefault(base["terrain_id"], []).append((left, right))
    left, right = [], []
    for values in grouped.values():
        left.append(float(np.mean([item[0] for item in values])))
        right.append(float(np.mean([item[1] for item in values])))
    return np.asarray(left), np.asarray(right)


def _bootstrap(pairs: list[tuple[dict, dict]], draws: int, seed: int) -> list[float] | None:
    """Terrain resample of pooled RMSE(base) - pooled RMSE(new)."""
    terrains: dict[str, list[tuple[dict, dict]]] = {}
    for pair in pairs:
        terrains.setdefault(pair[0]["terrain_id"], []).append(pair)
    names = sorted(terrains)
    if not names:
        return None
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(draws):
        chosen = rng.choice(names, size=len(names), replace=True)
        base_rows, new_rows = [], []
        for name in chosen:
            for base, new in terrains[name]:
                base_rows.append(base)
                new_rows.append(new)
        left = pooled_rmse(base_rows)
        right = pooled_rmse(new_rows)
        if left is None or right is None:
            continue
        deltas.append(left - right)
    return deltas or None


def _sse(rows: list[dict], column: str) -> float:
    """Sum one SSE column."""
    total = 0.0
    for row in rows:
        value = _float(row.get(column, ""))
        if value is not None:
            total += value
    return total


def _region_share(base_rows: list[dict], new_rows: list[dict]) -> dict:
    """H2: share of the SSE drop that sits in NLOS-core and the border."""
    columns = ("sse_los_core", "sse_nlos_core", "sse_border")
    delta = {name: _sse(base_rows, name) - _sse(new_rows, name) for name in columns}
    total = sum(delta.values())
    if total == 0:
        share = None
    else:
        share = (delta["sse_nlos_core"] + delta["sse_border"]) / total
    claim = "TBD" if share is None else ("PASS" if share >= 0.5 and total > 0 else "FAIL")
    return {"claim": claim, "sse_share": share, "delta_sse": delta, "delta_sse_total": total}


def compare(
    base_rows: list[dict],
    new_rows: list[dict],
    effect_db: float | None,
    draws: int = BOOTSTRAP,
) -> dict:
    """Wilcoxon, bootstrap CI, and pooled RMSE(base) - RMSE(new)."""
    pairs = _paired(base_rows, new_rows)
    base_only = [left for left, _right in pairs]
    new_only = [right for _left, right in pairs]
    base_rmse = pooled_rmse(base_only)
    new_rmse = pooled_rmse(new_only)
    delta = None if base_rmse is None or new_rmse is None else base_rmse - new_rmse
    def _column(rows: list[dict]) -> np.ndarray:
        values = []
        for row in rows:
            number = _float(row.get("rmse_all", ""))
            values.append(np.nan if number is None else number)
        return np.asarray(values, dtype=float)

    map_base = _column(base_only)
    map_new = _column(new_only)
    keep = np.isfinite(map_base) & np.isfinite(map_new)
    map_p = _wilcoxon(map_base[keep], map_new[keep]) if keep.any() else None
    terrain_base, terrain_new = _terrain_means(pairs)
    terrain_p = _wilcoxon(terrain_base, terrain_new)
    samples = _bootstrap(pairs, draws, BOOTSTRAP_SEED)
    if samples is None:
        ci = None
    else:
        low, high = np.quantile(samples, [0.025, 0.975])
        ci = [float(low), float(high)]
    claim = "TBD"
    if delta is not None and map_p is not None:
        better = delta > 0 and map_p < 0.05
        if effect_db is None:
            claim = "PASS" if better else "FAIL"
        else:
            claim = "PASS" if better and delta >= effect_db else "FAIL"
    return {
        "n_maps": int(keep.sum()) if keep.size else 0,
        "rmse_base": base_rmse,
        "rmse_new": new_rmse,
        "delta_rmse_db": delta,
        "wilcoxon_map_p": map_p,
        "wilcoxon_terrain_p": terrain_p,
        "bootstrap_ci95": ci,
        "bootstrap_draws": draws,
        "claim": claim,
    }


def _speed_seconds(timing: dict | None, run_name: str) -> float | None:
    """ONNX Runtime CPU seconds. Torch times are recorded, but H3 uses this clock."""
    if not timing:
        return None
    row = timing.get("runs", {}).get(run_name) or {}
    value = row.get("onnx_cpu_s")
    if value is None:
        return None
    return float(value)


def evaluate_pair(
    eval_dir: Path,
    base: str,
    new: str,
    split: str,
    effect_db: float | None,
    timing: dict | None = None,
    draws: int = BOOTSTRAP,
) -> dict:
    """One pair. TBD when either per-map file is missing."""
    base_path = Path(eval_dir) / base / f"{split}_per_map.csv"
    new_path = Path(eval_dir) / new / f"{split}_per_map.csv"
    if not base_path.is_file() or not new_path.is_file():
        return {
            "claim": "TBD",
            "base": base,
            "new": new,
            "split": split,
            "reason": "missing per-map csv",
        }
    result = compare(read_maps(base_path), read_maps(new_path), effect_db, draws)
    result.update({"base": base, "new": new, "split": split})
    result["regions"] = _region_share(read_maps(base_path), read_maps(new_path))
    return result


def _h3(result: dict, timing: dict | None) -> dict:
    """H3 also needs inference under 500 ms. A missing clock keeps the claim at TBD."""
    seconds = _speed_seconds(timing, result.get("new", "E4_58_s0"))
    result = dict(result)
    result["seconds"] = seconds
    result["seconds_limit"] = H3_MAX_SECONDS
    if result.get("claim") == "TBD":
        result["speed_claim"] = "TBD"
        return result
    if seconds is None:
        result["claim"] = "TBD"
        result["speed_claim"] = "TBD"
        result["reason"] = "RMSE comparison is in this object; inference time was not measured"
        return result
    result["speed_claim"] = "PASS" if seconds < H3_MAX_SECONDS else "FAIL"
    if result["claim"] == "PASS" and result["speed_claim"] == "PASS":
        result["claim"] = "PASS"
    else:
        result["claim"] = "FAIL"
    return result


def run_all(
    eval_dir: Path,
    split: str = "val",
    timing: dict | None = None,
    draws: int = BOOTSTRAP,
) -> dict:
    """H1, H2, H2b, H3. H2 is the region share on the H1 pair."""
    out = {}
    for name, base, new, effect in PAIRS:
        if name == "H2":
            pair = evaluate_pair(eval_dir, base, new, split, None, draws=draws)
            regions = pair.get("regions")
            if not regions:
                out[name] = {"claim": "TBD", "base": base, "new": new, "split": split}
            else:
                out[name] = {"base": base, "new": new, "split": split, **regions}
            continue
        result = evaluate_pair(eval_dir, base, new, split, effect, draws=draws)
        if name == "H3":
            result = _h3(result, timing)
        out[name] = result
    return out


def _num(value) -> str:
    """Short text for the markdown. None stays TBD."""
    if value is None:
        return "TBD"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render(claims: dict, names: tuple[str, ...] | None = None) -> str:
    """Markdown report. The thresholds are the ones in BUILD_PLAN section 1."""
    chosen = names or ("H1", "H2", "H2b", "H3")
    lines = [
        "# Hypotheses",
        "",
        "Seed variance is not included. Each pair reports a per-map Wilcoxon signed-rank test",
        "(new RMSE lower than base), the same test on terrain-mean RMSE, and a terrain bootstrap",
        f"of the pooled RMSE difference ({BOOTSTRAP} resamples, seed {BOOTSTRAP_SEED}).",
        "The difference is base minus new, so a positive value means the new model is better.",
        "",
        "H1 passes when that difference is at least 0.3 dB and the per-map p is below 0.05.",
        "H2 passes when at least half of the SSE drop is in NLOS-core plus the border,",
        "and that drop is positive.",
        "H2b passes when E4 is better than E5a on the same Wilcoxon rule (no extra dB target).",
        "H3 passes when E4 is better than E0 on that rule and ONNX CPU inference is under 500 ms.",
        "",
    ]
    for name in chosen:
        claim = claims.get(name) or {"claim": "TBD"}
        lines.append(f"## {name}")
        lines.append("")
        lines.append(f"Claim: {claim.get('claim', 'TBD')}")
        lines.append("")
        for key in (
            "base",
            "new",
            "split",
            "n_maps",
            "rmse_base",
            "rmse_new",
            "delta_rmse_db",
            "wilcoxon_map_p",
            "wilcoxon_terrain_p",
            "bootstrap_ci95",
            "sse_share",
            "delta_sse_total",
            "seconds",
            "speed_claim",
            "reason",
        ):
            if key in claim and claim[key] is not None:
                shown = claim[key] if isinstance(claim[key], list) else _num(claim[key])
                lines.append(f"- {key}: {shown}")
        if "delta_sse" in claim:
            lines.append(f"- delta_sse: {claim['delta_sse']}")
        lines.append("")
    return "\n".join(lines)


def write_report(
    eval_dir: Path,
    out: Path,
    timing_path: Path | None = None,
    split: str = "val",
    draws: int = BOOTSTRAP,
) -> dict:
    """Write hypotheses.md, hypotheses.json, and one markdown file per pair."""
    timing = None
    if timing_path is not None and Path(timing_path).is_file():
        timing = json.loads(Path(timing_path).read_text(encoding="utf-8"))
    claims = run_all(eval_dir, split, timing, draws)
    text = render(claims)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(claims, indent=2) + "\n", encoding="utf-8")
    grouped: dict[tuple[str, str], dict] = {}
    for name, base, new, _effect in PAIRS:
        grouped.setdefault((base, new), {})[name] = claims[name]
    for (base, new), subset in grouped.items():
        pair_path = out.parent / f"hypotheses_{base}_vs_{new}.md"
        pair_path.write_text(render(subset, tuple(subset)), encoding="utf-8")
    return claims
