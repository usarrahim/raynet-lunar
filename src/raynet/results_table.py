"""Val results table. Every number is read from a summary file. Missing runs stay TBD."""

from __future__ import annotations

import json
from pathlib import Path

# Folder name, label, band. The label is what the table shows.
ROWS = (
    ("e1_58", "E1", "58"),
    ("e1_415", "E1", "415"),
    ("e1b_58", "E1b", "58"),
    ("e1b_415", "E1b", "415"),
    ("E0_58_s0", "E0", "58"),
    ("E3_58_s0", "E3", "58"),
    ("E4_58_s0", "E4", "58"),
    ("E5a_58_s0", "E5a", "58"),
    ("E4_415_s0", "E4", "415"),
)
NOTES = (
    "Model choice uses the dev split. Numbers in this table are val, and they are final.",
    "Organizer numbers are the hidden test set after 450 + 150 epochs.",
    "Diffraction is disabled in the data. J is a shadow-depth feature, not true diffraction loss.",
    "One seed per run. Seed variance is not included.",
    "Real terrain is outside the training distribution. This table makes no error claim there.",
)


def load_summary(eval_dir: Path, name: str, split: str = "val") -> dict | None:
    """Read one summary. None when the file is not there."""
    path = Path(eval_dir) / name / f"{split}_summary.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value, digits: int = 3) -> str:
    """Format a number from a results file. Missing values stay TBD."""
    if value is None or value == "":
        return "TBD"
    return f"{float(value):.{digits}f}"


def _dig(payload: dict | None, *keys):
    """Walk nested dicts. Missing keys return None."""
    cur = payload
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def table_rows(eval_dir: Path, split: str = "val") -> list[dict[str, str]]:
    """One display row per planned model. Cells come from the summary or are TBD."""
    rows = []
    for folder, label, band in ROWS:
        summary = load_summary(eval_dir, folder, split)
        rows.append(
            {
                "folder": folder,
                "model": label,
                "band": band,
                "rmse": fmt(_dig(summary, "rmse_db")),
                "nlos_core": fmt(_dig(summary, "regions", "nlos_core", "rmse_db")),
                "border": fmt(_dig(summary, "regions", "border", "rmse_db")),
                "los_core": fmt(_dig(summary, "regions", "los_core", "rmse_db")),
                "coverage_120": fmt(_dig(summary, "coverage", "120", "accuracy")),
                "params": "TBD" if summary is None else str(summary.get("params", "TBD")),
            }
        )
    return rows


def markdown_table(rows: list[dict[str, str]]) -> str:
    """The val table as markdown."""
    header = (
        "| model | band | val RMSE | NLOS-core RMSE | border RMSE | "
        "LoS-core RMSE | coverage acc @120 dB | params |"
    )
    rule = "|---|---|---|---|---|---|---|---|"
    lines = [header, rule]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['band']} | {row['rmse']} | {row['nlos_core']} | "
            f"{row['border']} | {row['los_core']} | {row['coverage_120']} | {row['params']} |"
        )
    return "\n".join(lines)


def _extra_tables(eval_dir: Path, split: str) -> str:
    """Distance bins and coverage, copied from the summaries that exist."""
    blocks = ["## Distance bins and coverage", ""]
    any_row = False
    for folder, label, band in ROWS:
        summary = load_summary(eval_dir, folder, split)
        if summary is None:
            blocks.append(f"### {label} {band}")
            blocks.append("")
            blocks.append("TBD")
            blocks.append("")
            continue
        any_row = True
        blocks.append(f"### {label} {band}")
        blocks.append("")
        blocks.append("| distance bin | RMSE dB |")
        blocks.append("|---|---|")
        bins = summary.get("distance_bins") or {}
        if not bins:
            blocks.append("| TBD | TBD |")
        for name, block in bins.items():
            blocks.append(f"| {name} | {fmt(_dig(block, 'rmse_db'))} |")
        blocks.append("")
        blocks.append("| threshold dB | accuracy | F1 not covered |")
        blocks.append("|---|---|---|")
        coverage = summary.get("coverage") or {}
        if not coverage:
            blocks.append("| TBD | TBD | TBD |")
        for thr, block in coverage.items():
            blocks.append(
                f"| {thr} | {fmt(_dig(block, 'accuracy'))} | {fmt(_dig(block, 'f1_not_covered'))} |"
            )
        blocks.append("")
    if not any_row:
        return "## Distance bins and coverage\n\nTBD\n"
    return "\n".join(blocks).rstrip() + "\n"


def render(eval_dir: Path, split: str = "val") -> str:
    """Full results.md text."""
    rows = table_rows(eval_dir, split)
    notes = "\n".join(f"- {line}" for line in NOTES)
    return (
        f"# Results ({split})\n\n"
        "Every number is copied from `eval/<model>/" + split + "_summary.json`. "
        "A missing file is TBD.\n\n"
        f"{markdown_table(rows)}\n\n"
        f"{_extra_tables(eval_dir, split)}\n"
        "## Notes\n\n"
        f"{notes}\n\n"
        "Example maps: TBD. They need the val height maps.\n"
    )


def update_readme(readme: Path, table: str) -> None:
    """Replace the block between the results markers. Leave the file alone when they are missing."""
    if not readme.is_file():
        return
    text = readme.read_text(encoding="utf-8")
    start, end = "<!-- results:start -->", "<!-- results:end -->"
    if start not in text or end not in text:
        return
    pre, rest = text.split(start, 1)
    _, post = rest.split(end, 1)
    readme.write_text(f"{pre}{start}\n{table}\n{end}{post}", encoding="utf-8")


def write_results(
    eval_dir: Path,
    out: Path,
    readme: Path | None = None,
    split: str = "val",
) -> Path:
    """Write results.md and the same text under tables/. Update README when asked."""
    text = render(eval_dir, split)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    tables = out.parent / "tables" / "results.md"
    tables.parent.mkdir(parents=True, exist_ok=True)
    tables.write_text(text, encoding="utf-8")
    if readme is not None:
        update_readme(Path(readme), markdown_table(table_rows(eval_dir, split)))
    return out
