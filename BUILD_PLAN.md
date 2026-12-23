# RayNet: complete build plan (for Cursor)

2026-12-19. Owner: Abdurrahim Yılmaz (ITU, EHB420E Artificial Neural Networks).

This file is the ONLY specification. The project starts from zero: there is no earlier code to
reuse. Cursor writes the whole project from this file: Python package, tests, configs,
notebooks, scripts and website. **Cursor does not run anything** (no training, no downloads,
no GPU). The owner runs the steps in §14 ("Run book") one by one.

- Project folder: `C:\Users\raheem\Desktop\workspaces\raynet-crc` (Windows laptop).
- GitHub: https://github.com/usarrahim/raynet-lunar (emptied on 2026-12-19; it holds only this
  file at the start). The folder is a clone of it.
- Dataset on the laptop: `raynet-crc/data/LunarRM/` (git-ignored). Copy on Google Drive:
  `MyDrive/raynet/data/LunarRM.zip`. Also on Kaggle (competition data).

---

## 0. How to use this file

### For Cursor (the coding agent)
1. Read this whole file before writing code.
2. Build in the order of §15 ("Build order"). One phase at a time. After each phase, list the
   files you made and the commands the owner should run to check them.
3. Follow §2 (rules) everywhere. If something is unclear, choose the simplest option that keeps
   the rules, and write the choice in `DECISIONS.md`.
4. Never invent numbers in docs. Every result number comes from a file that the code writes.
   Where a result does not exist yet, write `TBD`.
5. Code that is given in this file (§6.4, §6.5, §6.6, §6.7) is **tested reference code**. Copy it
   as it is; only change formatting if the linter needs it.
6. Do not add dependencies that are not in §4.3 without writing why in `DECISIONS.md`.
7. Git commits: author is the owner only. No "Co-Authored-By" lines, no "Generated with" text.
8. Talk to the owner in simple Turkish. Code, comments, docstrings, docs and commit messages are
   in simple English (A2/B1). The owner is a 4th-year EE student, new to PyTorch training at this
   scale, and must be able to explain every part in class: prefer clear code over clever code.

### For the owner
- Give this file to Cursor with: *"Build the project described in BUILD_PLAN.md, phase by
  phase (§15). Do not run training or downloads. After each phase, tell me what to run."*
- Then follow §14 step by step. Each step says what you should see. If you see something else,
  stop and ask (Cursor or Claude) with the error text.

---

## 1. The project in one page

**Task (from the challenge).** Input: a 256 × 256 lunar heightmap (1 m per pixel) and a
transmitter (TX) position. Output: the 256 × 256 pathloss (PL) map in dB, for two bands:
415 MHz and 5.775 GHz ("5.8 GHz"). Ground truth comes from a ray tracer (Sionna RT).

**Our method: RayNet.**
1. **Physics prior (no training):** free-space loss (FSPL) + one knife-edge term J from the
   strongest obstacle, plus a calibrated linear mix of these features (E1b, 5 numbers per band).
2. **TX-centred polar view + horizon scan:** resample the terrain on (angle, radius) rays around
   the TX. Along each ray keep the running maximum of the elevation angle (the "horizon").
   Points below the horizon are in shadow. A **learned** version of this scan runs inside the
   network.
3. **Learned residual:** a small U-Net predicts a correction Δ. Output = prior + Δ.

**Product: RayNet Planner.** A mission planner asks "where should the TX go?". The model is fast,
so it can try many TX positions. Tools:
- **T1 Coverage:** TX point → coverage map, covered area %, shadow outline.
- **T2 Best sites:** area → the N best TX sites (prior screen → model rerank → greedy).
- **T3 Relays:** two points A, B → direct link or the shortest relay chain.
- **T4 Route (stretch):** TX + rover route → signal along the route, outage segments.

**Deliverables.**
1. Python package `raynet` with tests (CPU CI on GitHub).
2. Trained models (5 runs, §9) and their evaluation files.
3. Results: tables, figures, hypothesis tests (all made by scripts).
4. Website (static, GitHub Pages): the planner on generated and real lunar terrain; the model
   runs in the browser (ONNX).
5. Report and slides (the owner writes them; scripts make every table and figure).

**Hypotheses (course part).**
- **H1 (main):** at 5.8 GHz, RayNet (E4) has a lower val RMSE than E3 (same model without the
  polar branch). Target effect ≥ 0.3 dB. Test: paired Wilcoxon over val maps, terrain-level
  bootstrap CI (one seed, §11.3).
- **H2 (where):** at least half of the squared-error reduction E3 → E4 comes from NLOS-core
  and shadow-border pixels.
- **H2b (why):** E4 is better than E5a (E4 with the scan switched off) → the scan is the reason.
- **H3 (practical):** E4 beats our budget-matched official baseline E0 at 5.8 GHz, and
  inference is under 500 ms per map.

---

## 2. Rules (do not break)

### 2.1 Science rules
- **Masked loss and masked metrics.** Only valid pixels (mask == 1). Divide by `mask.sum()`,
  never by the number of pixels.
- **Splits are by terrain.** Up to 51 TX share one terrain; never split them apart.
- **Dev split** = 5% of TRAINING terrains (per group, seed 0, §5.4). Used for monitoring,
  calibration (E1b) and decisions. **Val** is only for final numbers.
- **No early stopping.** Every model trains for the fixed budget. We evaluate `last.pt`.
  `best_dev.pt` is kept only for curves.
- **Same budget for all trained models** (`configs/base.yaml`): epochs, batch size, optimizer,
  LR schedule, augmentation, seed. Experiments change only what they test.
- **Organizer numbers** (4.66 / 6.28 / 5.47 dB) are hidden TEST-set numbers after 450 + 150
  epochs. Never compare our val numbers with them as if equal.
- **Diffraction is disabled in the dataset ray tracer.** The knife-edge term J is a
  "how deep in shadow" feature, not ground-truth physics. The report must say this.
- **Never invent numbers.** Results come from `val_summary.json`, `metrics.csv`, etc.

### 2.2 Code rules
- Python ≥ 3.10 (use 3.11), PyTorch ≥ 2.2. Package code in `src/raynet/`. Notebooks only call
  package code (no logic in notebooks).
- Simple English (A2/B1) in code, comments, docstrings, docs and commit messages.
- Small functions with type hints and a one-line docstring. One test file per module.
- No magic numbers: constants at the top of a module or in configs.
- Units: metres, Hz, dB. PL is positive dB. `RSS_dBm = P_tx_dBm - PL_dB` (dataset: 20 dBm).
  TX antenna 3 m above terrain, RX 1 m above terrain.
- Coordinates: `(row, col) = (y, x)`. Pixel centres at integer coordinates.
- Read normalization ranges from the dataset `metadata.json`. Never hard-code them.
- Seeds: set `random`, `numpy`, `torch`. Log seed, config and git commit in every run.
- Windows laptop: use `pathlib`, `num_workers=0` locally, no bash-only syntax in Python.
- **ONNX rules for every module used at inference:**
  - No `torch.cummax` in an exported `forward` (export fails). Use `scan_max_exclusive` /
    `scan_max_inclusive` from `raynet.physics` (§6.4).
  - Polar resampling with `F.grid_sample(..., align_corners=True)`.
  - No Python `if`/loops that depend on tensor VALUES (loops over fixed shapes are fine).
  - Export with `torch.onnx.export(..., dynamo=True, opset_version=18)`, save as ONE file
    (no external `.onnx.data`), then run the parity test.
- Never commit: `data/`, `runs/`, `*.pt`, `*.npy`, `*.onnx` larger than 30 MB, `kaggle.json`,
  API keys, tokens. Secrets only in Colab/Kaggle "Secrets".

---

## 3. Data

### 3.1 Source and licence
- Kaggle competition: `the-first-lunar-pathloss-radio-map-prediction-challenge`
  (https://www.kaggle.com/competitions/the-first-lunar-pathloss-radio-map-prediction-challenge).
  The owner has the data: laptop `data/LunarRM/` (flat arrays, 9 GB), the original Kaggle zip
  `data/the-first-lunar-pathloss-radio-map-prediction-challenge.zip`, and Google Drive
  `MyDrive/raynet/data/LunarRM.zip` (5.6 GB).
- Official challenge code (MIT): https://github.com/anderspearson206/lunar-radiomap-challenge,
  commit `fa3ef9b` (used only for the E0 baseline).
- Dataset licence: CC BY 4.0. Attribution text (website + report):
  > Data: First Lunar Pathloss Radio Map Prediction Challenge dataset (Pearson, Torrado, Yapar,
  > Smith), from RadioLunaDiff (Torrado et al., ICASSP 2026), CC BY 4.0.

### 3.2 Physical setup
| Item | Value |
|---|---|
| Map | 256 × 256 px, 1 m/px |
| Bands | 415 MHz (`"415"`) and 5.775 GHz (`"58"`) |
| TX | 20 dBm, isotropic, **3 m** above local terrain |
| RX | isotropic, **1 m** above terrain |
| Ray tracer | Sionna RT: LoS, reflection, scattering, refraction. **No diffraction** |
| Target | pathloss dB, positive, stored as float16 |
| Heightmap | float32, metres above the tile minimum |
| Invalid pixels | 415 MHz: interpolated (mask 0). 5.8 GHz: filled with 145.0 dB (mask 0) |
| Valid share | 415 MHz mean 99.27%; 5.8 GHz mean 89.57% (min 7.47%) |

### 3.3 Files (flat arrays; the data root is the folder that contains `metadata.json`)
```
train_index.csv  train_hm.npy  train_pl415.npy  train_mask415.npy  train_pl58.npy  train_mask58.npy
val_index.csv    val_hm.npy    val_pl415.npy    val_mask415.npy    val_pl58.npy    val_mask58.npy
test_index.csv   test_hm.npy                              (test targets are hidden)
metadata.json
```
- Index columns: `sample_id,terrain_id,tx_index,group,tx_row,tx_col,pl415,pl58,hm_row`
  (example row: `00000_00,00000,0,single,95,62,pl415/pl_00000_00.npy,pl58/pl_00000_00.npy,0`).
  Read all as strings; convert `tx_row`, `tx_col`, `hm_row` to int. Keep `terrain_id` as a
  string (leading zeros!).
- **Row i of `<split>_pl<band>.npy` and `<split>_mask<band>.npy` = row i of `<split>_index.csv`.**
- Heightmaps are deduplicated: `height = hm[int(row["hm_row"])]`.
- Masks are bit-packed: `mask = np.unpackbits(mask_arr[i]).reshape(256, 256)` (1 = valid).
- Always `np.load(path, mmap_mode="r")` (`train_pl415.npy` is 3.4 GB).
- `metadata.json` keys we use:
  - `heightmap_range_m` (seen: `[0.0, 496.0]`)
  - `pathloss_range_db` (global, seen: `[20.0, 228.0]`, used by the official baseline)
  - `pathloss_range_db_per_band` (seen: `{"415": [20.0, 193.0], "58": [43.0, 228.0]}`, used by us)
  - `bands_hz` (`{"415": 415000000.0, "58": 5775000000.0}`)
  - The code must READ these values; the numbers above are only for orientation.

### 3.4 Splits
| Split | Terrains with 51 TX | Terrains with 1 TX | Maps per band |
|---|---|---|---|
| train | 392 | 5,728 | 25,720 |
| val (frozen, final numbers only) | 33 | 647 | 2,330 |
| test (inputs only) | 75 | 1,125 | 4,950 |

Our dev split (§5.4) takes 20 multi-TX and 286 single-TX training terrains = 1,306 maps per band.
Train = train minus dev = 24,414 maps per band.

---

## 4. Repository

### 4.1 Layout
```
raynet-crc/                     (repo root)
  README.md                     what it is, install, quick start, results table (generated)
  BUILD_PLAN.md                 this file
  DECISIONS.md                  choices made while building (date, decision, why)
  PROGRESS.md                   what is done; real GPU hours used
  LICENSE                       MIT
  pyproject.toml
  requirements.txt              pinned versions used on Colab
  .gitignore
  .github/workflows/ci.yml      ruff + pytest on CPU (no data)
  .github/workflows/pages.yml   build and deploy the website
  configs/
    base.yaml                   the shared budget (§9.2)
    e2_unet_58.yaml             (optional run)
    e3_residual_58.yaml
    e4_raynet_58.yaml
    e5a_noscan_58.yaml
    e4_raynet_415.yaml
    e3_residual_415.yaml        (optional run)
  splits/dev_terrains.txt       made by scripts/make_dev_split.py, committed
  results/                      small result files (json, csv, md, png), committed
    e1b_coeffs.json
    eval/<model>_<band>/{dev,val}_summary.json, ..._per_map.csv
    runs/<run>/metrics.csv, summary.json      (from raynet_results.zip after training)
    figures/*.png (+ .csv with the plotted data)
    tables/*.md
  src/raynet/
    __init__.py
    config.py        load YAML with `base:` inheritance
    run_info.py      git commit, device name, seeding
    index.py         read index CSV, find data root
    splits.py        dev split
    check_data.py    data sanity checks (CLI)
    data.py          Dataset, dihedral augmentation
    physics.py       FSPL, knife-edge, polar grid, horizon scan (ONNX-safe)
    models/
      __init__.py
      prior.py       E1 / E1b prior model
      unet.py        SmallUNet
      raynet.py      PolarBranch (ray encoder + learned scans)
      wrapper.py     PathlossNet (E2, E3, E4, E5a)
      official.py    wrapper for the official RadioWNet checkpoint (E0)
    calibrate.py     fit E1b on dev (CLI)
    train.py         training loop (CLI)
    metrics.py       masked metrics, regions, coverage
    evaluate.py      evaluation on dev/val (CLI)
    run_official.py  run the official train.py with our dev split (CLI, E0)
    hypotheses.py    H1/H2/H3 tests (CLI)
    figures.py       report figures (CLI)
    results_table.py results table (CLI)
    timing.py        inference speed (CLI)
    export_onnx.py   ONNX export + parity check (CLI)
    engine.py        Predictor interface for the product
    terrain.py       real DEM regions (GeoTIFF), windows, terrain statistics
    planner.py       link budget, coverage, site search, greedy
    links.py         relay chains, route profile
    decision_eval.py decision quality on multi-TX terrains (CLI)
    pipeline.py      the whole Colab job as resumable stages (CLI, §9.6)
  scripts/
    make_dev_split.py
    make_bundle.py              zip the code for Colab (§9.5)
    fetch_terrain.py            download LOLA DEMs (real terrain)
    make_web_assets.py          tiles, regions, golden cases, model card for the website
    plan_demo.py                T2 demo on real terrain (PNG + JSON)
    relay_demo.py               T3 demo on real terrain
  tests/
    conftest.py                 `data_root` fixture: skip if no data
    golden/planner_cases.json   shared by Python and website tests
    test_*.py                   one per module (§12)
  web/                          the website (§13)
  notebooks/colab_pipeline.ipynb  the Colab notebook (§9.7); thin, calls raynet.pipeline
```

### 4.2 `.gitignore` must contain
```
data/  runs/  *.pt  *.npy  *.npz  *.part  .venv/  __pycache__/  .pytest_cache/  .ruff_cache/
web/node_modules/  web/dist/  kaggle.json  .env  *.onnx.data  *.egg-info/  dist/  work_smoke/
```
(ONNX files for the website are committed only from `web/public/models/`, each ≤ 30 MB.)

### 4.3 Dependencies
- Runtime: `torch>=2.2`, `numpy`, `scipy`, `pyyaml`, `matplotlib`, `tifffile>=2023.7`.
- Export: `onnx`, `onnxruntime`, `onnxscript` (needed by the dynamo exporter).
- Dev: `pytest`, `ruff`.
- `pyproject.toml`: package `raynet` in `src/`, extras `[dev]` and `[export]`.
  Ruff: line length 100, rules `E,F,I,UP,B,RUF`.
- Web: Vite, TypeScript, `onnxruntime-web` pinned to an exact version, Vitest, Playwright.

### 4.4 CI (`.github/workflows/ci.yml`)
Ubuntu, Python 3.11. Install CPU torch from `https://download.pytorch.org/whl/cpu`, then
`pip install -e ".[dev,export]"`, then `ruff check src tests scripts` and `pytest -q`.
Tests that need the dataset are skipped (no `data/` in CI). Second job: `cd web && npm ci &&
npm run test && npm run build`.

---

## 5. Basic modules

### 5.1 `config.py`
- `load_config(path) -> dict`: read YAML. If it has `base: <file>`, load that file (same
  folder) first and deep-merge the child on top. Remove the `base` key.
- `save_config(cfg, path)`.

### 5.2 `run_info.py`
- `git_commit(repo: Path = Path.cwd()) -> str`: short hash, `+dirty` if there are changes,
  `"unknown"` if git fails.
- `device_name(device: str) -> str`: GPU name or `"cpu"`.
- `set_seed(seed: int)`: `random`, `numpy`, `torch` (+ cuda).

### 5.3 `index.py`
- `read_index(path) -> list[dict[str, str]]` (csv.DictReader).
- `find_data_root(path) -> Path`: if `path/metadata.json` exists return `path`; else search
  sub-folders for `metadata.json` (the zip may add a folder level). Raise a clear error if none.

### 5.4 `splits.py` + `scripts/make_dev_split.py`
```python
DEV_FRACTION, DEV_SEED = 0.05, 0
DEV_FILE = Path("splits") / "dev_terrains.txt"

def terrain_groups(rows) -> dict[str, str]:
    """terrain_id -> "multi" (more than 1 TX) or "single"."""

def make_dev_split(rows, fraction=DEV_FRACTION, seed=DEV_SEED) -> list[str]:
    """Pick `fraction` of the terrains of each group; return sorted ids."""
    groups = terrain_groups(rows)
    rng = np.random.default_rng(seed)
    dev = []
    for g in ("multi", "single"):
        ids = sorted(t for t, gg in groups.items() if gg == g)
        n = max(1, round(fraction * len(ids))) if ids else 0
        dev += [str(t) for t in rng.choice(ids, size=n, replace=False)]
    return sorted(dev)
```
- `save_terrains(path, ids, header)` writes `# ...` comment lines then one id per line.
- `load_terrains(path) -> set[str]` skips empty and `#` lines.
- Script: reads `train_index.csv`, writes `splits/dev_terrains.txt` with a header that states
  counts per group and maps per band. Expected: 20 multi + 286 single terrains, 1,306 maps.

### 5.5 `check_data.py` (CLI `python -m raynet.check_data --root <data>`)
Prints and asserts; last line `RESULT: PASS` or `RESULT: FAIL`.
1. Files exist; index length = array length for every field.
2. Heightmap ≥ 0 and ≤ `heightmap_range_m[1]`; PL inside `pathloss_range_db_per_band`;
   masks only 0/1 after unpacking.
3. Valid share per band (compare with §3.2).
4. 5.8 GHz: share of invalid pixels whose value is 145.0 dB (≥ 99%).
5. Pixels within 2 px of the TX have PL close to FSPL (within 15 dB).
6. Count terrains with 51 TX vs 1 TX.
7. Option `--fig out.png`: 6 random samples (height, PL415, mask415, PL58, mask58).
Option `--max-samples N` (default 2000) to check a random subset quickly.

### 5.6 `data.py`
```python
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
```
`LunarRMDataset(root, split, band, terrains=None, exclude=None, augment=False, max_items=None)`:
- Reads the index; keeps rows whose `terrain_id` is in `terrains` (if given) and not in
  `exclude` (if given).
- Opens the three arrays lazily with `mmap_mode="r"` (once per process). `__getstate__` drops
  the open arrays (Windows workers).
- `get(idx, k=0)` returns a dict:
  `height (1,256,256) float32 m`, `tx (2,) float32 (row, col)`, `pl (1,256,256) float32 dB`,
  `mask (1,256,256) float32`, `band`, `sample_id`, `terrain_id`, `k` (the transform).
- `__getitem__` uses a random `k` in 0..7 when `augment` is on, else 0.
- `make_datasets(root, band, dev_file, augment=True) -> {"train", "dev", "val"}`:
  train = train split minus dev terrains (augment); dev = train split, only dev terrains (no
  augment); val = val split (no augment).
- Normalization does NOT happen here (only in the model wrapper).

---

## 6. Physics and models

### 6.1 Constants and conventions (`physics.py`)
- `C_M_S = 299_792_458.0`, `TX_H_M, RX_H_M = 3.0, 1.0`, `NEG = -1.0e4` (ONNX-safe −∞).
- `BAND_HZ = {"415": 415.0e6, "58": 5.775e9}` (same as `metadata.json`).
- Pixel (row i, col j) is at (y = i, x = j) metres. Horizontal distance
  `r = sqrt((i - tx_row)² + (j - tx_col)²)`. TX antenna `z_tx = H(tx) + 3`. RX `z_rx = H + 1`.
  3D distance `d = sqrt(r² + (z_rx − z_tx)²)`, clamped to ≥ 1 m. Moon curvature ignored.

### 6.2 Formulas
- **FSPL:** `FSPL_dB = 20 log10(d) + 20 log10(f) − 147.55`.
- **Fresnel parameter:** `ν = h · sqrt(2 (d1 + d2) / (λ d1 d2))`, `λ = c / f`.
- **Knife edge (ITU-R P.526):** `J(ν) = 6.9 + 20 log10( sqrt((ν − 0.1)² + 1) + ν − 0.1 )` for
  ν > −0.78, else 0.
- **Edge choice:** one dominant edge per (ray, radius) = the TX-horizon point (highest elevation
  angle before this radius). d1 = TX→edge, d2 = edge→RX (horizontal, both ≥ 1 m),
  h = edge height above the straight TX→RX line.
- **Horizon scan (per ray):** `α_k = atan2(H(r_k) − z_tx, r_k)`; exclusive running max
  `A_k = max(α_0..α_{k−1})` with index `m_k`; `β_k = atan2(H(r_k) + 1 − z_tx, r_k)`;
  `LoS_k = β_k ≥ A_k`; `shadow_k = max(0, A_k − β_k)` (radians). For k = 0 there is no edge:
  ν = −10.

### 6.3 Test vectors (put them in `tests/data/test_vectors.json` and test within 0.01 dB)
| What | Input | Expected |
|---|---|---|
| FSPL 415 MHz | d = 1, 2, 10, 100 m | 24.811, 30.832, 44.811, 64.811 dB |
| FSPL 5.775 GHz | d = 1, 2, 10, 100 m | 47.681, 53.702, 67.681, 87.681 dB |
| J(ν) | ν = 0, 1, −0.5, −1 | 6.033, 13.926, 1.959, 0.000 dB |
| ν, J | h = 2 m, d1 = 50 m, d2 = 100 m, 5.775 GHz | ν = 2.1502, J = 19.632 dB |

(Cursor: compute any extra vectors with the formulas in §6.2; do not guess them.)

### 6.4 `physics.py` — reference code (copy as is)
```python
"""Physics features: free-space loss, knife-edge term, polar view, horizon scan.

Conventions: (row, col) = (y, x); pixel centres at integer coordinates; metres, Hz, dB.
Everything here is ONNX-exportable: no torch.cummax and no value-dependent Python branches.
Note: the dataset ray tracer has diffraction DISABLED, so the knife-edge term J is a
"how deep in shadow" feature, not the true loss.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

C_M_S = 299_792_458.0
TX_H_M, RX_H_M = 3.0, 1.0
NEG = -1.0e4
BAND_HZ = {"415": 415.0e6, "58": 5.775e9}
FEATURES = ("fspl_db", "los", "shadow_rad", "nu", "j_db", "prior_db")


def fspl_db(d_m: torch.Tensor, f_hz: torch.Tensor) -> torch.Tensor:
    """Free-space pathloss in dB; distance clamped to at least 1 m."""
    return 20 * torch.log10(torch.clamp(d_m, min=1.0)) + 20 * torch.log10(f_hz) - 147.55


def knife_edge_db(nu: torch.Tensor) -> torch.Tensor:
    """Single knife-edge loss J(nu) in dB (ITU-R P.526 approximation); 0 for nu <= -0.78."""
    j = 6.9 + 20 * torch.log10(torch.sqrt((nu - 0.1) ** 2 + 1) + nu - 0.1)
    return torch.where(nu > -0.78, j, torch.zeros_like(nu))


def fresnel_nu(h_m: torch.Tensor, d1_m: torch.Tensor, d2_m: torch.Tensor,
               lam_m: torch.Tensor) -> torch.Tensor:
    """Fresnel-Kirchhoff parameter nu = h * sqrt(2 (d1 + d2) / (lambda d1 d2))."""
    return h_m * torch.sqrt(2 * (d1_m + d2_m) / (lam_m * d1_m * d2_m))


def scan_max_exclusive(a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exclusive running max along the last dim and its index (float); ONNX-safe.

    m[..., k] = max(a[..., :k]) (NEG for k = 0). Hillis-Steele scan: log2(R) "shift and
    compare" steps. The loop length depends only on the shape, so it unrolls in ONNX.
    """
    r = a.shape[-1]
    idx = torch.arange(r, device=a.device, dtype=torch.float32).expand_as(a)
    m = torch.cat([torch.full_like(a[..., :1], NEG), a[..., :-1]], dim=-1)
    i = torch.cat([torch.zeros_like(idx[..., :1]), idx[..., :-1]], dim=-1)
    s = 1
    while s < r:
        m_sh = torch.cat([torch.full_like(m[..., :s], NEG), m[..., :-s]], dim=-1)
        i_sh = torch.cat([torch.zeros_like(i[..., :s]), i[..., :-s]], dim=-1)
        take = m_sh > m
        m = torch.where(take, m_sh, m)
        i = torch.where(take, i_sh, i)
        s *= 2
    return m, i


def scan_max_inclusive(a: torch.Tensor) -> torch.Tensor:
    """Inclusive running max along the last dim (= torch.cummax values), ONNX-safe."""
    return torch.maximum(scan_max_exclusive(a)[0], a)


class PhysicsFeatures(nn.Module):
    """Physics features of square tiles on a TX-centred polar grid (T rays, R radii).

    forward(height (B,1,S,S) m, tx (B,2) (row, col), freq_hz (B,)) -> (B, 6, S, S) with the
    channels in FEATURES: FSPL dB, LoS 0/1, shadow (rad), nu, J dB, prior = FSPL + J dB.
    """

    def __init__(self, size: int = 256, n_theta: int = 720, dr: float = 1.0,
                 r_max: float = 363.0, n_r: int | None = None) -> None:
        """Build the fixed polar and Cartesian grids (buffers, not saved in checkpoints).

        Give `n_r` to fix the number of radii exactly (then dr = r_max / n_r).
        """
        super().__init__()
        if n_r is not None:
            dr = r_max / n_r
        self.size, self.n_theta, self.dr = size, n_theta, dr
        self.n_r = n_r if n_r is not None else math.ceil(r_max / dr)
        th = 2 * math.pi * torch.arange(n_theta, dtype=torch.float32) / n_theta
        ii, jj = torch.meshgrid(torch.arange(size, dtype=torch.float32),
                                torch.arange(size, dtype=torch.float32), indexing="ij")
        grids = {"r": (torch.arange(self.n_r, dtype=torch.float32) + 1) * dr,
                 "cos": torch.cos(th), "sin": torch.sin(th),
                 "ii": ii.contiguous(), "jj": jj.contiguous()}
        for name, value in grids.items():
            self.register_buffer(name, value, persistent=False)

    def tx_height(self, height: torch.Tensor, tx: torch.Tensor) -> torch.Tensor:
        """TX antenna height z_tx = H(tx) + 3 m, shape (B, 1, 1)."""
        b, s = height.shape[0], self.size
        g = torch.stack([tx[:, 1] / (s - 1) * 2 - 1, tx[:, 0] / (s - 1) * 2 - 1], dim=-1)
        z = F.grid_sample(height, g.view(b, 1, 1, 2), mode="bilinear", align_corners=True)
        return z.view(b, 1, 1) + TX_H_M

    def polar_points(self, tx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pixel coordinates (y, x), each (B, T, R), of the polar sample points around the TX."""
        b = tx.shape[0]
        tr, tc = tx[:, 0].view(b, 1, 1), tx[:, 1].view(b, 1, 1)
        yy = tr + self.sin.view(1, -1, 1) * self.r.view(1, 1, -1)
        xx = tc + self.cos.view(1, -1, 1) * self.r.view(1, 1, -1)
        return yy, xx

    def to_polar(self, image: torch.Tensor, tx: torch.Tensor) -> torch.Tensor:
        """Sample Cartesian maps (B, C, S, S) on the TX-centred polar grid -> (B, C, T, R)."""
        s = self.size
        yy, xx = self.polar_points(tx)
        grid = torch.stack([xx / (s - 1) * 2 - 1, yy / (s - 1) * 2 - 1], dim=-1)  # (x, y)!
        return F.grid_sample(image, grid, mode="bilinear", padding_mode="border",
                             align_corners=True)

    def polar(self, height: torch.Tensor, tx: torch.Tensor,
              freq_hz: torch.Tensor) -> dict[str, torch.Tensor]:
        """Polar maps (B, T, R): terrain, angles, horizon, LoS, shadow, nu, inside-tile mask."""
        b, s = height.shape[0], self.size
        yy, xx = self.polar_points(tx)
        hs = self.to_polar(height, tx)[:, 0]
        inside = ((xx >= 0) & (xx <= s - 1) & (yy >= 0) & (yy <= s - 1)).float()
        z_tx = self.tx_height(height, tx)
        r = self.r.view(1, 1, -1).expand_as(hs)
        alpha = torch.atan2(hs - z_tx, r)
        horizon, idx = scan_max_exclusive(alpha)
        z_rx = hs + RX_H_M
        beta = torch.atan2(z_rx - z_tx, r)
        los = (beta >= horizon).float()
        shadow = torch.clamp(horizon - beta, min=0.0)
        r_edge = (idx + 1.0) * self.dr
        d1 = torch.clamp(r_edge, min=1.0)
        d2 = torch.clamp(r - r_edge, min=1.0)
        h_edge = torch.gather(hs, 2, idx.long())
        z_line = z_tx + (z_rx - z_tx) * (r_edge / r)
        lam = (C_M_S / freq_hz).view(b, 1, 1)
        nu = fresnel_nu(h_edge - z_line, d1, d2, lam)
        nu = torch.where(horizon < -1.0, torch.full_like(nu, -10.0), nu)  # k = 0: no edge
        return {"height": hs, "alpha": alpha, "horizon": horizon, "beta": beta, "los": los,
                "shadow": shadow, "nu": nu, "inside": inside, "z_tx": z_tx}

    def to_cartesian(self, polar: torch.Tensor, tx: torch.Tensor) -> torch.Tensor:
        """Sample polar maps (B, C, T, R) at every pixel's (r, theta) -> (B, C, S, S)."""
        b, s = polar.shape[0], self.size
        polar = torch.cat([polar, polar[:, :, :1, :]], dim=2)  # wrap theta (2 pi = 0)
        dy = self.ii.view(1, s, s) - tx[:, 0].view(b, 1, 1)
        dx = self.jj.view(1, s, s) - tx[:, 1].view(b, 1, 1)
        rr = torch.sqrt(dx * dx + dy * dy)
        tt = torch.atan2(dy, dx)
        tt = torch.where(tt < 0, tt + 2 * math.pi, tt)
        kr = torch.clamp(rr / self.dr - 1.0, 0.0, self.n_r - 1.0)
        kt = tt / (2 * math.pi) * self.n_theta
        g = torch.stack([kr / (self.n_r - 1) * 2 - 1, kt / self.n_theta * 2 - 1], dim=-1)
        return F.grid_sample(polar, g, mode="bilinear", padding_mode="border", align_corners=True)

    def distance_3d(self, height: torch.Tensor, tx: torch.Tensor,
                    z_tx: torch.Tensor) -> torch.Tensor:
        """3D TX -> RX distance in metres for every pixel, shape (B, 1, S, S)."""
        b, s = height.shape[0], self.size
        dy = self.ii.view(1, s, s) - tx[:, 0].view(b, 1, 1)
        dx = self.jj.view(1, s, s) - tx[:, 1].view(b, 1, 1)
        rr = torch.sqrt(dx * dx + dy * dy).unsqueeze(1)
        return torch.sqrt(rr**2 + (height + RX_H_M - z_tx.view(b, 1, 1, 1)) ** 2)

    def forward(self, height: torch.Tensor, tx: torch.Tensor,
                freq_hz: torch.Tensor) -> torch.Tensor:
        """The 6 Cartesian feature maps listed in FEATURES (float32)."""
        p = self.polar(height, tx, freq_hz)
        cart = self.to_cartesian(torch.stack([p["los"], p["shadow"], p["nu"]], dim=1), tx)
        los = (cart[:, 0:1] >= 0.5).float()
        nu = cart[:, 2:3]
        j = knife_edge_db(nu)
        fspl = fspl_db(self.distance_3d(height, tx, p["z_tx"]), freq_hz.view(-1, 1, 1, 1))
        return torch.cat([fspl, los, cart[:, 1:2], nu, j, fspl + j], dim=1)
```
Default physics grid: T = 720 rays, Δr = 1 m, R = 363 (covers the 362 m diagonal). Expected
LoS agreement with brute-force line tracing: mean about 99.7%, worst about 99.3% (the test in
§12 asks for ≥ 99.0% mean and ≥ 98.5% worst).
Also add `los_bruteforce(height, tx, step=0.25) -> np.ndarray` (numpy, test-only helper):
for each pixel, sample the straight line TX(3 m) → RX(1 m) every 0.25 m with bilinear terrain
height; visible if the line is never below the terrain.

### 6.5 E1 / E1b prior (`models/prior.py`, `calibrate.py`)
```python
E1B_TERMS = ("const", "fspl_db", "j_db", "los", "shadow_deg")

def e1b_design(feats: torch.Tensor) -> torch.Tensor:
    """Design matrix columns (B, 5, H, W) from PhysicsFeatures output (B, 6, H, W)."""
    fspl, los, shadow, _, j = (feats[:, k : k + 1] for k in range(5))
    return torch.cat([torch.ones_like(fspl), fspl, j, los, shadow * (180.0 / math.pi)], dim=1)
```
- E1: `PL = FSPL + J`. E1b: `PL = Σ a_k · term_k` (5 coefficients per band).
- `PriorModel(coeffs=None, n_theta=720, size=256)`: for size ≠ 256 use
  `PhysicsFeatures(size=size, n_theta=n_theta, r_max=ceil(size*sqrt(2)) + 1)` (big windows for
  the planner). `forward(height, tx, freq_hz) -> (B,1,S,S)`;
  `forward_with_features(...) -> (pl, feats)`.
- `calibrate.py` (CLI `python -m raynet.calibrate --data-root <data>`): for each band, on the
  **dev** split, accumulate the normal equations in float64 over all VALID pixels
  (`XᵀX`, `Xᵀy`, `yᵀy`, n), solve with `torch.linalg.lstsq(..., driver="gelsd")`, write
  `results/e1b_coeffs.json`:
  `{"fit_split": "dev", "commit": ..., "415": {"terms": [...], "coeffs": [5 floats],
  "fit_rmse_db": ..., "n_pixels": ...}, "58": {...}}`. Options: `--device`, `--batch-size`,
  `--max-batches` (smoke test).

### 6.6 Backbone `SmallUNet` (`models/unet.py`) — reference code
```python
def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """2 x (Conv3x3 -> GroupNorm(8) -> SiLU)."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.SiLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.GroupNorm(8, c_out), nn.SiLU(),
    )


class Up(nn.Module):
    """Bilinear x2 + Conv3x3, concat with the skip, then a conv block."""

    def __init__(self, c_in: int, c_skip: int, c_out: int) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(c_in, c_skip, 3, padding=1)
        self.block = conv_block(2 * c_skip, c_out)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.block(torch.cat([self.reduce(x), skip], dim=1))


class SmallUNet(nn.Module):
    """U-Net with 4 down levels (256 -> 16), channels [w, 2w, 4w, 8w], bottleneck 8w."""

    def __init__(self, in_ch: int, width: int = 24, out_ch: int = 1,
                 zero_head: bool = False) -> None:
        super().__init__()
        c = [width, 2 * width, 4 * width, 8 * width]
        self.enc = nn.ModuleList([conv_block(in_ch, c[0]), conv_block(c[0], c[1]),
                                  conv_block(c[1], c[2]), conv_block(c[2], c[3])])
        self.bottleneck = conv_block(c[3], c[3])
        self.up = nn.ModuleList([Up(c[3], c[3], c[2]), Up(c[2], c[2], c[1]),
                                 Up(c[1], c[1], c[0]), Up(c[0], c[0], c[0])])
        self.head = nn.Conv2d(c[0], out_ch, 1)
        if zero_head:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for i, block in enumerate(self.enc):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = self.bottleneck(F.max_pool2d(x, 2))
        for up, skip in zip(self.up, reversed(skips), strict=True):
            x = up(x, skip)
        return self.head(x)
```
`count_params(model)` = trainable parameters. With width 24 the architecture gives about 2.33 M
parameters for E3 and about 2.37 M for E4 (+1.7%), so E3 is already parameter-matched to E4 and
no extra "wide E3" run is needed. The code prints the exact numbers; the report uses those.

### 6.7 RayNet polar branch (`models/raynet.py`) — reference code
```python
POLAR_CHANNELS = ("rel_height", "alpha", "horizon", "los", "shadow", "nu", "inside")


class RayBlock(nn.Module):
    """Dilated conv along each ray, circular conv across rays, GroupNorm, SiLU, residual."""

    def __init__(self, c: int, dilation: int) -> None:
        super().__init__()
        self.along = nn.Conv2d(c, c, (1, 5), padding=(0, 2 * dilation), dilation=(1, dilation))
        self.across = nn.Conv2d(c, c, (3, 1))
        self.norm = nn.GroupNorm(8, c)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.along(x)
        y = F.pad(y, (0, 0, 1, 1), mode="circular")  # theta wraps: ray T-1 is next to ray 0
        return x + self.act(self.norm(self.across(y)))


class RayScan(nn.Module):
    """Learned horizon: running max of learned features along each ray, mixed back in."""

    def __init__(self, c: int, g: int = 16, use_scan: bool = True) -> None:
        """`use_scan=False` replaces the scan by the identity (ablation E5a, same parameters)."""
        super().__init__()
        self.gate = nn.Conv2d(c, g, 1)
        self.mix = nn.Conv2d(c + 2 * g, c, 1)
        self.use_scan = use_scan
        self.export_mode = False

    def scan(self, g: torch.Tensor) -> torch.Tensor:
        """Inclusive running max along r (dim -1)."""
        if not self.use_scan:
            return g
        if self.export_mode:
            return scan_max_inclusive(g)
        return torch.cummax(g, dim=-1).values

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = self.gate(x)
        s = self.scan(g)
        return x + self.mix(torch.cat([x, s, g - s], dim=1))


class PolarBranch(nn.Module):
    """Height + TX -> 32 learned ray features, mapped back to the Cartesian grid."""

    def __init__(self, n_theta: int = 360, n_r: int = 256, channels: int = 32,
                 use_scan: bool = True) -> None:
        super().__init__()
        self.physics = PhysicsFeatures(n_theta=n_theta, n_r=n_r)
        c = channels
        self.stem = nn.Conv2d(len(POLAR_CHANNELS), c, (1, 7), padding=(0, 3))
        self.blocks = nn.ModuleList([RayBlock(c, 1), RayScan(c, use_scan=use_scan),
                                     RayBlock(c, 2), RayScan(c, use_scan=use_scan),
                                     RayBlock(c, 4)])
        self.out_channels = c

    def set_export_mode(self, on: bool) -> None:
        for m in self.blocks:
            if isinstance(m, RayScan):
                m.export_mode = on

    def polar_inputs(self, height, tx, freq_hz) -> torch.Tensor:
        """The 7 scaled polar input channels (B, 7, T, R), float32."""
        p = self.physics.polar(height, tx, freq_hz)
        deg = 180.0 / math.pi
        horizon = torch.clamp(p["horizon"], min=-math.pi / 2)  # k = 0 has no horizon yet
        x = [
            (p["height"] - p["z_tx"]) / 50.0,
            p["alpha"] * deg / 30.0,
            horizon * deg / 30.0,
            p["los"],
            torch.clamp(p["shadow"] * deg / 10.0, 0.0, 3.0),
            torch.clamp(p["nu"], -5.0, 5.0) / 5.0,
            p["inside"],
        ]
        return torch.stack(x, dim=1)

    def forward(self, height, tx, freq_hz) -> torch.Tensor:
        """Cartesian ray features (B, C, S, S)."""
        dev = height.device.type
        with torch.autocast(device_type=dev, enabled=False):
            x = self.polar_inputs(height.float(), tx.float(), freq_hz)
        x = self.stem(x)
        for block in self.blocks:
            x = block(x)
        with torch.autocast(device_type=dev, enabled=False):
            return self.physics.to_cartesian(x.float(), tx.float())
```
Polar network grid: T = 360 rays, R = 256 radii, Δr = 363/256 m. Layout (B, C, T, R).

### 6.8 Model wrapper `PathlossNet` (`models/wrapper.py`)
Normalization happens here and only here.
```python
CHANNELS = ("height", "tx_onehot", "log_distance", "fspl", "los", "shadow", "nu", "j", "prior")
LOG10_RMAX = math.log10(363.0)
KINDS = ("e2", "e3", "e4", "e5a")
RESIDUAL_KINDS = ("e3", "e4", "e5a")
POLAR_KINDS = ("e4", "e5a")
POLAR_DEFAULT = {"n_theta": 360, "n_r": 256, "channels": 32}

@dataclass
class Ranges:
    hm_min: float; hm_max: float; pl_min: float; pl_max: float
    @classmethod
    def from_metadata(cls, root, band) -> "Ranges":
        """heightmap_range_m and pathloss_range_db_per_band[band] from metadata.json."""
```
- `PathlossNet(kind, band, ranges, e1b_coeffs, width=24, polar=None)`:
  - `self.physics = PhysicsFeatures()` (T = 720, Δr = 1).
  - `self.polar = PolarBranch(**polar_cfg, use_scan=(kind == "e4"))` for e4/e5a, else None.
  - `self.net = SmallUNet(9 + extra, width, zero_head=(kind in RESIDUAL_KINDS))`,
    extra = 32 for polar kinds.
  - Buffers: `freq_hz` (1,), `coeffs` (1,5,1,1).
  - `config()` → dict with kind, band, ranges, e1b_coeffs, width, polar (only polar kinds).
    `from_config(cfg)` rebuilds. `set_export_mode(on)`.
  - `norm_pl(pl) = (pl − pl_min)/(pl_max − pl_min)`, `denorm_pl` the inverse.
- `inputs(height, tx) -> (x (B,9,H,W), prior_db (B,1,H,W))`, all float32:

| # | Channel | Scaling |
|---|---|---|
| 1 | height | (H − hm_min)/(hm_max − hm_min) |
| 2 | TX one-hot | 1 where `|row − tx_row| < 0.5` and `|col − tx_col| < 0.5` |
| 3 | log distance | log10(max(d,1)) / log10(363), with `log10(d) = (FSPL − 20 log10 f + 147.55)/20` |
| 4 | FSPL | norm_pl(FSPL) |
| 5 | LoS | 0/1 |
| 6 | shadow | clip(shadow_deg / 10, 0, 3) |
| 7 | ν | clip(ν, −5, 5) / 5 |
| 8 | J | J / 40 |
| 9 | prior (E1b) | norm_pl(Σ a_k term_k) |

- `forward_norm(height, tx)`: compute `inputs` with autocast **disabled** (fp32);
  if polar: concat the 32 polar channels; `out = net(x).float()`;
  return `norm_pl(prior) + out` for residual kinds, else `out`.
- `forward(height, tx) = denorm_pl(forward_norm(height, tx))` (dB).
- E2 = direct; E3 = residual (zero-init head → starts as the prior); E4 = E3 + polar branch;
  E5a = E4 with `use_scan=False` (same layers and parameter count).

### 6.9 E0: official baseline (`run_official.py`, `models/official.py`)
- Clone `https://github.com/anderspearson206/lunar-radiomap-challenge` at commit `fa3ef9b`
  (in the notebook, not in our package). Do not copy its code into our repo.
- `run_official.py` (CLI): `python -m raynet.run_official --official <clone> [--dev-file ...]
  -- <official train.py args>`. It imports the official `train.py`, **replaces its
  `make_loaders(ld, args)`** so that: train = official dataset of split train minus dev
  terrains (augment as official), "val" = train split filtered to dev terrains (no augment).
  The real val split is never touched. Filter through the official dataset's
  `ds.samples` list (pairs `(i, band)`) and `ds.rows[i]["terrain_id"]`. Check: no shared
  terrains, dev not empty. Then `a = official.build_parser().parse_args(theirs)`, fill the
  official defaults (`run_name`, `init_from`), refuse `--init-from auto` (it prefers `_best.pt`,
  which was chosen on val), write `<out>/<run_name>_wrapper.json` (dev file sha1, commits,
  sample counts), call `official.main(a)`.
- Two stages, same total epochs as our models (16): stage 1 `--phase firstU --epochs 12`,
  stage 2 `--phase secondU --epochs 4 --init-from <stage1>_last.pt`. Both with
  `--loss masked --seed 0 --resume auto --panels 0`. We evaluate stage 2's `_last.pt`.
- `models/official.py`: `load_official(ckpt, official_repo, data_root, device)`. Imports
  `RadioWNet` from `<clone>/RadioUNet/modules.py` with `importlib` (stub `torchvision` if not
  installed; the file imports but does not use it). Build `RadioWNet(inputs=2, phase=args["phase"])`,
  load `ck["model"]`. Inputs: `[clip((H − hm_min)/(hm_max − hm_min), 0, 1), TX one-hot]`;
  output index 0 for firstU, 1 for secondU; dB = `y · (pl_max − pl_min) + pl_min` using the
  **global** `pathloss_range_db`.
- **Cursor: before writing `run_official.py`, read the official `train.py` (functions
  `build_parser`, `make_loaders`, `main`) and `lunar_dataset.py` at commit `fa3ef9b` on GitHub,
  and match the names exactly.** Write what you found in `DECISIONS.md`.

---

## 7. Training (`train.py`)

CLI: `python -m raynet.train --config configs/e4_raynet_58.yaml --data-root <data>
--out <runs folder> [--seed] [--epochs] [--batch-size] [--num-workers] [--limit-batches N]
[--dev-max-batches N] [--resume auto|<path>] [--device] [--log-every N] [--save-every-steps N]
[--run-name]`.

Behaviour:
1. Load config, apply command-line overrides (saved in `config.yaml`). Run name
   `<id>_<band>_s<seed>`. Run folder `<out>/<run name>/`.
2. `set_seed(seed)`. Datasets from `make_datasets`. Model from config:
   E1b coefficients from `results/e1b_coeffs.json`, ranges from `metadata.json`.
3. AdamW (lr 1e-3, weight decay 1e-4). LambdaLR per **step**:
   ```python
   def lr_factor(step, warmup_steps, total_steps, lr, lr_min):
       """Linear warm-up to 1, then cosine from 1 down to lr_min / lr."""
       if step < warmup_steps:
           return (step + 1) / warmup_steps
       t = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
       floor = lr_min / lr
       return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
   ```
   warm-up = 1 epoch of steps; total = epochs × steps per epoch.
4. AMP: `torch.autocast("cuda", dtype=torch.float16)` + `GradScaler`; physics in fp32 (the
   wrapper disables autocast for it). Gradient clip 1.0 (after `scaler.unscale_`).
   `torch.backends.cudnn.benchmark = True` on CUDA.
5. Loss: masked MSE on normalized PL:
   ```python
   def masked_mse(pred, target, mask):
       """Mean squared error over valid pixels only."""
       return (((pred - target) ** 2) * mask).sum() / mask.sum().clamp(min=1.0)
   ```
6. **Deterministic data order + mid-epoch resume.** Each epoch uses a permutation from
   `torch.Generator().manual_seed(seed * 100_003 + epoch)`. Use a custom `Sampler` that yields
   this permutation starting at `start_step * batch_size`. Drop the last incomplete batch.
   The augmentation transform `k` is drawn inside the sampler from the same generator
   (the dataset `get(idx, k)` takes it), so a resumed run sees exactly the same batches.
7. **Checkpoints** (atomic: write `*.tmp`, then `os.replace`):
   - `last.pt` every `--save-every-steps` steps (default 300, about 2-3 minutes on a T4) AND at
     the end of every epoch. Content: model, optimizer, scheduler, scaler, `epoch`, `step_in_epoch`
     (0 at an epoch end with `epoch` = next epoch), best dev so far, config, `model_config`,
     git commit.
   - `best_dev.pt` (model only) when dev RMSE improves (curves only; never evaluated as "the" model).
8. `--resume auto`: if `last.pt` exists, load it; refuse if `model_config` or the budget part of
   the config differs (only `num_workers` may change); continue at the saved epoch and step.
9. After each epoch: dev RMSE (pooled masked RMSE in dB over the dev split, `dev_every: 1`),
   append to `metrics.csv`: `epoch,train_loss,dev_rmse_db,lr,time_s,samples_per_s`. Print one
   line: `epoch 3: train_loss 0.000809  dev RMSE 5.161 dB  (786 s, 32 maps/s)`.
10. At the end: `summary.json` with run, id, band, seed, kind, width, params, epochs,
    steps_per_epoch, final_dev_rmse_db, best_dev_rmse_db, best_dev_epoch, train hours,
    median samples/s, GPU name, peak GPU memory (GB), git commit. Write `DONE` file last.
11. Also write `config.yaml` and `git_commit.txt` at the start of a fresh run.

Rough speed estimate (Tesla T4, AMP, batch 16): E3 ≈ 75 maps/s (≈ 5.5 min per epoch),
E4 ≈ 32 maps/s (≈ 13 min per epoch). The real numbers come from `metrics.csv`.

---

## 8. Metrics and evaluation

### 8.1 `metrics.py`
- Inputs: batched tensors (B,1,H,W): pred dB, gt dB, mask (1 = valid), los (1 = LoS), tx (B,2).
- **Pooled RMSE:** `sqrt(Σ_maps Σ_valid (pred − gt)² / Σ_maps n_valid)` (float64 sums).
- **Regions** (disjoint, inside the valid mask), LoS from `PhysicsFeatures` (T = 720, Δr = 1):
  - boundary = pixels whose LoS differs from a 4-neighbour;
  - `border` = within 3 px (Euclidean disk, via conv2d with a disk kernel) of a boundary pixel;
  - `los_core` = LoS and not border; `nlos_core` = not LoS and not border.
- **Distance bins** (horizontal m): [0,25), [25,50), [50,100), [100,150), [150,200), [200,363].
- **Coverage:** covered if PL ≤ 120 dB (RSS ≥ −100 dBm). Positive class = "not covered".
  Accuracy and F1(not covered) over valid pixels. Also thresholds 90, 100, 110, 130 dB.
- `MetricAccumulator.update(...)` keeps per-map sums (n_valid, sse, sum_err per region, tp/tn/
  fp/fn per threshold); `summary()` returns pooled numbers: `rmse_db`, `bias_db`,
  `rmse_db_allpx_diagnostic`, `mean_per_map_rmse_db`, `regions{name: rmse_db, bias_db,
  pixel_share, sse_share}`, `distance_bins{...}`, `coverage{thr: accuracy, f1_not_covered}`.
- `combined_score(r415, r58) = 0.5 r415 + 0.5 r58`.

### 8.2 `evaluate.py` (CLI)
```
python -m raynet.evaluate --data-root <data> --split dev|val
    (--run <run folder> | --model e1|e1b --band 58|415 | --official <ckpt> --official-repo <clone> --band 58)
    [--out <folder>] [--batch-size 8] [--max-batches N] [--tta]
```
- Uses `last.pt` of a run (never `best_dev.pt`).
- Writes `<out>/<split>_per_map.csv` (one row per map: sample_id, terrain_id, n_valid,
  rmse_all, rmse_los_core, rmse_nlos_core, rmse_border, sse per region, coverage_acc) and
  `<out>/<split>_summary.json` (summary + model name, band, split, params, commit, device,
  eval seconds, n_maps). Default out: `results/eval/<model>_<band>/`.
- `--tta` (E6, optional): average over the 8 dihedral transforms (transform input and TX, undo
  on the output).

### 8.3 `results_table.py`, `hypotheses.py`, `figures.py`, `timing.py`
- **results_table:** reads every `results/eval/*/val_summary.json`; writes
  `results/tables/results.md` and updates the block between `<!-- results:start -->` and
  `<!-- results:end -->` in README.md. Columns: model, band, val RMSE, NLOS-core RMSE, border
  RMSE, LoS-core RMSE, coverage accuracy @120 dB, params. Missing → `TBD`.
- **hypotheses** (`python -m raynet.hypotheses --base E3_58_s0 --new E4_58_s0 --split val`):
  reads the two `val_per_map.csv`.
  - H1: pooled RMSE difference; Wilcoxon signed-rank (`scipy.stats.wilcoxon`) over per-map
    RMSE; same test over terrain means; terrain-level bootstrap (1,000 resamples, seed 0)
    95% CI of the pooled RMSE difference.
  - H2: `ΔSSE_region = SSE_base − SSE_new` per region; share = (ΔSSE_nlos_core + ΔSSE_border)
    / ΔSSE_total.
  - Same tool for E5a vs E4 (H2b) and E0 vs E4 (H3).
  - Writes `results/hypotheses_<base>_vs_<new>.md` and `.json`. Each claim says PASS/FAIL
    against the threshold in §1.
- **figures:** `results/figures/` PNG (200 dpi) + CSV of plotted data:
  1. Example maps: height (hillshade), ground truth, E0, E3, E4, error maps, for 4 val maps
     (mostly LoS, strong shadow, TX near the edge, large voids). Gray = invalid pixels.
  2. RMSE by region (bar chart) for E0, E1b, E3, E5a, E4.
  3. RMSE vs distance bin.
  4. Coverage accuracy vs threshold.
  5. Training curves: dev RMSE vs epoch for all runs.
  6. Per-map RMSE scatter E3 vs E4.
  One colour per model everywhere (fixed dict in `figures.py`).
- **timing** (`python -m raynet.timing --run <run>`): batch 1, physics included, 20 warm-up runs,
  median of 200; GPU with `torch.cuda.synchronize()`; CPU with 4 threads; ONNX Runtime CPU on
  the exported file. Writes `results/timing_<run>.json`.

---

## 9. Experiments (lean plan, one seed)

### 9.1 Runs
| Order | Run name | Model | Band | Question | Est. time on T4 |
|---|---|---|---|---|---|
| — | E1, E1b | prior (no training) | both | how good is physics alone? | laptop |
| 1 | `E4_58_s0` | RayNet | 5.8 GHz | main model (H1, H2) | ≈ 3.5 h |
| 2 | `E3_58_s0` | prior + U-Net, no polar branch | 5.8 GHz | control for H1 | ≈ 1.5 h |
| 3 | `E5a_58_s0` | E4 without the scan | 5.8 GHz | is the scan the reason? (H2b) | ≈ 3.5 h |
| 4 | `E4_415_s0` | RayNet | 415 MHz | second band for the product | ≈ 3.5 h |
| 5 | `E0_58_s0` | official RadioWNet, 12 + 4 epochs | 5.8 GHz | reference baseline (H3) | TBD (measure) |
| opt | `E3_415_s0`, `E2_58_s0`, seeds 1-2 of E3/E4 | | | only if time is left | |

One seed is a stated limitation in the report. If time is left, the first extra is seed 1 of
E3 and E4 at 5.8 GHz.

### 9.2 `configs/base.yaml`
```yaml
# Shared training budget for all trained experiments. Experiments override only what they test.
id: E3
band: "58"
seed: 0
model:
  kind: e3          # e2 = direct, e3 = residual on E1b, e4 = RayNet, e5a = RayNet without scan
  width: 24
train:
  epochs: 16
  batch_size: 16
  lr: 1.0e-3
  weight_decay: 1.0e-4
  warmup_epochs: 1
  lr_min: 1.0e-5
  grad_clip: 1.0
  amp: true
  augment: true     # 8 dihedral transforms, train only
  num_workers: 2
data:
  dev_file: splits/dev_terrains.txt
  e1b_coeffs: results/e1b_coeffs.json
eval:
  dev_every: 1
```
Experiment files only set `base: base.yaml`, `id`, `band`, `model.kind` (example
`e4_raynet_58.yaml`: `id: E4`, `band: "58"`, `model: {kind: e4}`).

### 9.3 Where things run (owner decision 2026-12-20)
- **Laptop (Windows, CPU only):** Cursor writes code; the owner runs lint, unit tests and small
  data checks; later the website. No training and no GPU work on the laptop. CPU torch is enough.
- **Google Colab (GPU, T4 or better): ALL heavy work.** E1b calibration, prior evaluation,
  all trainings, all evaluations, analysis, ONNX export, real-terrain demos.
- **Flow:** laptop → `raynet_bundle.zip` (code only) → Google Drive → Colab runs
  `python -m raynet.pipeline` → `raynet_results.zip` on Drive → laptop downloads it → website.
- The Colab notebook may be run by the owner by hand, or by Claude through the Colab
  connection (colab-mcp). So every step must be one short command, safe to repeat, and print
  clear progress lines.
- Colab limits: the free runtime stops when the browser tab is closed or the laptop sleeps,
  and after at most ~12 h. Therefore every stage is resumable and the work folder is on Drive.
  Total GPU time ≈ 16 h + E0 → plan for 2-3 Colab sessions.

### 9.4 Drive layout
```
MyDrive/raynet/data/LunarRM.zip          the dataset (already there; read only)
MyDrive/raynet-crc/raynet_bundle.zip     the code (uploaded by the owner)
MyDrive/raynet-crc/work/                 everything the pipeline writes (resumable)
    status.txt                           one line per stage start/end/skip (UTC time)
    splits/dev_terrains.txt
    results/...                          same layout as the repo `results/`
    runs/<run>/...                       config.yaml, metrics.csv, last.pt, best_dev.pt, summary.json, DONE
    official/...                         E0 checkpoints
    models/                              raynet_58.onnx, raynet_415.onnx, prior_58.onnx, prior_415.onnx, model_card.json
MyDrive/raynet-crc/raynet_results.zip    final package for the laptop (made by the last stage)
```

### 9.5 `scripts/make_bundle.py` (laptop)
`.venv\Scripts\python.exe scripts/make_bundle.py` → `dist/raynet_bundle.zip` with: `src/`,
`configs/`, `scripts/`, `notebooks/`, `tests/`, `splits/` (if present), `results/e1b_coeffs.json`
(if present), `pyproject.toml`, `requirements.txt`, `BUILD_PLAN.md`, `README.md`. Never `data/`,
`.venv/`, `runs/`, `web/node_modules/`, `.git/`, `*.pt`, `*.npy`. Writes `BUNDLE_INFO.json`
inside the zip (git commit, date, file list). Prints the zip size (expected < 5 MB).

### 9.6 `src/raynet/pipeline.py` — the whole Colab job as resumable stages
CLI:
```
python -m raynet.pipeline --work /content/drive/MyDrive/raynet-crc/work
    (--data <data root> | --data-zip <LunarRM.zip on Drive>)
    [--stages all | name,name,...] [--runs E4_58_s0,E3_58_s0,...] [--max-hours 11] [--list]
```
- Each stage is a small function `stage_<name>(ctx) -> None` with a `done(ctx) -> bool` check
  that looks at its output files. Finished stages are skipped (`SKIP <name>` in `status.txt`).
  A stage that fails writes `FAIL <name>: <error>` and stops the pipeline.
- `--max-hours`: do not START a new training after this many hours (Colab session limit);
  print "stopped for time; run the same command again in a new session".
- `--list` prints every stage with done / not done (used as the "progress" view).
- Stages, in order:

| # | Stage | Does | Output (done check) |
|---|---|---|---|
| 1 | `env` | print GPU, torch, CUDA, commit from `BUNDLE_INFO.json` | always runs |
| 2 | `check_data` | `check_data --max-samples 500` | `results/check_data.txt` with PASS |
| 3 | `dev_split` | make `splits/dev_terrains.txt` if missing (copy into the code folder too) | the file |
| 4 | `calibrate` | E1b fit on dev, both bands | `results/e1b_coeffs.json` |
| 5 | `eval_priors` | E1, E1b × 2 bands × dev+val | 8 summary files in `results/eval/` |
| 6 | `smoke` | `train --limit-batches 3 --epochs 1` for E4 to a temp folder | `results/smoke_ok.txt` |
| 7 | `train:<run>` | one per run in §9.1 order, `--resume auto` | `runs/<run>/DONE` |
| 8 | `eval:<run>` | dev + val evaluation of `last.pt` | `results/eval/<run>/val_summary.json` |
| 9 | `e0` | clone official repo (fa3ef9b), stage 1 + stage 2 with resume, evaluate | `results/eval/E0_58_s0/val_summary.json` |
| 10 | `analysis` | results_table, hypotheses (3 pairs), figures, timing, decision_eval val | `results/tables/results.md` etc. |
| 11 | `export` | ONNX for E4_58, E4_415, prior 58/415 + parity + model card | `models/model_card.json` |
| 12 | `terrain` | fetch LOLA Site01 + Site04, terrain_gap, plan_demo, relay_demo (with E4) | `results/terrain_gap.md`, demo JSONs |
| 13 | `web_assets` | `make_web_assets.py` (tiles, regions, golden copy, parity fixtures) | `web_assets/index.json` |
| 14 | `package` | zip `results/`, `models/`, `web_assets/`, `runs/*/{metrics.csv,summary.json,config.yaml}` and `runs/*/last.pt` → `raynet_results.zip` | the zip |

- Train/eval stages interleave: `train:E4_58_s0`, `eval:E4_58_s0`, `train:E3_58_s0`, ... so a
  finished model is evaluated at once.
- Data: if no `metadata.json` under `/content/data`, copy `MyDrive/raynet/data/LunarRM.zip` to
  `/content`, unzip to `/content/data`, `find_data_root`. (Local disk is much faster than Drive
  for memory maps.) Helper `prepare_data(drive_zip, local_dir) -> Path`.
- Stages that are not built yet (later phases) are listed as `not available` and skipped, so
  the pipeline is usable from Phase D on.
- Test (`tests/test_pipeline.py`, CPU, synthetic tiny dataset): order of stages, skip when
  done, `--max-hours 0` starts no training, a failing stage writes FAIL and stops.

### 9.7 `notebooks/colab_pipeline.ipynb` (thin; all logic in the package)
1. **Settings:** `BUNDLE = "/content/drive/MyDrive/raynet-crc/raynet_bundle.zip"`,
   `WORK = "/content/drive/MyDrive/raynet-crc/work"`, `DATA_ZIP = "/content/drive/MyDrive/raynet/data/LunarRM.zip"`,
   `RUNS = "E4_58_s0,E3_58_s0,E5a_58_s0,E4_415_s0"`, `MAX_HOURS = 11`.
2. Mount Drive. Show GPU (stop with a clear message if there is no GPU).
3. Unzip the bundle to `/content/raynet` (overwrite), `pip install -q -e /content/raynet`
   (do not reinstall torch; Colab has a CUDA torch).
4. **Start:** run the pipeline in the background:
   `nohup python -m raynet.pipeline --work $WORK --data-zip $DATA_ZIP --runs $RUNS --max-hours $MAX_HOURS > /content/pipeline.log 2>&1 &`
   Before starting, check that no pipeline is running (`ps aux | grep '[r]aynet.pipeline'`).
5. **Progress** (run any time): `python -m raynet.pipeline --work $WORK --list`, last 20 lines
   of `/content/pipeline.log`, last rows of the current `metrics.csv`, `nvidia-smi`.
6. **After a disconnect:** run cells 1-4 again. Done stages are skipped; the current training
   resumes from its last checkpoint (at most ~300 steps lost).
7. **Download:** when `package` is done, download `MyDrive/raynet-crc/raynet_results.zip`.

---

## 10. Product engine (Python)

### 10.1 `engine.py`
- `SIZE = 256`. `Prediction(pl_db: np.ndarray (B,S,S) float32, los: np.ndarray (B,S,S) bool)`.
- `Predictor` protocol: attributes `name`, `band`, `size`; `predict(height, tx) -> Prediction`.
  `height` (S,S) or (B,S,S) metres (any offset); `tx` (2,) or (B,2).
- `prepare_inputs(height, tx, size)`: checks shape, NaN, TX inside the window (else
  `ValueError`); subtracts the per-window minimum; returns tensors (B,1,S,S) and (B,2).
- Backends:
  - `prior_predictor(band, coeffs_path, device, size=256)`: E1b (`PriorModel`), any window size;
    name `E1b_<band>` or `E1b_<band>_<size>`.
  - `TorchPredictor(module, name, band, device, max_batch, size)`: runs in chunks.
  - `run_predictor(run_dir, device)`: loads `last.pt` (`model_config` → `PathlossNet`).
  - `OnnxPredictor(path, name, band)`: onnxruntime, batch 1, size 256.
  - `HybridPredictor(near, far)`: `near` = 256 network, `far` = big prior window (same band);
    the 256 network map is pasted into the far map at the right place; `los` from far, near
    part from near.
- `NetWithLos(net)`: module `(height, tx) -> (pl_db, los)` used for export; LoS from the
  network's own physics module. `PriorNet(band, coeffs, size)` same for the prior.

### 10.2 `export_onnx.py`
CLI: `python -m raynet.export_onnx --run <run> --out web/public/models/raynet_<band>.onnx`
and `--prior --band 58|415 --out web/public/models/prior_<band>.onnx`.
- Inputs `height` float32 [1,1,256,256] (metres above the window minimum), `tx` float32 [1,2].
  Outputs `pathloss_db` float32 [1,1,256,256], `los` float32 [1,1,256,256].
- `model.set_export_mode(True)` before export (ONNX-safe scan).
- `torch.onnx.export(module, (h, tx), tmp, dynamo=True, opset_version=18, input_names=...,
  output_names=...)`; then
  `onnx.save_model(onnx.load(tmp, load_external_data=True), out, save_as_external_data=False)`.
- Parity: run onnxruntime on 20 dev samples; |RMSE(ONNX) − RMSE(PyTorch)| ≤ 0.01 dB
  against the truth and at most 1 % of pixels above 0.01 dB, else fail. RMS and max are reported (see `DECISIONS.md`, 2026-12-23).
- Write `web/public/models/model_card.json`: run name, band, params, val RMSE (read from
  `results/eval/<run>/val_summary.json`; `null` if missing), commit, file size, date.
- If a file is > 25 MB, also try fp16 weights (`onnxconverter_common`, optional dep) and report.

### 10.3 `terrain.py` (real lunar terrain)
- `read_geotiff(path) -> Raster(height, pixel_m, x0, y0)` with `tifffile`: tags
  ModelPixelScale (33550) and ModelTiepoint (33922); pixel-registered (centre of pixel (0,0)
  is `x0 = tie_x + pixel_m/2`, `y0 = tie_y − pixel_m/2`). `write_geotiff` for tests.
- `resample(raster, row0, col0, rows, cols, target_m=1.0)`: bilinear
  (`scipy.ndimage.map_coordinates`, order 1), keeps pixel centres.
- `Region(name, height (1 m/px), x0, y0, pixel_m=1.0, source)` with `save/load` (.npz).
  `region_from_raster(raster, name, row0, col0, rows, cols)`.
- `window_origin(shape, tx, size=256)`: top-left of a window centred on the TX, **shifted inside
  the region** at the edge (never padded unless the region is smaller than the window).
  `model_window(region, tx, size)` → (window height, TX in window coordinates, origin).
- `slope_deg`, `roughness_m` (std of height minus a 9-px mean), `terrain_stats` (median slope,
  relief = max − min per 256 window).
- `terrain_gap.py` (CLI): compare slope/relief of 200 random windows of each real region with
  200 random training windows → `results/terrain_gap.md` + `results/figures/terrain_gap.png`.

`scripts/fetch_terrain.py --sites Site01 Site04`:
- URL `https://pgda.gsfc.nasa.gov/data/LOLA_5mpp/{site}/{site}_final_adj_5mpp_surf.tif`
  (LOLA 5 m/px south pole sites, Barker et al. 2021, Planetary and Space Science 203, 105119).
  Sites: Site01 (connecting ridge), Site04 (Shackleton rim), also Site07, Site11, Site20, Site23.
- Download to `data/terrain/<file>.part`, then rename. Write `data/terrain/manifest.json`
  (url, bytes, sha256, citation, date). Stop if a known sha256 changes. Each file ≈ 41 MB,
  3200 × 3200 float32, 5 m/px.

### 10.4 `planner.py`
- `LinkBudget(tx_power_dbm=20.0, rx_sensitivity_dbm=-100.0, margin_db=0.0)`:
  `max_pl_db = tx_power − sensitivity − margin` (default 120 dB), `rss_dbm(pl)`, `covered(pl)`.
- `SiteCoverage(site, origin, covered (S,S) bool)`: `in_region(shape)` → bool map of the region;
  `count(aoi, taken)`.
- `candidate_grid(aoi: bool map, stride, margin=0) -> (n,2)`: grid points starting at
  `stride // 2`, kept if inside the area of interest.
- `site_coverage(predictor, region, sites, budget, batch=16) -> list[SiteCoverage]`: window of
  size `predictor.size` around each site (`model_window`), predict, threshold.
- `greedy(coverages, aoi, n_tx) -> (picked indices, gains)`: each step takes the site with the
  most NEW covered AOI pixels; strict `>` so ties keep the **lowest index** (the website uses the
  same rule). Max coverage is submodular, greedy is within (1 − 1/e) of the optimum
  (Nemhauser et al., 1978).
- `search_sites(region, aoi, screen, n_tx, rerank=None, budget, stride=16, top_k=32) -> Plan`:
  screen all candidates with `screen` (prior, big window), keep the top K by own coverage,
  recompute them with `rerank` (Hybrid network) if given, then greedy.
  `Plan(sites, gains, covered, aoi_pixels, screened, reranked, info)` + `coverage` property.
- Important design note: with the default 120 dB budget a 256 m window is almost fully
  covered, so planning on 256 windows alone is meaningless; the screen predictor must use a
  window as big as the region (`prior_predictor(size=region size)`), and the network is pasted
  in the middle (`HybridPredictor`).

### 10.5 `links.py`
- `pl_at_points(predictor, region, sites, points) -> (n_sites, n_points)` PL; NaN where a
  point is outside the site's window.
- `link_margins(pl, budget)`: two-way link, margin = `max_pl − max(pl, plᵀ)` (the weaker
  direction); NaN if unknown or negative; diagonal NaN.
- `best_path(margin, start, goal) -> list[int] | None`: BFS layers (fewest hops), then among
  fewest-hop paths the one with the largest weakest-hop margin (layered DP), ties → lowest
  index. None if unreachable.
- `plan_relays(predictor, region, a, b, candidates, budget) -> RelayPlan(path, hop_margins_db,
  candidates)` with `found` and `relays`.
- `sample_polyline(points, step)` → (points, distances). `route_profile(predictor, region, tx,
  route, budget, step=1.0) -> RouteProfile(distance_m, points, rss_dbm, ok)`; `outages()` →
  list of (start_m, end_m). Unknown points count as outage.
- Note for the UI: model link = TX 3 m → RX 1 m, so relay hops are conservative.

### 10.6 `decision_eval.py` (product evaluation)
On terrains with 51 TX (dev: 20, val: 33), for thresholds 90/100/110/120 dB:
- every selector (random, "highest ground", E1b, E3, E4, ...) picks the TX with the highest
  PREDICTED coverage share; read the TRUE coverage of that TX from ground truth (valid mask,
  denominator = all pixels);
- regret (percentage points) = best true coverage − true coverage of the pick; also rank of the
  pick, recall@K (K = 1, 3, 5, 10), exact expected values for "random", bootstrap 95% CI.
- CLI `python -m raynet.decision_eval --data-root <data> --split dev|val [--run runs/...]`
  → `results/decision_<split>.md` + `_per_terrain.csv`.

### 10.7 Demos
- `scripts/plan_demo.py --dem <tif> --row R --col C --size-m 2048 --far 2048 --n-tx 3
  --stride 128 --top-k 16 [--run <run>] --out results/p_site01_demo` → JSON + PNG.
- `scripts/relay_demo.py --dem <tif> --row R --col C --size-m 2048 --out ...`: base A = highest
  point at least `--edge` m inside the crop, target B = lowest point (`--target lowest`) or the
  nearest uncovered point (`--target nearest-shadow`).

### 10.8 Golden cases (`tests/golden/planner_cases.json`)
Hand-made cases shared by Python and TypeScript:
- `link_budget`: (tx_power, sensitivity, margin, pl) → max_pl, rss, covered.
- `greedy`: small coverage matrices with ties and overlaps → picked, gains.
  Example: 5 sites × 4 pixels where sites 0 and 1 tie → the lower index wins.
- `relay_path`: margin matrices (null = no link) → path. Cases: (a) two 2-hop paths, weakest
  hop 1 vs 3 dB → take the 3 dB one; (b) weak direct link beats a strong 2-hop path (fewest
  hops first); (c) equal paths → lower index; (d) unreachable → null.
Cursor: compute every expected output by hand from the rules above and explain each case in a
`comment` field.

---

## 11. Analysis for the report

### 11.1 Order (after the runs)
1. `evaluate` dev + val for E1, E1b (both bands), E0, E3, E4, E5a, E4_415.
2. `results_table` → README + `results/tables/results.md`.
3. `hypotheses`: E3 vs E4 (H1, H2), E5a vs E4 (H2b), E0 vs E4 (H3).
4. `figures`, `timing`, `decision_eval --split val` with E1b, E3, E4.
5. Real-terrain demos (plan + relay) with E4.

### 11.2 What the report must say (checklist)
- [ ] Every number comes from a results file; run names are listed.
- [ ] Model choice used only the dev split; val numbers are final.
- [ ] Organizer numbers are labelled "hidden test set, 450 + 150 epochs".
- [ ] Diffraction is disabled in the data; J is a shadow-depth feature.
- [ ] One seed per run (limitation).
- [ ] Negative results are reported as they are.
- [ ] Real terrain is out of the training distribution (terrain gap); no error claims there.

### 11.3 Statistics with one seed
Without several seeds we cannot measure seed variance. Report: the per-map Wilcoxon test, the
terrain-mean Wilcoxon test (maps of one terrain are not independent) and the terrain-level
bootstrap CI. Say clearly that seed variance is not included.

---

## 12. Tests (pytest; all CPU; data tests skip without data)

| File | What it checks |
|---|---|
| `test_config.py` | `base:` inheritance, deep merge, save/load round trip |
| `test_splits.py` | groups, 5% per group, fixed seed gives the same split, no overlap train/dev |
| `test_data.py` | dihedral: all 8 transforms keep `height[tx]`; `dihedral_point` matches `dihedral` on a one-hot map; dataset item shapes/dtypes (synthetic tiny dataset written to `tmp_path`) |
| `test_physics.py` | test vectors (§6.3); `scan_max_exclusive` == exclusive `torch.cummax` (values and indices) for R = 256 and 363; flat terrain → LoS everywhere, J = 0, prior = FSPL; wall test (flat, 10 m wall at cols 150-152, TX (128,100): (128,200) NLOS with J > 20 dB, (128,130) LoS); LoS vs `los_bruteforce` on 10 random smooth terrains ≥ 99% mean, ≥ 98.5% worst; 90° rotation of height + TX rotates the LoS map (≥ 99% agreement) |
| `test_prior.py` | E1 = FSPL + J; E1b with coeffs [0,1,1,0,0] equals E1; big window (size 512) prior equals the 256 prior in the middle region within 0.5 dB |
| `test_calibrate.py` | lstsq recovers known coefficients from synthetic data |
| `test_models.py` | shapes for e2/e3/e4/e5a; zero-init → E3/E4 output equals the E1b prior at start; E4 and E5a have the same parameter count; `export_mode` gives the same output as cummax (< 1e-5); polar round trip (smooth image → polar → Cartesian) small error |
| `test_train.py` | `lr_factor` shape; 2-step training on a tiny synthetic dataset runs on CPU; resume mid-epoch gives the same weights as an uninterrupted run (same seed); masked loss ignores invalid pixels |
| `test_metrics.py` | pooled RMSE by hand; regions disjoint and cover the valid mask; coverage counts; mask division uses `mask.sum()` |
| `test_evaluate.py` | E1 evaluation on a synthetic dataset writes both files with the expected columns |
| `test_hypotheses.py` | synthetic per-map files: known differences → expected test direction and shares |
| `test_onnx.py` | export a small E4 (width 8) and the prior; onnxruntime output vs PyTorch ≤ 0.01 dB; one file, no `.onnx.data` |
| `test_engine.py` | `prepare_inputs` errors; prior predictor shape; Hybrid pastes the near window |
| `test_terrain.py` | GeoTIFF write/read round trip; resample keeps pixel centres; window shifted inside at edges |
| `test_planner.py` | golden link budget and greedy cases; a fake "disk" predictor (PL = 50 + 2·d, covered radius 35 px) gives expected site choices |
| `test_links.py` | golden relay paths; fake "wall" predictor: flat → 0 relays, wall with a gap → 1 relay in the gap, closed wall → no chain; route outage detection |
| `test_decision_eval.py` | regret/recall on synthetic terrains; exact random recall |
| `test_pipeline.py` | stage order, skip when done, `--max-hours 0` starts no training, a failing stage writes FAIL and stops |
| `test_make_bundle.py` | the zip has the code and never `data/`, `.venv/`, `*.pt`, `*.npy` |
| `test_data_real.py` | (needs data) `check_data` passes on 50 samples; one real item; E1b prior on 2 real maps has finite values |

---

## 13. Website: RayNet Planner (`web/`)

### 13.1 Goal and pages
A static site (GitHub Pages) where a visitor plans radio coverage on lunar terrain. The model
runs **in the browser** (onnxruntime-web, WASM, in a Web Worker). No server.

Single page app with three areas:
- **Left panel (controls):**
  - Terrain picker: gallery of tiles (generated 256 m terrains + 8 val terrains) and real
    regions (LOLA Site01, Site04 crops, 1-2 km).
  - Tool tabs: **Coverage (T1)**, **Best sites (T2)**, **Relays (T3)**, **Route (T4, stretch)**.
  - Band toggle 415 MHz / 5.8 GHz. Link budget: TX power (dBm), RX sensitivity (dBm), margin
    (dB) → shows max PL. Display: RSS dBm / PL dB. Overlay opacity.
- **Centre:** canvas with hillshade + colour overlay (viridis/cividis), TX stars, dashed shadow
  outline, relay chain lines, colour bar. Zoom/pan for real regions. Hover read-out:
  (x, y, height, PL, RSS, LoS).
- **Right/bottom cards:** covered area %, mean RSS, LoS %, inference time, model card
  ("RayNet E4, val RMSE x.xx dB" from `model_card.json`), trust warning for real terrain.
- Sections below: How it works (3 steps), Results (table generated from `results.md` at build
  time), About (course, author, AI-use statement, data and code licences, GitHub link).

### 13.2 Behaviour
- **T1 Coverage (256 tiles):** click → TX at `row = floor(v / scale)`, `col = floor(u / scale)`;
  run `raynet_<band>.onnx`; show map. Arrow keys move the TX by 1 px. Debounce 150 ms, cache by
  (tile, tx, band). "Compare with ray tracing" on val tiles at dataset TX positions: ground
  truth, error map, RMSE over valid pixels.
- **T1 on real regions:** network on the 256 window around the TX (window shifted inside at
  edges) + prior outside (prior ONNX on a coarser far grid or on 256 tiles around); show the
  "neural" zone border.
- **T2 Best sites:** user draws a rectangle (AOI) and picks N (1-5) and stride. Screen all
  candidates with `prior_<band>.onnx`, rerank the top K (default 8) with the network, greedy
  (same rule and tie-break as Python; golden cases). Show progress and allow "Cancel".
- **T3 Relays:** user clicks A and B; candidates on a grid; pathloss between nodes from the
  predictions; `best_path` port (golden cases). Show hops and margins; say "conservative
  (TX 3 m → RX 1 m)".
- **Trust:** on real regions show the terrain-gap warning when the window's relief or median
  slope is above the training 99th percentile (numbers from `results/terrain_gap.json`, copied
  to `web/public/data/`).

### 13.3 Code structure
```
web/
  index.html  vite.config.ts (base: "/<repo>/")  package.json  tsconfig.json
  src/
    main.ts               UI wiring
    ui/                   panels, canvas, colour map, legend, hillshade
    model/worker.ts       onnxruntime-web session(s), predict(height Float32Array, tx) -> {pl, los}
    model/client.ts       promise API to the worker, cache
    planner/budget.ts     port of LinkBudget
    planner/greedy.ts     port of greedy (tie = lowest index)
    planner/relay.ts      port of link_margins + best_path
    planner/sites.ts      candidate grid, screen + rerank
    data/tiles.ts         load tiles/regions (float16 decode function, no Float16Array)
  public/
    models/raynet_58.onnx raynet_415.onnx prior_58.onnx prior_415.onnx model_card.json
    tiles/index.json  tiles/<id>/height.f16  pl58_<k>.f16  mask58_<k>.bin ...
    regions/index.json  regions/<id>.f16 (1 m/px, ≤ 2048 × 2048)
    data/terrain_gap.json
  tests/
    golden.test.ts        Vitest: reads ../tests/golden/planner_cases.json
    float16.test.ts
    e2e.spec.ts           Playwright: page loads, no console errors, click draws a map < 5 s
    parity.spec.ts        3 fixed cases vs PyTorch reference outputs (≤ 0.05 dB)
```
- `onnxruntime-web` pinned to one exact version; set `ort.env.wasm.wasmPaths` to the absolute
  URL of the copied WASM files; single thread (GitHub Pages has no COOP/COEP).
- Assets made by `scripts/make_web_assets.py`: tiles (float16 raw little-endian, 256×256),
  val ground truth + masks (packbits), regions (float16), `index.json` files, reference outputs
  for the parity test, copy of golden cases and terrain gap. Total assets ≤ 40 MB.
- Generated terrains (optional): LunarTerrainGenerator (MIT,
  `pip install git+https://github.com/anderspearson206/LunarTerrainGenerator.git`,
  `gen = LTGen(size=256); gen.generate_crater_dict(max_radius=1000); hm = gen.gen_highland()`).
  Needs a C compiler for `noise` → run on Colab, not Windows. If skipped, use 16 val
  terrains only.
- Works on a 360 px wide phone (canvas scales). Colour-blind safe colour map.
- `.github/workflows/pages.yml`: on push to main → `npm ci && npm run build` in `web/` →
  deploy `web/dist` to GitHub Pages.

### 13.4 Website milestones
- **W1:** skeleton with the prior ONNX on val tiles (works before any training finishes).
- **W2:** RayNet ONNX (both bands), compare with ray tracing, results section.
- **W3:** T2 best sites + T3 relays on tiles; golden tests pass.
- **W4:** real regions (Site01, Site04), trust warnings.
- **W5 (stretch):** T4 route, 3D view (three.js), upload your own heightmap, TR/EN switch.

---

## 14. Run book (the owner runs these, in order)

Laptop = Windows PowerShell in `C:\Users\raheem\Desktop\workspaces\raynet-crc`. PowerShell
blocks scripts on this laptop, so `activate` does not work: always call the venv Python
directly (`.venv\Scripts\python.exe`). ✅ = what you should see.

### Step 0 — laptop setup (once; CPU torch is enough, no CUDA needed)
```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -e ".[dev,export]"
```
✅ `.venv\Scripts\python.exe -c "import raynet, torch; print(torch.__version__)"` prints a version.

### Step 1 — after every phase: lint and tests (laptop)
```powershell
.venv\Scripts\python.exe -m ruff check src tests scripts
.venv\Scripts\python.exe -m pytest -q
```
✅ "All checks passed!" and all tests pass. Then commit and push.

### Step 2 — small data checks (laptop, optional, CPU, a few minutes)
```powershell
.venv\Scripts\python.exe -m raynet.check_data --root data/LunarRM --max-samples 200
.venv\Scripts\python.exe scripts/make_dev_split.py --data-root data/LunarRM
```
✅ `RESULT: PASS`; dev split 20 + 286 terrains, 1306 maps per band. Commit `splits/dev_terrains.txt`.
(If skipped, the Colab pipeline makes the split itself with the same seed.)

### Step 3 — CPU smoke test of the code path (laptop, after Phase C)
```powershell
.venv\Scripts\python.exe -m raynet.pipeline --work work_smoke --data data/LunarRM --stages env,check_data,dev_split --list
.venv\Scripts\python.exe -m raynet.train --config configs/e4_raynet_58.yaml --data-root data/LunarRM --out work_smoke/runs --epochs 1 --limit-batches 2 --dev-max-batches 2 --num-workers 0
```
✅ the run folder has `metrics.csv` and `last.pt`. Delete `work_smoke` after.

### Step 4 — make the bundle and upload it (laptop, when Phases A-G are done)
```powershell
.venv\Scripts\python.exe scripts/make_bundle.py
```
✅ `dist/raynet_bundle.zip` (< 5 MB). Upload it to Google Drive as
`MyDrive/raynet-crc/raynet_bundle.zip`. Also upload `notebooks/colab_pipeline.ipynb` (or open it
from the zip) in Colab.

### Step 5 — Colab (by hand, or ask Claude to run it through the Colab connection)
1. Open `colab_pipeline.ipynb` in Colab. Runtime → Change runtime type → **T4 GPU**.
2. Run cells 1-4 (settings, Drive, bundle, start). Allow the Drive pop-up.
3. Run cell 5 (progress) whenever you want. ✅ `status.txt` shows stages ending with `DONE`.
4. Keep the tab open and the laptop awake. If Colab stops, run cells 1-4 again (it resumes).
5. Expected total: about 16 GPU hours + E0 (2-3 sessions).
Sanity: in each training the dev RMSE falls over the epochs and ends clearly below E1b's dev RMSE.

### Step 6 — download the results (laptop)
Download `MyDrive/raynet-crc/raynet_results.zip` and unzip it in the repo folder:
`results/` (commit these small files), `web/public/models/` (ONNX + model card),
`web/public/` assets, `runs/<run>/last.pt` (not committed).
✅ `results/tables/results.md` has numbers; README results block is filled.

### Step 7 — website (laptop)
```powershell
cd web
npm install
npm run test
npm run dev
```
✅ site at `http://localhost:5173/<repo>/`; a click draws a map. Push → the Pages workflow
deploys it.

## 15. Build order for Cursor (phases)

Each phase ends with: files list, commands for the owner (from §14), and a short
`PROGRESS.md` entry. Do not start the next phase before the current phase's tests pass
(the owner tells you).

| Phase | Build | Acceptance (owner runs, laptop) |
|---|---|---|
| A | repo skeleton, pyproject, .gitignore, CI, config, run_info, index, splits, check_data, data + tests | Step 1, 2 |
| B | physics, prior, calibrate, metrics, evaluate (priors) + tests | Step 1 |
| C | unet, raynet, wrapper, train (mid-epoch resume, sampler draws k), configs + tests | Step 1, 3 |
| D | pipeline.py (stages 1-9), make_bundle.py, colab_pipeline.ipynb, run_official, models/official + tests | Step 1, 3 |
| E | results_table, hypotheses, figures, timing + tests; pipeline stage `analysis` | Step 1 |
| F | engine, export_onnx + ONNX tests; pipeline stage `export` | Step 1 |
| G | terrain, terrain_gap, fetch_terrain, planner, links, decision_eval, demos, golden cases, make_web_assets + tests; pipeline stages `terrain`, `web_assets`, `package` | Step 1, then Step 4 + 5 (the Colab job) |
| H | website W1-W4 + Vitest + Playwright + pages workflow (uses the downloaded results) | Step 6, 7 |
| I | README (install, quick start, results block, licences, citation), report figure list | review |

All Python work (A-G) is finished and tested on the laptop BEFORE the Colab job. Then ONE
bundle goes to Colab and the pipeline runs everything. Phase H starts after the results zip is
downloaded (W1 with the prior can start earlier, using a prior ONNX exported on the laptop).

---

## 16. Known pitfalls
- `torch.cummax` breaks ONNX export → use the scan functions (§6.4).
- `grid_sample` wants **(x, y)** in the last grid dimension, not (row, col).
- Physics features must run in fp32 (atan2/log10 are unsafe in fp16): disable autocast there.
- Masks: trust the mask, not `pl == 145.0` (float16 spacing at 145 dB is 0.125).
- `terrain_id` has leading zeros: keep it a string.
- Windows: DataLoader workers re-import the dataset; do not keep open memory maps in the pickled
  state; `num_workers=0` locally.
- The dynamo ONNX exporter writes an external `.onnx.data` by default; re-save as one file.
- Colab free: the runtime stops when the browser/laptop sleeps; that is why runs save every
  300 steps and resume, and why the pipeline skips finished stages.
- Windows PowerShell on this laptop blocks scripts: use `.venv\Scripts\python.exe` directly.
- Do not reinstall torch on Colab (`pip install -e .` must not pull a CPU torch: keep
  `torch>=2.2` as the only torch requirement).
- In shell scripts, `pgrep -f <name>` also matches the shell that runs it; check running
  processes with `ps aux | grep '[b]ash scripts/queue'`.
- Official baseline: never use its `_best.pt` (chosen on val); use `_last.pt`.
- 256 m window + 120 dB budget covers almost the whole window → the planner needs big prior
  windows (§10.4).
- Real LOLA terrain is much steeper than the training terrains (out of distribution): warn,
  do not claim accuracy there.
