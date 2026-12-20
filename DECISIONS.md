# Decisions

Choices made while building. Each note has a date, the choice, and why.

## 2026-12-19 — Phase A

### Dev split when a group contributes one terrain

`numpy` can return a single string when the draw size is 1. A loop over that string
splits the terrain id into characters. `make_dev_split` wraps the draw with
`np.atleast_1d`. On the real training set the draw sizes are 20 and 286, so the
chosen ids match the reference code in BUILD_PLAN §5.4.

### Test split files are optional

This laptop copy has train and val only. `check_data` checks test files when
`test_index.csv` is present. A missing test split is not a failure.

### Valid-share check

The shares 99.27% (415 MHz) and 89.57% (5.8 GHz) are the full-dataset numbers from
BUILD_PLAN §3.2. They are judged only when the split size matches `metadata.json`
and at least 500 maps are read. Tolerance is 1 percentage point at 415 MHz and
2 points at 5.8 GHz, because a random subset is not the exact full mean.
A 50-map smoke check still checks ranges, masks, the 145 dB fill, and free-space
loss near the transmitter.

### Near-TX free-space check

"Within 2 px" means Euclidean distance of 2 m or less. The check passes when at
least 95% of the valid pixels in that disk are within 15 dB of free-space loss.
The median error and the fraction are printed.

### 145 dB fill

Invalid 5.8 GHz pixels are counted as filled when `|PL - 145| <= 0.0625` dB.
That is half of the float16 step at 145 dB, so it matches the stored value 145.0.
The pass line is 99% or more, as in BUILD_PLAN §5.5.

### Flat arrays only

`LunarRMDataset` reads the flat files from BUILD_PLAN §3.3 (`train_pl415.npy` and
so on). The nested layouts in the official loader are not used.

### Numpy free-space loss in `check_data`

The data check needs free-space loss before the physics module exists.
`check_data.fspl_db` is the numpy form of the formula in BUILD_PLAN §6.2.
Phase B adds the torch form in `raynet.physics`.

### Official terrain counts

When `metadata.json` has `split.summary`, terrain counts must match it, and every
terrain must have 1 or 51 transmitters. Small synthetic sets omit that block, so
unit tests do not need a full dataset.

### Random subsets

Value checks use numpy seed 0. The example figure uses seed 1. The same command
prints the same report.

### Website job in CI

`.github/workflows/ci.yml` has a web job, but it runs only when `web/package.json`
exists (phase H). Otherwise phase A would fail CI because the site is not written yet.
`pages.yml` is part of phase H.

### `test_data_real.py` and E1b

BUILD_PLAN §12 also asks for an E1b prior check on two real maps. That needs
`PriorModel`, which is phase B. The file now checks `check_data` on 50 maps and
one real sample.

### `git_commit` default

The default repository is the current folder at call time (`Path.cwd()` inside the
function). A default argument would freeze the folder at import time, and ruff
rule B008 rejects that call in a default.

### `requirements.txt`

The pins are filled from the environment used to build phase A, after `pip install`.
Torch is not pinned, so a later `pip install -e .` does not replace the torch that is
already installed.

## 2026-12-20 — Phase B

### Heavy work runs on Colab

Owner decision: calibration, training, and full evaluation run only on Colab.
The laptop uses CPU torch for lint, unit tests, and small data checks. Kaggle is
not used.

### Writable copies in `LunarRMDataset.get`

Height, pathloss, and the packed mask are copied with `np.array(..., copy=True)`.
On numpy 2, `np.array` without `copy=True` keeps a non-writable memory-map view
when the dtype already matches. DataLoader then warns: "The given NumPy array is
not writable".

### Dihedral index k

BUILD_PLAN §7.6: `k` is not drawn with `random` inside `__getitem__`. The training
sampler draws `k` from the epoch generator (`manual_seed(seed * 100_003 + epoch)`)
and passes the pair `(idx, k)` into the dataset. Implemented in phase C. An int
index returns `k = 0`.

### Evaluate in this phase

`--model e1` and `--model e1b` are implemented. `--run` and `--official` stop with
a short message and exit code 2. Those paths need the trained nets from later phases.

### 512-window prior compared on the inner area

The test compares the size-512 prior with the size-256 prior on the inner 192
pixels. Pixels near the edge of the 256 crop see border padding, so they are not
the same terrain as the big window.

### `los_bruteforce`

Numpy line test used only by `test_physics.py`. The model uses the polar horizon
scan, not this helper.

### Calibration sums stay on CPU

`normal_terms` follows the batch, so on a GPU the matrices are CUDA tensors.
`fit_loader` copies them with `.cpu()` before adding. The float64 totals never
move to the GPU. Without that copy, `--device cuda` raises a device mismatch.

### Device default

`calibrate` and `evaluate` default `--device` to `cuda` when a GPU is present,
and `cpu` otherwise. Training uses the same rule when `--device` is omitted.

### Val evaluation does not open the dev file

`--split val` builds `LunarRMDataset(root, "val", band)` directly. The dev file
is read only for `--split dev`.

## 2026-12-20 — Phase C

### Region LoS is always the shared physics grid

`los_core`, `border`, and `nlos_core` use a LoS map from `PhysicsFeatures()`
with T = 720 and dr = 1. That map is computed in `evaluate_loader` and is not
taken from the model. E1 and E1b happen to use the same grid internally. E0, E3,
E4, and E5a will use this same call when their evaluation is wired up, so the
regions stay comparable. TTA still averages only the pathloss prediction.

### Sampler owns k

`DihedralSampler` yields `(idx, k)`. The dataset applies that k in `get`. A
resume skips finished batches but still draws their k values, so the remaining
batches match an uninterrupted run.
