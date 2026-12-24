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

### Evaluate priors in phase B

`--model e1` and `--model e1b` were the only model paths in phase B.
`--run` and `--official` arrived in phase D. Region LoS was already the shared
`PhysicsFeatures` grid, so those paths did not need a new region definition.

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

## 2026-12-20 — Phase D

### Finished run

`--resume auto` on a folder that already has `DONE` prints
`already finished: <run_dir>` and returns 0 before it opens the dataset.

### CUDA loaders

On a CUDA device the train and dev loaders set `pin_memory=True`. When
`num_workers > 0` they also set `persistent_workers=True`. Batch tensors use
`.to(device, non_blocking=True)`. CPU runs keep pinning and non-blocking off.

### Official repo, commit fa3ef9b (read, not copied)

`train.py` exposes `build_parser`, `make_loaders`, and `main`.
`make_loaders(ld, args)` builds `LunarRadioMapDataset` for `split="train"`
(augment on unless `--no-augment`) and `split="val"` (augment off), then
`DataLoader(..., pin_memory=True, persistent_workers=num_workers > 0)`.
It returns `(train_loader, val_loader, train_ds)`. `main` reads `pl_min` and
`pl_max` from that dataset. Those are the global `pathloss_range_db`, not the
per-band range.

`LunarRadioMapDataset` stores `self.rows` from the index CSV and
`self.samples` as pairs `(row_index, band)`.

A checkpoint holds `model`, `opt`, `sched`, `lr_sched`, `epoch`, `best`,
`args`, and `metrics`. The weight key is `model`. `args["phase"]` is
`firstU` or `secondU`.

`RadioWNet(inputs, phase).forward` returns a list `[output1, output2]`.
`firstU` trains output 0. `secondU` trains output 1. `inputs=2` when the band
is not `both`.

Default `run_name` is `radiownet_{band}_{loss}_{phase}`, filled in the
official `__main__` after `parse_args`, not inside `build_parser`. `secondU`
turns a missing `--init-from` into `"auto"`. `"auto"` loads `_best.pt` first
and `_last.pt` second. `_best.pt` was chosen on the real val split, so this
wrapper refuses `auto` and the pipeline passes the firstU `_last.pt` explicitly.

Our replacement `make_loaders` keeps the official signature. Train samples
are the official train split with dev terrains removed. The loader that the
official code calls "val" is the official train split filtered to the dev
terrains, with augment off. The real val split is never opened. The two
terrain sets must be disjoint and the dev set must not be empty.

`run_official` writes `<out>/<run_name>_wrapper.json` with the dev-file sha1,
both commits, and the sample counts.

### Smoke dev cap

The smoke stage trains E4 for 3 batches and 1 epoch. It also passes
`--dev-max-batches 2`. BUILD_PLAN does not name that cap. Without it the smoke
run would score all 1306 dev maps.

### Pipeline paths

Training and prior evaluation use `work/splits/dev_terrains.txt` and
`work/results/e1b_coeffs.json`. The pipeline passes those paths with
`--dev-file` and `--e1b-coeffs` (and `--coeffs` for evaluate). The copies
inside the YAML files are not the Colab paths.

### Colab torch

The notebook installs the package with `pip install -e /content/raynet --no-deps`,
then installs numpy, scipy, pyyaml, matplotlib, and tifffile. That leaves
Colab's CUDA torch in place. `pyproject.toml` depends on `torch>=2.2`, so a
normal `pip install -e` could replace it.

### Drive zip path

`DATA_ZIP` is `/content/drive/MyDrive/raynet/data/LunarRM.zip` (BUILD_PLAN §9.4).
The code bundle and the work folder stay under `MyDrive/raynet-crc/`.

### Smoke folder

A half-finished `work/smoke_run` makes `train.py` exit 2 because `last.pt` is
already there and `--resume` was not passed. The smoke stage deletes that folder
with `shutil.rmtree(..., ignore_errors=True)` before it starts.

### Finished official phases

`firstU` is skipped when `radiownet_58_masked_firstU_last.pt` has `epoch == 11`
(12 epochs, saved index 11) or when `secondU_last.pt` already exists. `secondU`
is skipped when its checkpoint has `epoch == 3`. Opening a finished official run
rewrites `summary.json` with `best: inf`, so those calls are not made.

### Torchvision stub

`run_official.load_train_module` calls `_stub_torchvision()` before it executes
the official `train.py`. That file imports `radiounet`, which imports
`torchvision`. The laptop does not have torchvision. Colab does, so the stub
returns immediately there.

### Bundle and the copied data zip

`*.egg-info` directories stay out of `raynet_bundle.zip`. After `prepare_data`
unpacks a zip it copied onto local disk, it deletes that copy. The zip on Drive
is not deleted.

## 2026-12-20 — Phase E

### Missing results stay TBD

`results_table`, `hypotheses`, `figures`, and `timing` read
`work/results/eval/*/{val_summary.json,val_per_map.csv}`. A missing run is the
word TBD. They do not fill in a number. Example maps need the val height maps,
so that figure is left as TBD.

H1 passes at a pooled RMSE drop of at least 0.3 dB and a per-map Wilcoxon
p below 0.05. H2 passes when at least half of the SSE drop is in NLOS-core
plus the border. H2b passes when E4 beats E5a on the same Wilcoxon rule.
H3 also needs an inference time under 500 ms. Seed variance is not included.

## 2026-12-20 — Phase F

### ONNX scan

`set_export_mode(True)` is turned on before export. The learned horizon then
uses `scan_max_inclusive`, which matches `torch.cummax`. The physics horizon
already uses `scan_max_exclusive` in every forward, including export.
The file is saved again with `save_as_external_data=False`, so there is no
`.onnx.data` sidecar.

### Window minimum

`prepare_inputs` subtracts the per-window minimum, as in BUILD_PLAN §10.1.
Elevation features use height differences, so they do not change. The learned
height channel does change, because training saw absolute metres.

## 2026-12-20 — Phase G

### ONNX file size

Export sets `export_mode` on the Cartesian physics and on the polar branch.
In that mode the radius and angle grids are built with `arange` inside
`forward`, not stored as buffers. `torch.onnx.export` is called with
`optimize=False`, because the optimizer would still bake those grids in as
constants. The parity limit stays 0.01 dB. The size test requires
`raynet_*.onnx` at most 12 MB and `prior_*.onnx` at most 1 MB.

### H3 clock

H3 uses `onnx_cpu_s` only. A torch time does not pass or fail the speed claim.
The export stage writes that field into `timing.json` after the ONNX files
exist, then rewrites `hypotheses.md`. It does not measure the torch time again.
An export whose files exist but whose ONNX times are still null is not done.

### Terrain, decision, package

A missing `--terrain` folder (default `MyDrive/raynet/data/terrain`) is SKIP,
not FAIL, and the stage is tried again next session.
`decision` is its own stage so a finished analysis is not repeated.
`--decision-terrains` and `--decision-sites` limit the dev subset. The default
is every dev terrain that has at least 51 transmitters.
`raynet_results.zip` contains results, models, web assets, and
`runs/*/{metrics.csv,summary.json,config.yaml}`. Checkpoints stay in the work
folder and are not zipped.

## 2026-12-23 — ONNX parity rule

The export of the trained nets stopped: the largest pixel difference was 0.40 dB, above 0.01 dB.
The owner approved a new rule (it replaces "max <= 0.01 dB"):

- RMS difference of every checked map <= 0.01 dB, and
- at most 1 % of all checked pixels differ by more than 0.01 dB.
- The largest difference is written to `parity.json`, but it is not a limit.
- The check uses 20 dev maps (before: 3).

Likely reason: two hills on one ray have almost the same angle, and float rounding picks the
other hill as the edge. Then nu jumps at that point. Measured on the physics part only, 40 dev
maps: 37 pixels in 1 map were above 0.01 dB, max 0.146 dB. The trained nets are checked by the
export stage itself.

### Second change, same day

With the rule above, raynet_58 passed and raynet_415 failed: worst map RMS 0.0114 dB, share of
pixels above 0.01 dB 0.043 %, max 1.09 dB. Test without ONNX: moving the terrain by up to
0.01 mm in PyTorch changes the physics output of one map by 0.011 dB RMS (20 dev maps, 415 MHz).
So the RMS limit was as small as the rounding sensitivity of the method itself.
The owner approved this rule:

- |RMSE of ONNX - RMSE of PyTorch| against the ray-traced maps <= 0.01 dB (20 dev maps, valid
  pixels), and
- at most 1 % of the pixels differ by more than 0.01 dB (not changed).
- RMS and max differences are written to `parity.json`, and we report them.

## 2026-12-23 — RayNet-L (written before the runs)

First results on val, 5.8 GHz: E3 5.298, E4 5.153, E5a 5.264 dB. H1, H2 and H3 failed, H2b passed.
These verdicts stay in the report.

Why a larger model: E4 underfits. At epoch 16 the training loss 0.00070479 is about 4.91 dB, and
dev is 4.95 dB. So more capacity and more epochs can help, and overfitting is not the limit.

Plan (approved by the owner):

1. ONNX: the exported file ran the physics twice (once for the net, once for the LoS output).
   Remove the second pass. Same weights and same parity rule. Measure H3 again. The first times
   stay in `timing_double_physics.json`, the first report in `hypotheses_first.md`.
2. Pilots, 4 epochs each, compared on dev only: `wide` (U-Net width 48) and `wide_rays` (width 48,
   ray branch with 48 channels and 3 scans). `wide_rays` is chosen only if it is at least 0.03 dB
   better, because it is slower. A candidate that does not fit on the GPU is out.
3. Final runs, 24 epochs, seed 0: E4L (the chosen config) and E3L (same width, no ray branch).
   No early stopping. We evaluate `last.pt`, and val once per model.

New hypotheses:

- H4: E4L is at least 0.3 dB better than E4 on val, per-map Wilcoxon p < 0.05. E4L has more
  parameters and more epochs than E4, so H4 is about the size of the model, not about the rays.
- H5: E4L is better than E3L on val with p < 0.05. This is the fair test of the ray branch at the
  larger size. The difference in dB and its confidence interval are reported in any case.

Checked and dropped: the angle between the surface and the ray as an extra input. In a small test
on 60 dev maps it changed the LoS error of a per-pixel fit only from 5.87 to 5.74 dB.

## 2026-12-24 — RayNet-L results

Val, 5.8 GHz: E4L 5.094, E3L 5.257 dB. H4 failed (0.059 dB better than E4, target 0.3).
H5 passed (0.163 dB better than E3L, 95% interval 0.10 to 0.21). ONNX CPU time without the second
physics pass: 0.676 s, so H3 still fails on its speed part.

## 2026-12-24 — True TX (written before the runs)

The organizers corrected the dataset description in December 2026: the TX is not 3 m above the
terrain. The height varies per sample (1.18 to 3.69 m, mean 2.46 m) and is now given in
`<split>_tx_heights.csv`. All runs before this date used 3 m.

The two height columns also show that the index pixel is not the exact TX position. The exact
position is (row * 255/256 + 1, col * 255/256): there, terrain + tx_agl_m equals tx_z_m (RMS 4 mm,
largest difference 4 cm, 2500 train maps). At the index pixel the difference is up to 1 m.

Check on 44 dev maps at 5.8 GHz, E1b form refitted each time: 7.17 dB with 3 m at the index pixel,
6.98 dB with 3 m at the exact position, 4.60 dB with the true height at the exact position.

Plan:

1. E1b is fitted again on dev with the true TX (`e1b_true_coeffs.json`).
2. E4T and E3T, both bands: the configs of E4 and E3, only the TX changes.
3. E4X, both bands: the size and budget of RayNet-L (24 epochs) plus 4 geometry maps (clearance,
   relative height, grazing angle and its log). In a per-pixel fit on the same dev maps these
   lowered the error from 4.52 to 4.30 dB.
4. Seed 0, no early stopping, `last.pt`, val once per model. First-round results stay in the
   report, marked "3 m".

New hypotheses, 5.8 GHz val, per-map Wilcoxon p < 0.05:

- H6: E4T is at least 0.5 dB better than E4 (wrong TX height was the main limit).
- H7: E4T is better than E3T (the ray branch still helps when the physics is right).
- H8: E4X is better than E4T.

The LoS and border regions of the new runs use the true TX, so region numbers are not directly
comparable with the first round. The RMSE over all valid pixels is comparable.
