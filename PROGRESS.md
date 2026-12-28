# Progress

GPU hours used: 0.

## Phase A — skeleton and data (2026-12-19)

Done. Package layout, config, run info, index, dev split, data check, dataset, tests.

Checked on this laptop (CPU torch, no training):

- `ruff check src tests scripts` — all checks passed
- `pytest -q` — 32 passed (real-data tests ran; the dataset is on the laptop)
- `python -m raynet.check_data --root data/LunarRM --max-samples 2000` — `RESULT: PASS`

`splits/dev_terrains.txt` is not written yet. The owner runs step 2 and commits that file.

## Phase A fixes and phase B — physics and priors (2026-12-20)

Done on the laptop with CPU torch. No calibration and no full-data evaluation.

Phase A fixes:
- `LunarRMDataset.get` copies height, pathloss, and the packed mask (`np.array(..., copy=True)`).
- A DataLoader test checks that the "not writable" warning is gone.
- Functions that had no docstring now have a one-line docstring.
- Phase C note is in `DECISIONS.md`: the sampler will draw dihedral `k`, not `__getitem__`.

Phase B:
- `physics.py` (reference scan, plus `los_bruteforce`)
- `models/prior.py`, `calibrate.py`, `metrics.py`, `evaluate.py` (`--model e1|e1b`)
- `tests/data/test_vectors.json` and the phase B tests

Checked here:
- `ruff check src tests scripts` — all checks passed
- `pytest -q` — 51 passed (the formula-vector failure was a float32/float64 mismatch in the test; fixed)

Not run here (Colab pipeline): `raynet.calibrate`, full `raynet.evaluate` on dev or val.

Next: phase C, after the owner confirms step 1.

## Phase B fixes and phase C — trained models (2026-12-20)

Done on the laptop with CPU torch. No full training, no calibration, no full-data evaluation.

Phase B fixes:
- E1b sums are added on CPU (`.cpu()` after `normal_terms`).
- `--device` defaults to cuda when a GPU exists, otherwise cpu.
- `--split val` does not open the dev file.
- Region LoS in `evaluate_loader` comes from `PhysicsFeatures` (T=720, dr=1), not from the model.

Phase C:
- `models/unet.py`, `models/raynet.py`, `models/wrapper.py`
- `train.py` with the seeded sampler, mid-epoch `last.pt`, `best_dev.pt`, `metrics.csv`
- `configs/` for E2, E3, E4, E5a
- `tests/test_models.py`, `tests/test_train.py`

Checked here: ruff clean, `pytest -q` — 65 passed.

Not run here: `raynet.train` on LunarRM, `raynet.calibrate`, full `raynet.evaluate`.

Next: phase D, after the owner confirms step 1 and the step 3 train smoke.

## Phase D — pipeline, official wrapper, bundle (2026-12-20)

Done on the laptop with CPU torch. No training, no calibration, no full-data evaluation, no clone of the official repo.

Before the phase:
- A finished run with `--resume auto` prints `already finished: <run_dir>` and returns 0.
- CUDA train and dev loaders use `pin_memory`, `persistent_workers` when `num_workers > 0`, and `non_blocking=True`.

Phase D:
- `pipeline.py` stages env through e0. analysis, export, terrain, web_assets, package are listed as not available and skipped.
- `evaluate.py` loads `--run` from `last.pt` and `--official` through the wrapper. Region LoS stays `PhysicsFeatures` (T=720).
- `models/official.py` and `run_official.py` call the official repo. They do not copy its source. Names match commit fa3ef9b (see DECISIONS.md).
- `scripts/make_bundle.py` and `notebooks/colab_pipeline.ipynb`.

Checked here: ruff clean, `pytest -q` — 77 passed, 1 skipped (RadioWNet load; the official clone is not on this machine).

Not run here: `raynet.train` on LunarRM, `raynet.calibrate`, full `raynet.evaluate`, the e0 clone, `make_bundle` on the real tree (the unit test built a temp zip).

## Phase E and phase F — analysis and ONNX (2026-12-20)

Done on the laptop with CPU torch. No training and no full-data evaluation.

Before the phases:
- Colab `DATA_ZIP` points at `MyDrive/raynet/data/LunarRM.zip`.
- The smoke stage deletes a half-written `smoke_run` before it trains.
- A finished official firstU (epoch 11, or a secondU checkpoint) and a finished secondU (epoch 3) are not started again.
- `run_official` stubs torchvision before it loads the official trainer.
- The bundle skips `*.egg-info`. `prepare_data` deletes the local copy of the zip, not the Drive file.

Phase E: `results_table.py`, `hypotheses.py`, `figures.py`, `timing.py`. The pipeline `analysis` stage writes `work/results/results.md`, `hypotheses.md`, `figures/`, and `timing.json`. A missing run is TBD.

Phase F: `engine.py`, `export_onnx.py`. The pipeline `export` stage writes `work/models/raynet_58.onnx`, `raynet_415.onnx`, and `model_card.json` from the two E4 checkpoints. The parity test exports a random width-8 E4 and the prior on CPU.

Checked here: ruff clean, `pytest -q` — 91 passed, 1 skipped (RadioWNet load; the official clone is not on this machine).

Not run here: training, calibration, full evaluation, export of the real E4 checkpoints.

## Phase G — terrain, planner, package (2026-12-20)

Done on the laptop with CPU torch. No training and no full-data evaluation.

Before the phase:
- ONNX grids are computed inside `forward` when `export_mode` is on, and export uses `optimize=False`. Size limits are 12 MB for `raynet_*.onnx` and 1 MB for `prior_*.onnx`.
- H3 reads `onnx_cpu_s`. The export stage fills that field and rewrites the hypothesis report.

Phase G: `terrain.py`, `planner.py`, `links.py`, `decision_eval.py`, `demos.py`, `web_assets.py`, `package.py`, golden cases, and the demo scripts. Pipeline stages `decision`, `terrain`, `web_assets`, and `package` are real. A missing terrain folder is SKIP. The results zip does not contain `last.pt`.

Checked here: ruff clean, `pytest -q` — 108 passed, 1 skipped (RadioWNet load; the official clone is not on this machine).

Not run here: training, calibration, full evaluation, LOLA download, terrain gap on the real DEM, decision eval on LunarRM.

## True TX, RayNet-X and the website (2026-12-27)

- All runs of the true-TX plan are finished: E3T, E4T and E4X, both bands, seed 0. H6, H7 and H8 passed on val.
- `export_onnx --tx-height` exports models whose TX input is (row, col, z).
- `web/`: RayNet Planner, first version. Coverage, comparison with ray tracing, best position.
  On 36 val maps per band the RMSE in the browser equals `val_per_map.csv` within 0.014 dB.

Not done: relay planning and real lunar terrain on the website, a second seed.

## Moon globe website (2026-12-28)

- The start page is now a 3D Moon (three.js, NASA Moon Trek pictures). Any place can be opened as a 1 km 3D terrain with the predicted signal on it.
- Real LOLA 5 m terrain at Connecting ridge and Shackleton rim. Elsewhere: real 118 m heights plus simulated detail.
- The simulated detail matches the median roughness of 400 training terrains within -30 % / +35 % at 1 to 64 m (`web/tests/ground.test.ts`).
- `check.html`: RayNet and ray tracing on one 3D terrain, with a line to slide between them. `how.html`: the method step by step, computed live.
- The surface panel shows a real NASA photo of the place with the 1 km scene marked on it.

Not done: relay planning, a second seed.
