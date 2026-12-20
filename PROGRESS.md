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
