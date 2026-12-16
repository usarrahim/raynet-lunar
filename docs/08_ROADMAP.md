# 08 · Roadmap (do the tasks in this order)

Rules: one task at a time; tick `[x]` when the acceptance check passes; write the result in
`PROGRESS.md`. Tasks marked **[GPU]** use GPU hours: ask the owner first. Tasks marked
**[Owner]** need the owner to do something by hand (Claude Code explains the steps).
"Learn" lists what the owner should be able to explain afterwards.

Plan: about 8 weeks from 3 Nov 2026. Optional challenge deadline in December (check the
official Timeline page).

## Phase 0: Setup (week 1)
- [x] **P0.1 Repo skeleton.** `pyproject.toml` (package `raynet`, src layout, extra `dev` =
  pytest + ruff), `src/raynet/__init__.py`, `tests/test_smoke.py`, folders `configs/ scripts/
  notebooks/ splits/ results/`, `LICENSE` (MIT, Abdurrahim Yılmaz, 2026), `git init`, first commit.
  *Accept:* `pip install -e ".[dev]"` and `pytest -q` pass on Windows.
  *Learn:* what a package is, why tests.
- [x] **P0.2 GitHub [Owner].** Owner makes an empty PUBLIC repo `raynet-lunar`; Claude Code adds the
  remote and pushes. *Accept:* files visible on GitHub.
- [x] **P0.3 Local data [Owner].** Owner downloads the val files and `metadata.json` from the
  Kaggle Data tab into `data/LunarRM/` (list in `docs/01_DATA.md`). Claude Code writes
  `src/raynet/check_data.py` (checks 1-7 in 01_DATA.md; skip checks whose files are missing).
  *Accept:* clean report and `results/figures/p0_samples.png`.
  *Learn:* the file format, masks, why memory maps.
- [ ] **P0.4 Colab runner [Owner].** `notebooks/colab_runner.ipynb` (docs/06_COMPUTE.md). Owner
  adds the Kaggle token to Colab Secrets, puts the data zip on Drive once, and runs `check_data`
  on Colab. *Accept:* 25,720 / 2,330 maps per band and valid fractions as in 01_DATA.md
  (already true on the laptop, see P0.3).

## Phase 1: Data, metrics, physics, first look at errors (weeks 1-2)
- [x] **P1.1 Loader + dev split.** `src/raynet/data.py`, `scripts/make_dev_split.py` →
  `splits/dev_terrains.txt` (5% of training terrains, seed 0; the full data is on the laptop, so the script runs
  there; commit the txt file).
  *Tests:* item shapes; augmentation keeps `height[tx]` unchanged; dev terrains do not appear in train.
  *Learn:* data leakage and why we split by terrain.
- [x] **P1.2 Metrics.** `src/raynet/metrics.py`: pooled masked RMSE, per-map RMSE, region masks,
  coverage accuracy. *Tests:* tiny hand-made arrays with known answers.
  *Learn:* pooled vs per-map RMSE; why masked.
- [x] **P1.3 Physics module.** `src/raynet/physics.py` from `docs/reference/physics_prototype.py`
  + all tests of docs/02_PHYSICS.md §9. *Accept:* all tests pass on CPU.
  *Learn:* FSPL, knife-edge, polar grid, horizon scan, why not `torch.cummax` in export.
- [x] **P1.4 Evaluation script.** `src/raynet/evaluate.py` (+ `PriorModel` for E1). Writes
  `val_per_map.csv` and `val_summary.json` (docs/05_EVALUATION.md). *Accept:* runs locally on the
  val files with E1.
- [x] **P1.5 E1 and E1b [laptop or Colab].** Evaluate the prior on dev and val
  for both bands; fit E1b on dev → `results/e1b_coeffs.json`.
  *Accept:* results table rows E1, E1b filled. *Learn:* why physics alone is weak in shadow here
  (diffraction is off in the data).
- [x] **P1.6 Quick baseline + error map [GPU, about 2 h].** Official RadioUNet, 5.8 GHz, short
  run (10 epochs stage 1 only). Evaluate on dev with our regions.
  *Accept:* `results/p1_error_regions.md` with SSE share and RMSE per region and per distance bin.
  - **Gate G1:** if nlos_core + border hold less than 40% of the squared error, stop and discuss
    the method focus with the owner (this is the HW1 "weakest assumption" check).

## Phase 2: Physics inputs and residual (weeks 3-4)
- [x] **P2.1 Model wrapper + SmallUNet.** Input channels (02_PHYSICS.md §8), `SmallUNet`,
  wrapper that returns dB. *Tests:* shapes; with a zero-init head the residual model outputs
  exactly the prior.
- [x] **P2.2 Training loop + budget [GPU, about 1 h].** `src/raynet/train.py`: YAML config, AMP,
  masked loss, cosine LR, checkpoint + resume, `metrics.csv`, `summary.json`, flags
  `--epochs --limit-batches --seed --resume --out --run-name`. CPU smoke test first. Then on
  Colab measure samples/s for w = 24 and w = 32; choose w and N so that one 5.8 GHz run takes
  about 1.5 h; write `configs/base.yaml`. *Learn:* AMP, cosine LR, checkpoints.
- [ ] **P2.3 E0 full budget [GPU].** 5.8 GHz, then 415 MHz.
- [ ] **P2.4 E2 [GPU].** 5.8 GHz, seed 0.
- [x] **P2.5 E3 [GPU].** 5.8 GHz, seed 0. Update the results table and region bar chart.
  *Learn:* residual learning; what changed between E0, E2 and E3 and why.
- [ ] **P2.6 (optional) Website W0.** Export the E1b prior to ONNX, build the site skeleton from
  `web/prototype/`, deploy (docs/07_WEBSITE.md).

## Phase 3: RayNet (weeks 5-6)
- [x] **P3.1 RayNet module.** `src/raynet/models/raynet.py` (docs/03_MODEL.md E4).
  *Tests:* shapes; Cartesian → polar → Cartesian round trip of a smooth image has small error;
  `export_mode` on/off gives the same output; every parameter gets a gradient; full ONNX export
  + parity ≤ 0.01 dB. *Learn:* polar transform, circular padding, the learned scan.
- [ ] **P3.2 E4 seed 0 [GPU].** 5.8 GHz. Compare with E3 seed 0.
  (2026-11-15: 15 of 16 epochs done on Drive; resume for the last epoch, then evaluate.)
  - **Gate G2:** if E4 is more than 0.3 dB worse than E3, debug before spending more GPU hours.
- [ ] **P3.3 Seeds 1 and 2 for E3 and E4 [GPU].** 5.8 GHz.
- [ ] **P3.4 E5a [GPU].** 5.8 GHz. (E5b dropped on 2026-11-14: E3 is already within 1.7% of
  the E4 parameter count, so E3 is the parameter-matched control.)
- [ ] **P3.5 415 MHz: E3 and E4 [GPU].** Seed 0 (more seeds if budget allows). E5c optional.
- [ ] **P3.6 E6 test-time augmentation.** Best model, both bands.
  - **Gate G3:** if more than 75% of the GPU budget is used before Phase 4, drop E5c and extra seeds.
- [ ] **P3.7 Reflection-aware features (E7) [GPU].** Added 2026-11-14 (owner approved).
  Diffraction is off in the data, so power in shadow comes from reflections: a shadow pixel can
  only get signal from a surface that the TX sees and that also sees the pixel ("two-hop
  visibility"). Design the feature(s) from the error analysis of E3 (which regions keep the
  error), write the design in docs/03_MODEL.md first, then train E7 = E3 or E4 + these features
  (same budget). *Accept:* region table E3 vs E7 on dev, then val.

## Phase 4: Analysis, website, report (weeks 7-8)
- [ ] **P4.1 Hypothesis tests.** H1, H2, H3 (docs/05_EVALUATION.md §3) → `results/hypotheses.md`.
- [ ] **P4.2 Figures.** All figures of docs/05_EVALUATION.md §6.
- [ ] **P4.3 Speed.** GPU, CPU and browser timings.
- [ ] **P4.4 Export.** Best model to ONNX (contract in docs/07_WEBSITE.md) + `model_card.json`
  + parity test.
- [ ] **P4.5 Website W1.** Moved to Phase 6 (W6.1-W6.6) on 2026-12-15.
- [ ] **P4.5b Real lunar terrain in the demo.** Moved to P5.2 and W6.5 on 2026-12-15.
- [ ] **P4.6 README.** Results table, demo link, how to reproduce, licences, AI-use statement.
- [ ] **P4.7 Report and slides.** docs/09_REPORT_GUIDE.md.
- [ ] **P4.8 (optional) Challenge submission [Owner].** Test inputs and deadline: see the official
  Timeline page (December). Final format: one `.npy` per test sample per band
  (`pl415_<sample_id>.npy`, `pl58_<sample_id>.npy`) + trained model + inference code; check with
  the official `score_submission.py --validate-only`. Under 500 ms per map.

## Phase 5: Product engine (added 2026-12-15, see docs/10_PRODUCT_PLAN.md)
Colab GPU runs of Phases 2-3 can run at the same time as these tasks.
- [x] **P5.0 CI and code-quality base.** `.github/workflows/ci.yml`: ruff + pytest on CPU
  (CPU PyTorch, no dataset; data tests skip). *Accept:* green CI run on GitHub.
- [x] **P5.1 Engine.** `src/raynet/engine.py`: `Predictor` interface, `PriorPredictor`,
  `TorchPredictor` (from a run's `last.pt`), `OnnxPredictor`; batched `predict`.
  *Accept:* the three give the same map for the same model (prior: Torch vs ONNX ≤ 0.01 dB);
  tests on fake terrain. *Learn:* why one interface makes the planner independent of the model.
- [x] **P5.2 Real terrain.** Add `tifffile` (owner approved). `scripts/fetch_terrain.py`
  (fixed URLs, sizes and sha256 in `data/terrain/manifest.json`), `src/raynet/terrain.py`
  (read GeoTIFF, resample to 1 m/px, `Region`, centred 256×256 window with edge padding,
  slope/roughness statistics). Regions: LOLA 5 m/px south pole sites + one LROC NAC 2 m/px
  Apollo DTM crop (2026-12-15: LOLA Site01 and Site04 done; the NAC DTMs are 700-900 MB,
  so the Apollo crop moves to W6.5 and needs the owner's OK for the download size). *Accept:* `results/terrain_gap.md` (real vs training terrain statistics);
  tests with a small synthetic GeoTIFF. *Learn:* resampling, why real terrain is out of
  distribution.
- [x] **P5.3 Planner core.** `src/raynet/planner.py`: `LinkBudget`, coverage map and %,
  site search (prior screen → model rerank of top K), greedy N-TX. Golden cases in
  `tests/golden/planner_*.json`. *Accept:* tests (greedy on a hand-made case gives the known
  answer; screen + rerank equals full search when K = all). *Learn:* submodular greedy and the
  (1 − 1/e) bound.
- [ ] **P5.4 Decision quality.** `src/raynet/decision_eval.py`: on 51-TX terrains, regret of the
  picked site for E1b, E3, E4 (dev first, val for the report). *Accept:* `results/decision_dev.md`,
  later `results/decision_val.md`. *Learn:* why a lower RMSE does not always mean better decisions.
  (2026-12-16: module + dev run with E1b and two baselines done; E3/E4 rows and val TBD.)
- [x] **P5.5 Relays and route.** Relay graph (fewest hops, then largest minimum margin) and
  route profile (signal along a polyline, outage segments). *Accept:* tests on hand-made
  terrains (a wall needs one relay; a flat plane needs none).
- [ ] **P5.6 Export for the website.** Best model per band to ONNX (one file each), model card
  from `val_summary.json`, golden cases copied to `web/tests/fixtures/`. (Replaces P4.4.)

## Phase 6: Website (added 2026-12-15, see docs/07_WEBSITE.md and docs/10_PRODUCT_PLAN.md)
- [ ] **W6.1 Skeleton.** Vite + TypeScript, ONNX model in a Web Worker, region loading, canvas
  with hillshade. Playwright smoke test. Deploy to GitHub Pages.
- [ ] **W6.2 T1 Coverage.** Click → coverage map, link budget panel, stats card, neural/prior zones.
- [ ] **W6.3 T2 Best site.** Draw an area, choose N, progress bar, ranked sites on the map.
- [ ] **W6.4 T3 Relays and T4 route.** Pick A and B, show the relay chain; draw a route, show the
  signal profile.
- [ ] **W6.5 Real regions.** South pole and Apollo regions (P5.2), terrain-gap warning,
  attribution and citations on the page.
- [ ] **W6.6 Story and polish.** How it works, results (from files), limits, about; phone layout;
  parity test with the golden cases. *Accept:* all web tests pass, Lighthouse check, owner review.
