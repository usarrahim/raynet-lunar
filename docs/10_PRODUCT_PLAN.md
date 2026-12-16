# 10 · Product plan: RayNet Planner (added 2026-12-15)

The owner decided on 2026-12-15 to turn the project into a real, usable tool.
The science part (E0-E7, hypotheses H1-H3) stays as planned. The product is built on top of it.

## 1. The problem we solve
A pathloss map answers: "If the transmitter (TX) is here, what is the signal everywhere?"
A mission planner asks a different question: **"Where should I put the transmitter?"**

To answer it, a planner must try many TX positions. Ray tracing is too slow for this loop.
Our model is fast, so it can try thousands of positions. **The model is the engine. The planner
is the product.**

Who would use it: lunar mission planners, students and researchers who study lunar surface
networks (LunaNet, Artemis surface operations, lander and rover teams).

## 2. What the product does
| Tool | User gives | User gets |
|---|---|---|
| **T1 Coverage** | region, TX point, band, link budget | coverage map (RSS dBm or PL dB), covered area %, shadow outline |
| **T2 Best site** | region, area of interest, band, link budget, number of TX (N) | the N best TX sites, their joint coverage map, coverage % per site |
| **T3 Link and relays** | two points A and B (for example base and crater floor) | "direct link works" or the shortest relay chain, with the margin of each hop |
| **T4 Rover route** (stretch) | a TX and a polyline route | signal along the route, outage segments in metres |

Every result shows how much to trust it (see §6) and says clearly: this is a planning aid,
not a replacement for ray tracing and measurements.

### Link budget (the same in Python and in the website)
- TX power `P_tx` (dBm, default 20 dBm, the dataset value), RX sensitivity `S` (dBm, default
  −100 dBm, as in docs/07_WEBSITE.md), optional extra margin `M` (dB).
- RSS_dBm = P_tx − PL_dB. A pixel is **covered** if RSS_dBm ≥ S + M.
- With the dataset defaults this is the same rule as RSS_dBm = 20 − PL_dB in CLAUDE.md.

## 3. Inputs and outputs of the engine
| | Name | Shape / unit |
|---|---|---|
| in | height window | 256×256, metres, 1 m per pixel |
| in | TX position | (row, col) in the window, pixel centres are integers |
| in | band | "415" or "58" |
| out | pathloss | 256×256, dB (positive) |
| out | line of sight | 256×256, 0/1 (geometric, from the physics module) |

The model was trained on 256 m × 256 m tiles at 1 m per pixel. This is a hard limit (§5).
In code (`raynet.engine`, P5.1): `predictor.predict(height, tx) -> Prediction(pl_db, los)`.
Backends: `prior_predictor(band)` (E1b), `run_predictor(runs/<name>)` (trained `last.pt`),
`OnnxPredictor(file)` (the website file). Heights can have any offset; the engine removes the
window minimum. Bad shapes, NaN heights and a TX outside the window raise `ValueError`.

## 4. Architecture
```
src/raynet/
  engine.py    Predictor interface + PriorPredictor (E1b), TorchPredictor (last.pt),
               OnnxPredictor (the same file the website uses). Batched calls.
  terrain.py   Region = large height grid at 1 m/px. Read GeoTIFF, resample, crop a
               256×256 window around a TX (shifted inside at the region edge), terrain statistics.
  planner.py   Link budget, coverage, site search (screen + rerank), greedy N-TX,
               relay graph, route profile. Pure numpy on top of a Predictor.
scripts/
  fetch_terrain.py   download the public DEMs (fixed URLs, size and sha256 written to a manifest)
  make_regions.py    DEM → 1 m/px region files for the website
web/                 Vite + TypeScript site. The planner logic is ported from planner.py.
```
- **One engine interface.** Every tool calls `Predictor.predict(height, tx, band)`. We can swap
  the prior, the PyTorch model or the ONNX model without changing the planner.
- **One planner, two languages.** The planner runs in Python (tested, used for the evaluation)
  and in TypeScript (website). To keep them equal, `planner.py` writes **golden test cases**
  (JSON input → expected output). The Python tests and the website tests both check them.

### Site search (T2)
1. Candidate TX sites on a grid inside the area of interest (stride in metres, user setting).
2. **Screen** all candidates with the physics prior (cheap).
3. **Rerank** the top K candidates with the neural model.
4. For N > 1 transmitters: **greedy max coverage**. Add the site that covers the most new
   pixels, then repeat. Coverage is a submodular function, so greedy is within (1 − 1/e) of the
   best possible set. This is a known result (Nemhauser et al., 1978) that we can explain in
   class.

### Relays (T3)
- Graph: nodes = candidate sites + A + B. Edge i → j if the predicted RSS at j from a TX at i
  is above the threshold.
- Answer = the path with the fewest hops. Ties are broken by the largest minimum margin.
- The model predicts TX 3 m → RX 1 m. A relay hop is TX 3 m → RX 1 m too, so it is
  conservative (a real relay antenna would be higher). We say this in the UI.

- **First real example (P5.5, `results/p55_site04_relay.json` and `.png`):** on a 2 km
  crop of Site04 (prior only), the base on the highest inner point reaches 14.9% of the crop;
  the lowest point (1.9 km away, in the crater-side low ground) needs 2 relays, with hop
  margins 15.7 / 12.2 / 10.3 dB (256 candidates, 45.7 s on the laptop GPU).
- Code: `src/raynet/links.py` (`plan_relays`, `best_path`, `link_margins`, `route_profile`).

## 5. The 256 m limit and how we handle it
- The network sees one 256×256 window. The engine centres the window on the TX, so the network
  covers about ±128 m around each TX.
- Outside this window only the physics prior (E1b) is used. The prior works on any grid size,
  but its error is larger (val numbers in the results table).
- The map shows the two zones clearly ("neural" inside, "physics only" outside).
- The region size in the website is limited so the result stays honest.
- **Why the far field is needed (P5.3, measured):** with the default link budget
  (20 dBm, −100 dBm, max PL 120 dB) almost the whole 256 m window is covered: on a 1 km
  Site01 crop each of the 3 chosen sites covered 65,483 / 65,202 / 65,138 of the 65,536 window
  pixels (first run of `scripts/plan_demo.py`, window-only, not kept). So with the network
  window alone the answer is set by the window edge, not by the terrain. The planner therefore
  judges every site on a big prior window (`HybridPredictor` = network inside 256 m + E1b
  prior outside; `prior_predictor(size=...)`).
- The big window must cover the whole area of interest: with a 1024 m window on a 2 km region
  the coverage still had straight window edges. With a region-sized window (2048 m) the plan
  follows the terrain (`results/p53_site01_demo.json` and `.png`: 3 sites, 98.1% of a 2 km
  Site01 crop with the prior, 256 candidates in 54.5 s on the laptop GPU).
- Browser cost: a 2048 m prior window is 64 times the pixels of a 256 window. W6.3 must use
  fewer candidates or a coarser far-field grid (needs a pixel-size option in the physics
  module; decide in W6.3).
- Later (only if the owner approves GPU and a new dependency): make our own ray-traced labels
  on larger real terrain and retrain. Not part of the current plan.

## 6. Real lunar terrain
Approved by the owner on 2026-12-15 (new dependency `tifffile`, downloads of public data).
- **LOLA 5 m/px south pole sites** (NASA PGDA, Barker et al. 2021): Artemis-related sites such
  as the Shackleton rim and the connecting ridge. GeoTIFF, south polar stereographic, metres.
- **LROC NAC DTMs at 2 m/px** (Apollo landing sites). The DTM files are large, so we choose one
  or two and crop them.
- Both are resampled to 1 m/px. This makes the terrain smoother than the training terrains,
  which have small craters at 1 m. So real terrain is **out of the training distribution**.
- We measure the gap: slope and roughness histograms of real regions vs training terrains
  → `results/terrain_gap.md`. The UI shows a warning where the region is far from training
  data.
- There are no ray-traced labels on real terrain. We do not report an error there. We show
  planning examples only.
- **Measured gap (P5.2, `results/terrain_gap.md`, 200 windows per group, seed 0):** real
  windows are much steeper than training windows. Median slope: training 7.46°, Site01 11.96°,
  Site04 (Shackleton rim) 20.39°; Site04 has a large peak near 30-35° (the crater wall).
  Median relief in a 256 m window: training 32.69 m, Site01 64.67 m, Site04 123.06 m; the
  Site04 90th percentile (209.01 m) is above the training 99th percentile (178.51 m). No window
  is above the 496 m normalization range. Consequence: the network is used out of distribution
  on steep sites; the UI must show a per-window warning (W6.5), and gentle areas (like Site01)
  are the better demo examples.
- The model window never contains made-up terrain: near the region edge the window is shifted
  inside the region instead of padded (`raynet.terrain.model_window`).

## 7. How we evaluate the product (not only the model)
1. **Model accuracy:** masked RMSE by region (already in place, docs/05_EVALUATION.md).
2. **Decision quality (new):** many val terrains have 51 transmitters with ray-traced ground
   truth. On each of these terrains:
   - every predictor (E1b, E3, E4, ...) picks the best TX among the 51 by predicted coverage,
   - we read the TRUE coverage of the picked TX from the ground truth,
   - **regret** = best true coverage − true coverage of the picked TX (in % of area).
   This measures what the user cares about: "Does the tool pick a good site?"
   It uses the val split only for the final report; the method is built and tuned on dev.
   - **First result (P5.4, dev, 20 terrains, `results/decision_dev.md`):** the E1b prior
     already picks well: mean regret 1.18 pp at PL ≤ 90 dB (best site picked on 65% of the
     terrains) and 0.16-0.35 pp at 100-120 dB; its top 3 contain the true best site on 20/20
     terrains at 90-110 dB and 19/20 at 120 dB (recall@3 0.95). This supports "screen with
     the prior, rerank the top K". The rule "TX on the highest ground" is worse than a random
     site (40.09 vs 28.09 pp at 90 dB): on a 256 m tile a central site matters more than a
     high one. E3/E4 rows: TBD (their checkpoints are on Drive; run on Colab).
3. **Speed:** time to search K candidates with the prior, with the network (GPU, CPU, browser),
   compared with the ray tracer time reported for the dataset (TBD, from the dataset paper).

## 8. Code quality rules (in addition to CLAUDE.md)
- GitHub Actions CI on every push: `ruff check` and `pytest -q` on CPU without the dataset
  (tests that need the data are skipped there).
- Every public function: type hints and a one-line docstring. Every module: a test file.
- No magic numbers in code: defaults live in one place (`planner.py` `LinkBudget`).
- Golden cases shared by Python and TypeScript (§4).
- The website has a Playwright smoke test and a parity test (docs/07_WEBSITE.md).

## 9. Order of work
Details and acceptance checks are in docs/08_ROADMAP.md (Phase 5 and Phase 6).
1. Finish the science runs on Colab (full plan, owner approved on 2026-12-15).
   GPU runs and product coding can go in parallel: Colab trains while we code.
2. Phase 5: engine → real terrain → planner → decision-quality evaluation → relays/route.
3. Phase 6: website (planner UI on real terrain) → deploy.
4. Analysis, report, slides (Phase 4 tasks).

## 10. Risks
| Risk | What we do |
|---|---|
| Real terrain differs from training terrain | measure the gap (§6), warn in the UI, no error claims there |
| 256 m window is small for real planning | centred window + prior outside, show the zones (§5) |
| Browser too slow for site search | prior screening, rerank only top K, Web Worker, cache |
| Python and TypeScript planners drift apart | golden cases in both test suites |
| Colab disconnects | `--resume auto`, everything on Drive (already in place) |
