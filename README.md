# RayNet

RayNet predicts a lunar pathloss map from a height map and a transmitter position.
It adds a small learned correction on top of a physics prior.

The build specification is [BUILD_PLAN.md](BUILD_PLAN.md).
How to run the project is in that file, section 14.

## Install

Python 3.11. From this folder:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[dev,export]"
```

## Results

RMSE on the 2,330 validation maps (680 terrains that are not in training), with the true
transmitter height and position. One seed per model.

| Model | Parameters | 5.8 GHz | 415 MHz |
|---|---|---|---|
| Physics prior (E1b) | 0 | 4.55 dB | 4.53 dB |
| U-Net on the prior (E3) | 2.33 M | 3.07 dB | 3.25 dB |
| **RayNet (E4)** | 2.37 M | 2.84 dB | 2.76 dB |
| **RayNet-X** | 9.42 M | 2.68 dB | 2.53 dB |

These are validation numbers. They cannot be compared directly with the hidden-test numbers of the
challenge organizers. The first round used the nominal 3 m transmitter height and stopped near 5 dB.
Targets, verdicts and failed hypotheses are in [DECISIONS.md](DECISIONS.md).

## Website

[**RayNet Planner**](https://usarrahim.github.io/raynet-lunar/): pick any place on a 3D Moon, put up
a transmitter, and see where its signal reaches. The small RayNet runs in the browser with
onnxruntime-web. `check.html` compares it with ray tracing on validation terrains, and `how.html`
explains the method step by step.

Two kinds of ground, always labelled on the page:

- **Measured terrain**: two south-pole regions from LOLA 5 m maps (Barker et al. 2021), interpolated to 1 m.
- **Simulated detail**: everywhere else. The large shape is the LOLA global map (118 m per pixel).
  Smaller hills and craters are simulated, with the roughness of the training terrains
  (`web/tests/ground.test.ts`). There is no ray tracing at these places, so the error there is not known.

```powershell
cd web
npm ci
npm run dev
```

`scripts/make_site_data.py` writes the terrains, models and numbers of the site. `scripts/make_moon_data.py`
writes the Moon picture and the measured regions. Sharper pictures and the global heights load live from
NASA Moon Trek and USGS. The published copy
is the output of `npm run build` in the `gh-pages` branch.

## Data and licence

Data: First Lunar Pathloss Radio Map Prediction Challenge dataset (Pearson, Torrado, Yapar,
Smith), from RadioLunaDiff (Torrado et al., ICASSP 2026), CC BY 4.0.

Code: MIT. See [LICENSE](LICENSE).
