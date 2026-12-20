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

<!-- results:start -->
TBD
<!-- results:end -->

## Data and licence

Data: First Lunar Pathloss Radio Map Prediction Challenge dataset (Pearson, Torrado, Yapar,
Smith), from RadioLunaDiff (Torrado et al., ICASSP 2026), CC BY 4.0.

Code: MIT. See [LICENSE](LICENSE).
