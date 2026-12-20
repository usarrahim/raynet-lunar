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
| model | band | val RMSE | NLOS-core RMSE | border RMSE | LoS-core RMSE | coverage acc @120 dB | params |
|---|---|---|---|---|---|---|---|
| E1 | 58 | 14.491 | 32.851 | 25.648 | 5.036 | 0.829 | 0 |
| E1 | 415 | 8.143 | 12.805 | 14.189 | 3.908 | 0.999 | 0 |
| E1b | 58 | 6.982 | 8.903 | 14.950 | 4.846 | 0.967 | 0 |
| E1b | 415 | 6.044 | 7.880 | 11.578 | 3.904 | 0.999 | 0 |
| E0 | 58 | TBD | TBD | TBD | TBD | TBD | TBD |
| E3 | 58 | 6.982 | 8.903 | 14.949 | 4.846 | 0.967 | 2329225 |
| E4 | 58 | 6.982 | 8.903 | 14.949 | 4.846 | 0.967 | 2367913 |
| E5a | 58 | TBD | TBD | TBD | TBD | TBD | TBD |
| E4 | 415 | 6.043 | 7.879 | 11.577 | 3.904 | 0.999 | 2367913 |
<!-- results:end -->

## Data and licence

Data: First Lunar Pathloss Radio Map Prediction Challenge dataset (Pearson, Torrado, Yapar,
Smith), from RadioLunaDiff (Torrado et al., ICASSP 2026), CC BY 4.0.

Code: MIT. See [LICENSE](LICENSE).
