# Terrain gap: real lunar DEMs vs training terrains (P5.2)

Made by `python -m raynet.terrain_gap`. Windows are 256 m x 256 m at 1 m/px.
Real DEMs are 5 m/px and resampled to 1 m/px (bilinear), so they are smoother
than the 1 m training terrains by construction.

| group | windows | slope_p50_deg | slope_p90_deg | slope_p99_deg | rough_p50_m | rough_p90_m | rough_p99_m | relief_p50_m | relief_p90_m | relief_p99_m |
|---|---|---|---|---|---|---|---|---|---|---|
| train (synthetic) | 200 | 7.46 | 20.76 | 32.25 | 0.03 | 0.07 | 0.17 | 32.69 | 108.92 | 178.51 |
| Site01 | 200 | 11.96 | 21.48 | 27.44 | 0.01 | 0.07 | 0.25 | 64.67 | 121.13 | 147.82 |
| Site04 | 200 | 20.39 | 33.29 | 37.99 | 0.01 | 0.09 | 0.40 | 123.06 | 209.01 | 225.79 |

Training height range (metadata.json): 0 to 496 m.

- train (synthetic): 0.0% of windows have relief above 496 m
- Site01: 0.0% of windows have relief above 496 m
- Site04: 0.0% of windows have relief above 496 m

![terrain gap](figures/terrain_gap.png)
