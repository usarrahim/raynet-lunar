# Decision quality on dev (58): picking 1 of 51 TX sites (P5.4)

Made by `python -m raynet.decision_eval`. Regret = best true coverage minus true
coverage of the picked site, in percentage points of the 256 x 256 tile
(unresolved ray-tracer pixels count as not covered). CI = 95% bootstrap over
terrains. Commit `1ded495`.

## Threshold PL <= 90 dB (mean best true coverage 75.4%)

| selector | terrains | mean regret (pp) | 95% CI | median | best pick | recall@1 | recall@3 | recall@5 | recall@10 |
|---|---|---|---|---|---|---|---|---|---|
| random (expected) | 20 | 28.09 | [25.83, 30.45] | 27.27 | 0.00 | 0.02 | 0.06 | 0.10 | 0.20 |
| highest ground | 20 | 40.09 | [36.64, 43.61] | 38.55 | 0.00 | 0.00 | 0.00 | 0.00 | 0.10 |
| E1b prior | 20 | 1.18 | [0.32, 2.24] | 0.00 | 0.65 | 0.65 | 1.00 | 1.00 | 1.00 |

## Threshold PL <= 100 dB (mean best true coverage 93.5%)

| selector | terrains | mean regret (pp) | 95% CI | median | best pick | recall@1 | recall@3 | recall@5 | recall@10 |
|---|---|---|---|---|---|---|---|---|---|
| random (expected) | 20 | 19.33 | [15.99, 22.71] | 19.29 | 0.00 | 0.02 | 0.06 | 0.10 | 0.20 |
| highest ground | 20 | 18.27 | [13.76, 22.97] | 16.80 | 0.00 | 0.00 | 0.05 | 0.05 | 0.25 |
| E1b prior | 20 | 0.16 | [0.00, 0.44] | 0.00 | 0.85 | 0.85 | 1.00 | 1.00 | 1.00 |

## Threshold PL <= 110 dB (mean best true coverage 94.5%)

| selector | terrains | mean regret (pp) | 95% CI | median | best pick | recall@1 | recall@3 | recall@5 | recall@10 |
|---|---|---|---|---|---|---|---|---|---|
| random (expected) | 20 | 18.93 | [15.57, 22.38] | 18.99 | 0.00 | 0.02 | 0.06 | 0.10 | 0.20 |
| highest ground | 20 | 17.37 | [12.80, 22.07] | 15.63 | 0.00 | 0.00 | 0.05 | 0.05 | 0.25 |
| E1b prior | 20 | 0.25 | [0.01, 0.57] | 0.00 | 0.80 | 0.80 | 1.00 | 1.00 | 1.00 |

## Threshold PL <= 120 dB (mean best true coverage 95.8%)

| selector | terrains | mean regret (pp) | 95% CI | median | best pick | recall@1 | recall@3 | recall@5 | recall@10 |
|---|---|---|---|---|---|---|---|---|---|
| random (expected) | 20 | 18.78 | [15.19, 22.47] | 18.52 | 0.00 | 0.02 | 0.06 | 0.10 | 0.20 |
| highest ground | 20 | 17.22 | [12.38, 22.18] | 15.63 | 0.00 | 0.00 | 0.05 | 0.05 | 0.25 |
| E1b prior | 20 | 0.35 | [0.01, 0.73] | 0.00 | 0.80 | 0.80 | 0.95 | 1.00 | 1.00 |
