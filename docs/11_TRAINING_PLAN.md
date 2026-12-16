# 11 · Training plan v2 (owner decision 2026-12-16)

The owner restarted the training from zero: keep the dataset and the tested code, forget all
earlier training results (E3_58_s0, E4_58_s0, P1.6 in `MyDrive/raynet/runs/` and
`official_runs/`). Nothing is deleted; the new runs go to a NEW folder,
`MyDrive/raynet/runs_v2/`, so `--resume auto` can never pick up an old checkpoint.

Goal: the smallest set of runs that answers the course questions and gives the product its
models. Same budget for every model (`configs/base.yaml`: 16 epochs, batch 16, AdamW,
warm-up + cosine, AMP, augmentation). One seed (seed 0); this is a stated limitation.

## The runs (in this order)
| # | Run | Model | Band | Why |
|---|---|---|---|---|
| 1 | `E4_58_s0` | RayNet (E1b prior + polar ray branch + U-Net) | 5.8 GHz | main model (H1) |
| 2 | `E3_58_s0` | E1b prior + U-Net, no ray branch | 5.8 GHz | control for H1 |
| 3 | `E5a_58_s0` | E4 with the ray scan replaced by identity | 5.8 GHz | does the scan help? (H2) |
| 4 | `E4_415_s0` | RayNet | 415 MHz | second band for the product |
| 5 | `E0_58_s0` | official RadioUNet (12 + 4 epochs, `_last.pt`) | 5.8 GHz | reference baseline |
Every run: train → evaluate the LAST checkpoint on dev and on val (`dev_summary.json`,
`val_summary.json` in the run folder). E1 / E1b need no training: evaluated on the laptop.

## How it runs
- `scripts/colab_queue.sh` on a Colab T4 runtime: setup (code, data, official repo), a short
  smoke test, then the 5 runs one after another. A finished run (its `val_summary.json`
  exists) is skipped, so after a disconnect we start the same script again and it continues.
- Progress: `/content/queue.log` on Colab and `MyDrive/raynet/runs_v2/queue_status.txt` on
  Drive (readable even when Colab is gone).
- Time per epoch on a T4 (measured in November with the same code): E3 about 5.8 min,
  E4 about 12.5 min. So E3 ≈ 1.6 h, E4 / E5a ≈ 3.3 h each, E0 TBD.

## After training (laptop, no GPU)
1. Copy the summaries from Drive into `results/runs_v2/`, make the results table and the
   region report (E3 vs E4 vs E5a vs E0).
2. Hypothesis tests H1, H2 → `results/hypotheses.md`.
3. Export E4 (both bands) to ONNX → website.
