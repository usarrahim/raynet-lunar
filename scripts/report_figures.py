"""Draw the report figures from result files and two trained checkpoints.

Run: python scripts/report_figures.py [--maps]   (--maps also runs the two networks on 2 val maps)
"""

from __future__ import annotations

import csv
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from report_numbers import RESULTS, ROOT, find

FIG = ROOT / "report" / "figures"
GREY, BLUE, ORANGE, INK, SOFT = "#a9a9a5", "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "font.size": 9,
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c4c4c0",
    "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e8e8e4", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
})


def save(fig, name: str) -> None:
    """Save one PDF."""
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def summary(model: str) -> dict:
    """val_summary.json of one model."""
    return json.loads(find(model, "val_summary.json").read_text(encoding="utf-8"))


def fig_main() -> None:
    """Three models, old and corrected TX, both bands."""
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.35), sharey=True)
    bands = (
        ("5.8 GHz", (("e1b_58", "E3_58_s0", "E4_58_s0"),
                     ("e1b_true_58", "E3T_58_s0", "E4T_58_s0"))),
        ("415 MHz", (("e1b_415", None, "E4_415_s0"),
                     ("e1b_true_415", "E3T_415_s0", "E4T_415_s0"))),
    )
    names = ("Physics prior (E1b)", "Residual U-Net (E3)", "RayNet (E4)")
    for ax, (title, groups) in zip(axes, bands, strict=True):
        for g, models in enumerate(groups):
            for k, model in enumerate(models):
                x = g + (k - 1) * 0.27
                if model is None:
                    ax.text(x, 0.15, "not\nrun", ha="center", va="bottom", fontsize=7, color=SOFT)
                    continue
                value = summary(model)["rmse_db"]
                ax.bar(x, value, 0.24, color=(GREY, BLUE, ORANGE)[k],
                       label=names[k] if g == 1 else None)
                ax.text(x, value + 0.1, f"{value:.2f}", ha="center", fontsize=8)
        ax.set_xticks([0, 1], ["nominal TX (3 m)", "true TX"])
        ax.set_title(title, fontsize=9, loc="left")
        ax.tick_params(length=0)
    axes[0].set_ylabel("val RMSE (dB)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.1), fontsize=8)
    save(fig, "main_results")


def fig_height_error() -> None:
    """Error of the old and the new RayNet against the antenna height error of the old one."""
    root = ROOT / "data" / "LunarRM"
    height = np.load(root / "val_hm.npy", mmap_mode="r")
    offset = {}
    with (root / "val_index.csv").open(encoding="utf-8") as a, (
        root / "val_tx_heights.csv"
    ).open(encoding="utf-8") as b:
        for row, tx in zip(csv.DictReader(a), csv.DictReader(b), strict=True):
            ground = float(height[int(row["hm_row"]), int(row["tx_row"]), int(row["tx_col"])])
            offset[row["sample_id"]] = ground + 3.0 - float(tx["tx_z_m"])
    edges = np.array([-0.75, -0.25, 0.25, 0.75, 1.25, 1.75, 2.25])
    fig, ax = plt.subplots(figsize=(3.1, 2.25))
    table = []
    for model, color, label in (("E4_58_s0", GREY, "nominal TX"), ("E4T_58_s0", ORANGE, "true TX")):
        with find(model, "val_per_map.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        x = np.array([offset[r["sample_id"]] for r in rows])
        n = np.array([float(r["n_valid"]) for r in rows])
        sse = n * np.array([float(r["rmse_all"]) for r in rows]) ** 2
        bins = np.digitize(x, edges) - 1
        points = []
        for k in range(len(edges) - 1):
            take = bins == k
            if take.sum() >= 20:
                points.append(((edges[k] + edges[k + 1]) / 2,
                               np.sqrt(sse[take].sum() / n[take].sum()), int(take.sum())))
        table.append((model, points))
        ax.plot([p[0] for p in points], [p[1] for p in points], color=color, lw=2, marker="o", ms=5)
        ax.text(points[-1][0], points[-1][1] + 0.3, label, ha="right", fontsize=8)
    ax.set_ylim(0, None)
    ax.set_xlabel("assumed minus true antenna height (m)")
    ax.set_ylabel("val RMSE (dB)")
    save(fig, "height_error")
    print("height error bins", table)


def fig_curves() -> None:
    """Dev RMSE per epoch of the six runs with the true TX."""
    fig, ax = plt.subplots(figsize=(3.1, 2.25))
    for model, color, style, label in (
        ("E3T_415_s0", BLUE, "--", "E3, 415 MHz"), ("E3T_58_s0", BLUE, "-", "E3, 5.8 GHz"),
        ("E4T_58_s0", ORANGE, "-", "RayNet, 5.8 GHz"),
        ("E4T_415_s0", ORANGE, "--", "RayNet, 415 MHz"),
        ("E4X_58_s0", INK, "-", "RayNet-X, 5.8 GHz"),
        ("E4X_415_s0", INK, "--", "RayNet-X, 415 MHz"),
    ):
        with (RESULTS / "true" / f"{model}--run_metrics.csv").open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        ax.plot([int(r["epoch"]) for r in rows], [float(r["dev_rmse_db"]) for r in rows],
                color=color, ls=style, lw=1.6, label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel("dev RMSE (dB)")
    ax.legend(fontsize=6)
    save(fig, "curves")


def fig_maps() -> None:
    """The val maps at the median and at the 90th percentile of the RayNet per-map error."""
    import torch

    from raynet.data import LunarRMDataset
    from raynet.evaluate import _torch_load
    from raynet.models.wrapper import PathlossNet

    torch.set_num_threads(4)
    nets = {}
    for name in ("E4_58_s0", "E4T_58_s0"):
        payload = _torch_load(RESULTS / "ckpt" / f"{name}.pt")
        nets[name] = PathlossNet.from_config(payload["model_config"]).eval()
        nets[name].load_state_dict(payload["model"])
    with find("E4T_58_s0", "val_per_map.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    order = np.argsort([float(r["rmse_all"]) for r in rows])
    picks = [order[len(order) // 2], order[int(0.9 * len(order))]]
    root = ROOT / "data" / "LunarRM"
    data = {name: LunarRMDataset(root, "val", "58", tx_height=name == "E4T_58_s0") for name in nets}
    fig, axes = plt.subplots(2, 5, figsize=(6.6, 2.7))
    titles = ("terrain (m)", "ray tracing (dB)", "RayNet, true TX (dB)",
              "error, nominal TX", "error, true TX")
    for line, pick in zip(axes, picks, strict=True):
        pred = {}
        for name, net in nets.items():
            item = data[name][int(pick)]
            assert item["sample_id"] == rows[pick]["sample_id"]
            with torch.no_grad():
                pred[name] = net(torch.as_tensor(item["height"])[None],
                                 torch.as_tensor(item["tx"])[None].float())[0, 0].numpy()
        valid = np.asarray(item["mask"])[0] > 0.5
        truth = np.asarray(item["pl"])[0]
        err = {k: np.where(valid, v - truth, np.nan) for k, v in pred.items()}
        rmse = {k: float(np.sqrt(np.nanmean(v**2))) for k, v in err.items()}
        want = float(rows[pick]["rmse_all"])
        print(rows[pick]["sample_id"], rmse, "csv", want)
        assert abs(rmse["E4T_58_s0"] - want) < 0.02
        low, high = np.percentile(truth[valid], [1, 99])
        ims = [
            line[0].imshow(np.asarray(item["height"])[0], cmap="gray"),
            line[1].imshow(np.where(valid, truth, np.nan), cmap="viridis_r", vmin=low, vmax=high),
            line[2].imshow(pred["E4T_58_s0"], cmap="viridis_r", vmin=low, vmax=high),
            line[3].imshow(err["E4_58_s0"], cmap="RdBu_r", vmin=-15, vmax=15),
            line[4].imshow(err["E4T_58_s0"], cmap="RdBu_r", vmin=-15, vmax=15),
        ]
        for k, (ax, im) in enumerate(zip(line, ims, strict=True)):
            ax.set_facecolor("#d9d9d5")
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(False)
            if ax in axes[0]:
                ax.set_title(titles[k], fontsize=7.5)
            if k < 3:
                ax.plot(item["tx"][1], item["tx"][0], "*", ms=7, mfc="white", mec="black", mew=0.6)
            if k > 2:
                name = ("E4_58_s0", "E4T_58_s0")[k - 3]
                ax.set_xlabel(f"RMSE {rmse[name]:.2f} dB", fontsize=7.5, labelpad=2)
            bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            bar.ax.tick_params(labelsize=6, length=0)
            bar.outline.set_visible(False)
    fig.subplots_adjust(wspace=0.38, hspace=0.12)
    save(fig, "example_maps")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig_main()
    fig_height_error()
    fig_curves()
    if "--maps" in sys.argv:
        fig_maps()
