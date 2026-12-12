"""Charts of the study results (neighbor limit, accuracy by number of neighbors) from results/summary.csv."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "images"
with open(ROOT / "results" / "summary.csv") as f:
    R = {r["model"]: r for r in csv.DictReader(f)}
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#a8a8a8"
plt.rcParams.update({"font.size": 12})


def tidy(ax, title):
    ax.set_title(title, loc="left", fontsize=12.5)
    ax.yaxis.grid(True, color="#e6e6e6")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def neighbor_limit():
    series = [("edge_attn", BLUE, [f"edge_attn@k{k}" for k in (3, 6, 9)] + ["edge_attn"]),
              ("GATv2 + edges (encoder)", ORANGE, [f"enc_gatv2_edge@k{k}" for k in (3, 6, 9)] + ["enc_gatv2_edge"]),
              ("XGBoost (slots + remainder)", AQUA, [f"flat_xgb_{k}+o" for k in (3, 6, 9)])]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for label, color, names in series:
        y = [float(R[n]["test_acc"]) for n in names]
        ax.plot(range(len(y)), y, color=color, lw=2, marker="o", ms=8, label=label)
    ax.set_xticks(range(4), ["3", "6", "9", "all"])
    ax.set_xlabel("neighbors (or slots) per cell, largest handover share first")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0.74, 0.86)
    tidy(ax, "Accuracy when each model sees fewer neighbors")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "neighbor_limit.png", dpi=150)


def accuracy_by_degree():
    bins = [("1-6", "1–6", 312), ("7-9", "7–9", 186), ("10-15", "10–15", 263), ("16+", "16+", 239)]
    models = [("edge_attn", "edge_attn", BLUE), ("enc_gatv2_edge", "GATv2 + edges (encoder)", ORANGE),
              ("flat_xgb_9+o", "XGBoost, 9 + remainder", AQUA), ("ego_mlp", "own cell only", GREY)]
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(bins))
    for i, (name, label, color) in enumerate(models):
        y = [float(R[name][f"acc_degree_{key}"]) for key, _, _ in bins]
        bars = ax.bar(x + (i - 1.5) * 0.2, y, 0.19, color=color, label=label)
        ax.bar_label(bars, labels=[f"{v * 100:.0f}" for v in y], fontsize=10, padding=2)
    ax.set_xticks(x, [f"{text} neighbors\n({count} cells)" for _, text, count in bins])
    ax.set_ylabel("test accuracy (labels in %)")
    ax.set_ylim(0, 1.02)
    tidy(ax, "Accuracy by number of neighbors")
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout()
    fig.savefig(OUT / "accuracy_by_degree.png", dpi=150)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    neighbor_limit()
    accuracy_by_degree()
    print("wrote charts to", OUT)
