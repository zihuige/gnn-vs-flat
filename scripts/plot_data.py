"""Figures of the dataset (map, neighbor counts, users and load, label shares) from data/*.csv."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "docs" / "images"
NAMES = ["urban", "suburban", "rural"]
COLORS = ["#257de0", "#f47230", "#00b894"]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#bbbbbb"})


def read(name):
    with open(DATA / name) as f:
        return list(csv.DictReader(f))


cells, edges, labels = read("cells.csv"), read("edges.csv"), read("labels.csv")
pos = np.array([[float(r["x_km"]), float(r["y_km"])] for r in cells])
kind = np.array([NAMES.index(r["morphology"]) for r in cells])
degree = np.array([int(r["degree"]) for r in cells])
users = np.array([float(r["users_mean"]) for r in cells])
load = np.array([float(r["load"]) for r in cells])
label = np.array([int(r["spill_effect"]) for r in labels])


def tidy(ax):
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def map_figure():
    pairs = np.array([[int(e["src"]), int(e["dst"])] for e in edges])
    pairs = pairs[pairs[:, 0] < pairs[:, 1]]                        # draw each link once
    urban = pos[kind == 0]
    half = 6.0
    centre = max(urban, key=lambda c: np.sum(np.all(np.abs(urban - c) < half / 2, axis=1)))
    fig, axes = plt.subplots(1, 2, figsize=(15, 7.6))
    titles = ("Whole network", f"Zoom: {2 * half:.0f} × {2 * half:.0f} km around the densest city")
    for ax, size, title in zip(axes, (9, 34), titles):
        ax.add_collection(LineCollection(pos[pairs], colors="#bbbbbb", linewidths=0.4, alpha=0.6, zorder=1))
        for t, marker in [(2, "^"), (1, "s"), (0, "o")]:
            m = kind == t
            ax.scatter(*pos[m].T, s=size, c=COLORS[t], marker=marker, edgecolors="white", linewidths=0.4,
                       label=f"{NAMES[t]} ({m.sum()})", zorder=2)
        ax.set_aspect("equal")
        ax.set_title(title, loc="left")
        ax.set_xlabel("x (km)")
        ax.set_ylabel("y (km)")
    lo, hi = pos.min(0) - 2, pos.max(0) + 2
    axes[0].set_xlim(lo[0], hi[0])
    axes[0].set_ylim(lo[1], hi[1])
    axes[0].add_patch(Rectangle(centre - half, 2 * half, 2 * half, fill=False, ec=INK, lw=1, zorder=3))
    axes[1].set_xlim(centre[0] - half, centre[0] + half)
    axes[1].set_ylim(centre[1] - half, centre[1] + half)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.99),
               ncol=3, frameon=False, markerscale=1.4)
    fig.tight_layout()
    fig.savefig(OUT / "node_map.png", dpi=150, bbox_inches="tight")


def histogram_row(ax_row, values, bins, fmt, xlabel):
    for c, ax in enumerate(ax_row):
        masks = [kind == c] if c < 3 else [kind == t for t in range(3)]
        ax.hist([values[m] for m in masks], bins=bins, stacked=True, color=[COLORS[c]] if c < 3 else COLORS,
                edgecolor="white", linewidth=0.6, label=NAMES if c == 3 else None)
        sel = values if c == 3 else values[masks[0]]
        yield ax, c, sel
        tidy(ax)
        ax.set_title((NAMES + ["combined"])[c].title(), color=INK, loc="left")
        ax.set_xlabel(xlabel)


def degree_figure():
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharex=True)
    bins = np.arange(degree.min(), degree.max() + 2) - 0.5            # one bar per degree
    for ax, c, sel in histogram_row(axes, degree, bins, "{}", "neighbors per cell"):
        ax.axvline(9.5, color=INK, lw=1.2, ls="--")
        ax.text(0.97, 0.95, f"n = {len(sel)}\nmean {sel.mean():.1f}\nrange {sel.min()}–{sel.max()}\n"
                f"over 9: {np.mean(sel > 9):.0%}", transform=ax.transAxes, ha="right", va="top")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    axes[0].set_ylabel("cells")
    axes[3].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.42, 1.0))
    fig.suptitle("Neighbors per cell (dashed line = largest flat layout, 9 slots; count scales differ)",
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "degree_distribution.png", dpi=150)


def users_load_figure():
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.8), sharex="row", sharey="col")
    rows = [("Mean users per cell", users, "{:.0f}"), ("Cell load (1.0 = full capacity)", load, "{:.2f}")]
    for r, (title, values, fmt) in enumerate(rows):
        top = np.quantile(values, 0.98)
        bins = np.linspace(0, top, 31)
        clipped = np.minimum(values, top - 1e-9)                      # the last bar also holds the tail
        for ax, c, sel in histogram_row(axes[r], clipped, bins, fmt, title + f"  (last bar: ≥ {fmt.format(bins[-2])})"):
            sel = values if c == 3 else values[kind == c]
            med, p90 = np.median(sel), np.quantile(sel, 0.9)
            ax.axvline(med, color=INK, lw=1.2, ls="--")
            ax.text(0.97, 0.95, f"n = {len(sel)}\nmedian {fmt.format(med)}\np90 {fmt.format(p90)}",
                    transform=ax.transAxes, ha="right", va="top", color=INK)
            ax.tick_params(labelbottom=True, labelleft=True)
            ax.xaxis.label.set_size(9)
        axes[r, 0].set_ylabel("cells")
    axes[0, 3].legend(frameon=False, loc="center right")
    fig.suptitle("Users and load per cell, by morphology (dashed line = median; "
                 "count scales differ between columns)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "load_users_distribution.png", dpi=150)


def label_figure():
    with plt.rc_context({"font.size": 12, "axes.labelcolor": "black", "ytick.color": "black",
                         "axes.edgecolor": "black"}):
        draw_label_figure()


def draw_label_figure():
    groups = [("Urban", kind == 0), ("Suburban", kind == 1), ("Rural", kind == 2), ("Combined", kind >= 0)]
    classes = [("degrade", "#ec4647"), ("no change", "#c4c4c4"), ("improve", "#257de0")]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for row, (_, m) in enumerate(groups):
        left = 0
        for k, (cname, color) in enumerate(classes):
            share = np.mean(label[m] == k)
            ax.barh(row, share, left=left, color=color, edgecolor="white", linewidth=2,
                    label=cname if row == 0 else None, height=0.65)
            ax.text(left + share / 2, row, f"{share:.0%}", ha="center", va="center",
                    color="white" if k != 1 else INK, fontsize=11)
            left += share
    ax.set_yticks(range(4), [f"{n} ({m.sum()})" for n, m in groups])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "label_distribution.png", dpi=150)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for figure in (map_figure, degree_figure, users_load_figure, label_figure):
        figure()
        plt.close("all")
        print("wrote", figure.__name__)
