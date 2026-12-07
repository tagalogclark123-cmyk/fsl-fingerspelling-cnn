"""
plotstyle.py — One shared seaborn look for every figure in the project.

Import and call `apply()` before plotting. Colors come from seaborn's "deep"
palette so that the same meaning keeps the same color across all figures:
blue = training / final model, orange = test / plain model, green = noise-augmented.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns

PAL = sns.color_palette("deep")
BLUE, ORANGE, GREEN, RED, PURPLE = PAL[0], PAL[1], PAL[2], PAL[3], PAL[4]
GRAY = "#7f7f7f"

SEQ_CMAP = "Blues"                                   # confusion matrices
DIV_CMAP = sns.color_palette("vlag", as_cmap=True)   # signed weights
ACT_CMAP = sns.color_palette("mako", as_cmap=True)   # feature maps
HEAT_CMAP = sns.color_palette("rocket", as_cmap=True)  # saliency


def apply() -> None:
    sns.set_theme(
        style="whitegrid",
        context="notebook",
        palette="deep",
        rc={
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "axes.titlesize": 12,
            "axes.titleweight": "semibold",
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "grid.alpha": 0.6,
        },
    )


def image_axes(ax, title=None, **kw):
    """Style an axis that shows an image: no grid, ticks or spines."""
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title is not None:
        ax.set_title(title, **kw)


def annotate_points(ax, xs, ys, fmt="{:.0%}", dy=7, fontsize=8.5, color=None):
    for x, y in zip(xs, ys):
        ax.annotate(fmt.format(y), (x, y), textcoords="offset points", xytext=(0, dy),
                    ha="center", fontsize=fontsize, color=color)


def savefig(fig, path):
    fig.savefig(path)
    plt.close(fig)
