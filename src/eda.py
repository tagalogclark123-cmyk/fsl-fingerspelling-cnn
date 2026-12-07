"""
eda.py — Exploratory data analysis figures for the Phase 2 (data) report.

Outputs PNG figures to pages/figures/ and a small JSON of dataset statistics to
results/data_stats.json. Uses only numpy/pandas/matplotlib/seaborn (no torch),
so it can run independently of the modeling stack.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import data as D
import plotstyle as S

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "pages" / "figures"
RES = ROOT / "results"
FIG.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)


def main() -> None:
    S.apply()
    Xtr, ytr, Xva, yva, Xte, yte = D.load_splits()
    letters = D.LETTERS

    # --- 1. Class distribution (train) --------------------------------------
    counts = Counter(ytr.tolist())
    vals = [counts.get(i, 0) for i in range(D.NUM_CLASSES)]
    df = pd.DataFrame({"letter": letters, "images": vals})
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(data=df, x="letter", y="images", color=S.BLUE, ax=ax)
    ax.axhline(np.mean(vals), color=S.GRAY, ls="--", lw=1)
    ax.text(D.NUM_CLASSES - 0.5, np.mean(vals) + 15, f"mean {np.mean(vals):.0f}",
            ha="right", fontsize=9, color=S.GRAY)
    ax.set(xlabel="Fingerspelling letter", ylabel="Training images",
           title="Class distribution in the training set (24 classes, A–Y without J)")
    S.savefig(fig, FIG / "class_distribution.png")

    # --- 2. Sample grid: one example per class ------------------------------
    with sns.axes_style("white"):
        fig, axes = plt.subplots(4, 6, figsize=(10, 7))
        for i, ax in enumerate(axes.ravel()):
            if i < D.NUM_CLASSES:
                j = np.where(ytr == i)[0][0]
                ax.imshow(Xtr[j], cmap="gray")
            S.image_axes(ax, letters[i] if i < D.NUM_CLASSES else None, fontsize=12)
        fig.suptitle("One sample image per class (28×28 grayscale)", y=1.0, fontweight="semibold")
        S.savefig(fig, FIG / "sample_grid.png")

    # --- 3. Mean (average) image per class ----------------------------------
    with sns.axes_style("white"):
        fig, axes = plt.subplots(4, 6, figsize=(10, 7))
        for i, ax in enumerate(axes.ravel()):
            if i < D.NUM_CLASSES:
                ax.imshow(Xtr[ytr == i].mean(axis=0), cmap=S.HEAT_CMAP)
            S.image_axes(ax, letters[i] if i < D.NUM_CLASSES else None, fontsize=12)
        fig.suptitle("Average image per class: most still show a clear hand shape",
                     y=1.0, fontweight="semibold")
        S.savefig(fig, FIG / "mean_images.png")

    # --- 4. Pixel intensity histogram ---------------------------------------
    rng = np.random.default_rng(0)
    sample = rng.choice((Xtr.ravel() * 255).astype(int), size=300_000, replace=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(sample, bins=64, stat="density", kde=True, color=S.BLUE,
                 edgecolor="white", linewidth=0.3, ax=ax)
    ax.set(xlabel="Pixel intensity (0–255)", ylabel="Density",
           title="Pixel intensity distribution (training set)")
    S.savefig(fig, FIG / "pixel_histogram.png")

    # --- stats JSON ---------------------------------------------------------
    stats = {
        "n_train": int(len(ytr)),
        "n_val": int(len(yva)),
        "n_test": int(len(yte)),
        "n_classes": int(D.NUM_CLASSES),
        "letters": "".join(letters),
        "img_size": D.IMG_SIZE,
        "class_counts_train": {letters[i]: int(vals[i]) for i in range(D.NUM_CLASSES)},
        "min_class_train": int(min(vals)),
        "max_class_train": int(max(vals)),
        "imbalance_ratio": round(max(vals) / max(1, min(vals)), 3),
        "pixel_min": float(Xtr.min()),
        "pixel_max": float(Xtr.max()),
    }
    (RES / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print("Wrote figures to", FIG)


if __name__ == "__main__":
    main()
