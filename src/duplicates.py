"""
duplicates.py — How similar are validation / test images to the training set?

For every image in a sample of validation and test images we find its nearest
training image (Euclidean distance on the 28x28 pixels, scaled to [0,1]) and
report the distance as root-mean-square pixel difference (RMS, 0 = identical).

If validation images have near-copies in the training set while test images do
not, validation accuracy will overstate how well the model generalizes.
Outputs pages/figures/near_duplicates.png and results/duplicates.json.
"""
from __future__ import annotations

import json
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


def nn_search(Q, R, chunk=500):
    """Nearest neighbor of each row of Q in R. Returns (rms_distance, index)."""
    Rsq = (R ** 2).sum(1)
    dists, idxs = [], []
    for i in range(0, len(Q), chunk):
        q = Q[i:i + chunk]
        d2 = (q ** 2).sum(1)[:, None] + Rsq[None, :] - 2 * q @ R.T
        j = d2.argmin(1)
        dists.append(np.sqrt(np.maximum(d2[np.arange(len(q)), j], 0) / Q.shape[1]))
        idxs.append(j)
    return np.concatenate(dists), np.concatenate(idxs)


def main(n=2000, seed=0):
    Xtr, ytr, Xva, yva, Xte, yte = D.load_splits()
    R = Xtr.reshape(len(Xtr), -1).astype(np.float32)
    rng = np.random.default_rng(seed)
    iv = rng.choice(len(Xva), size=min(n, len(Xva)), replace=False)
    it = rng.choice(len(Xte), size=min(n, len(Xte)), replace=False)

    dv, jv = nn_search(Xva[iv].reshape(len(iv), -1).astype(np.float32), R)
    dt, jt = nn_search(Xte[it].reshape(len(it), -1).astype(np.float32), R)

    same_v = float((ytr[jv] == yva[iv]).mean())
    same_t = float((ytr[jt] == yte[it]).mean())
    thr = 0.05  # RMS < 0.05 means the images differ by about 5% gray level on average
    out = {
        "n_sampled": int(len(iv)),
        "rms_threshold_near_copy": thr,
        "val_median_rms": round(float(np.median(dv)), 4),
        "test_median_rms": round(float(np.median(dt)), 4),
        "val_frac_near_copy": round(float((dv < thr).mean()), 4),
        "test_frac_near_copy": round(float((dt < thr).mean()), 4),
        "val_1nn_label_agreement": round(same_v, 4),
        "test_1nn_label_agreement": round(same_t, 4),
    }
    (RES / "duplicates.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    S.apply()
    fig, axd = plt.subplot_mosaic([["h", "h", "a", "b"], ["h", "h", "c", "d"]],
                                  figsize=(11, 4.6), width_ratios=[1, 1, 0.62, 0.62])
    ax = axd["h"]
    df = pd.DataFrame({"rms": np.concatenate([dv, dt]),
                       "split": ["validation"] * len(dv) + ["test"] * len(dt)})
    sns.histplot(data=df, x="rms", hue="split", bins=50, element="step", alpha=0.45,
                 palette={"validation": S.BLUE, "test": S.ORANGE}, ax=ax)
    ax.axvline(thr, color=S.GRAY, ls="--", lw=1)
    ax.text(thr + 0.003, ax.get_ylim()[1] * 0.92, "near-copy\nthreshold", fontsize=8.5, color=S.GRAY)
    ax.set(xlabel="RMS distance to nearest training image",
           ylabel="Images", title="Distance to the closest training image")
    sns.move_legend(ax, "upper right", title=None)
    # median example pairs: top row validation, bottom row test
    for (qa, ra), (name, X, idx, d, j) in zip(
            [("a", "b"), ("c", "d")],
            [("validation", Xva, iv, dv, jv), ("test", Xte, it, dt, jt)]):
        k = int(np.argsort(d)[len(d) // 2])
        axd[qa].imshow(X[idx[k]], cmap="gray")
        S.image_axes(axd[qa], f"median {name} image", fontsize=9)
        axd[ra].imshow(Xtr[j[k]], cmap="gray")
        S.image_axes(axd[ra], f"closest train image\nRMS = {d[k]:.3f}", fontsize=9)
    S.savefig(fig, FIG / "near_duplicates.png")


if __name__ == "__main__":
    main()
