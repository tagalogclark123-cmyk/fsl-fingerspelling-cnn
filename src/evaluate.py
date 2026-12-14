"""
evaluate.py — Final evaluation of the trained FSL fingerspelling CNN.

Produces (in pages/figures/ and results/):
  * training curves (loss / accuracy / learning rate)
  * test-set metrics: accuracy, macro & weighted precision / recall / F1
  * confusion matrix (normalized) + most-confused letter pairs
  * per-class F1 bar chart
  * examples of misclassified test images
  * ablation & learning-rate study figures (from experiments.json)
  * robustness stress test (rotation, noise, brightness)
  * learned first-layer filters and gradient saliency maps

The test set is touched only here, once, after all design decisions were made.
All figures use the shared seaborn style in plotstyle.py.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)

import data as D
import plotstyle as S
from model import SignCNN

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "pages" / "figures"
RES = ROOT / "results"
MODELS = ROOT / "models"

S.apply()
BLUE, ORANGE, GREEN, GRAY = S.BLUE, S.ORANGE, S.GREEN, S.GRAY
LET = D.LETTERS


def load_model(tag="final"):
    cfg = json.loads((RES / f"train_result_{tag}.json").read_text())["cfg"]
    m = SignCNN(num_classes=D.NUM_CLASSES, dropout=cfg["dropout"],
                use_bn=cfg["use_bn"], width=cfg["width"])
    m.load_state_dict(torch.load(MODELS / f"{tag}_cnn.pt", map_location="cpu"))
    m.eval()
    return m


@torch.no_grad()
def predict(model, X, bs=512):
    probs = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).unsqueeze(1).float()
        probs.append(F.softmax(model(xb), 1).numpy())
    return np.concatenate(probs)


# ---------------------------------------------------------------------------
# Shared plot helpers (also used by followup.py)
# ---------------------------------------------------------------------------
def confusion_heatmap(cm, title, path):
    """Row-normalized confusion matrix as a seaborn heatmap (percent of true letter)."""
    pct = 100 * cm / cm.sum(1, keepdims=True)
    labels = np.where(pct >= 1, np.round(pct).astype(int).astype(str), "")
    fig, ax = plt.subplots(figsize=(10, 8.5))
    sns.heatmap(pct, annot=labels, fmt="", cmap=S.SEQ_CMAP, vmin=0, vmax=100,
                square=True, linewidths=0.4, linecolor="white",
                xticklabels=LET, yticklabels=LET, annot_kws={"fontsize": 10},
                cbar_kws={"label": "% of images of the true letter", "shrink": 0.8}, ax=ax)
    ax.set(xlabel="Predicted letter", ylabel="True letter", title=title)
    ax.tick_params(axis="y", rotation=0)
    S.savefig(fig, path)


def robustness_panels(series, path, annotate=False):
    """series: list of (label, color, scores) where scores = robustness_scores(...)."""
    rows = [{"model": lab, "test": k, "level": float(a), "accuracy": b}
            for lab, _, sc in series for k, v in sc.items() for a, b in v]
    df = pd.DataFrame(rows)
    pal = {lab: c for lab, c, _ in series}
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, (k, xl) in zip(axes, [("rotation", "Rotation (degrees)"),
                                  ("noise", "Gaussian noise σ"),
                                  ("brightness", "Brightness shift")]):
        d = df[df.test == k]
        sns.lineplot(data=d, x="level", y="accuracy", hue="model", palette=pal,
                     marker="o", markersize=7, linewidth=2, ax=ax,
                     legend=(ax is axes[0] and len(series) > 1))
        if annotate:
            for lab, c, _ in series:
                dd = d[d.model == lab]
                S.annotate_points(ax, dd.level, dd.accuracy, color=c)
        ax.set(xlabel=xl, ylabel="Test accuracy", title=f"Robustness: {k}")
    axes[0].set_ylim(0, 1.08)
    axes[0].yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    if len(series) > 1:
        sns.move_legend(axes[0], "lower left", title=None)
    S.savefig(fig, path)


def _history_long(h, keys, names):
    """Turn {key: [values per epoch]} into a long DataFrame for sns.lineplot."""
    rows = []
    for k, n in zip(keys, names):
        for e, v in enumerate(h[k], start=1):
            rows.append({"epoch": e, "value": float(v), "curve": n})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
def plot_curves(tag="final"):
    h = pd.read_csv(RES / f"history_{tag}.csv")
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    pal = {"train": BLUE, "validation": ORANGE}
    for a, (kt, kv, title, yl) in zip(ax[:2], [("train_loss", "val_loss", "Cross-entropy loss", "Loss"),
                                               ("train_acc", "val_acc", "Accuracy", "Accuracy")]):
        df = _history_long(h, [kt, kv], ["train", "validation"])
        sns.lineplot(data=df, x="epoch", y="value", hue="curve", palette=pal,
                     marker="o", markersize=5, linewidth=1.8, ax=a)
        a.set(title=title, xlabel="Epoch", ylabel=yl)
        sns.move_legend(a, "best", title=None)
    sns.lineplot(x=h["epoch"], y=h["lr"] * 1e3, color=GRAY, marker="o", markersize=5,
                 drawstyle="steps-post", ax=ax[2])
    ax[2].set(title="Learning rate (ReduceLROnPlateau)", xlabel="Epoch",
              ylabel=r"Learning rate ($\times 10^{-3}$)", ylim=(0, 1.1))
    S.savefig(fig, FIG / "training_curves.png")


def plot_confusion(y, yhat):
    cm = confusion_matrix(y, yhat, labels=range(D.NUM_CLASSES))
    confusion_heatmap(cm, "Normalized confusion matrix — test set", FIG / "confusion_matrix.png")

    pairs = []
    for i in range(D.NUM_CLASSES):
        for j in range(D.NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": LET[i], "pred": LET[j], "count": int(cm[i, j]),
                              "rate_of_true": round(cm[i, j] / cm[i].sum(), 4)})
    pairs.sort(key=lambda d: -d["count"])
    return cm, pairs[:10]


def plot_per_class(y, yhat):
    p, r, f, s = precision_recall_fscore_support(y, yhat, labels=range(D.NUM_CLASSES), zero_division=0)
    order = [LET[i] for i in np.argsort(f)]
    df = pd.DataFrame({"letter": LET, "f1": f})
    pal = {LET[i]: (ORANGE if f[i] < 0.95 else BLUE) for i in range(D.NUM_CLASSES)}
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(data=df, x="letter", y="f1", hue="letter", palette=pal, order=order,
                legend=False, ax=ax)
    ax.set_ylim(min(0.6, f.min() - 0.05), 1.01)
    ax.axhline(0.95, color=GRAY, ls="--", lw=1)
    ax.set(title="Per-class F1 score on the test set (sorted; orange = below 0.95)",
           xlabel="Letter", ylabel="F1")
    S.savefig(fig, FIG / "per_class_f1.png")
    with open(RES / "per_class.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["letter", "precision", "recall", "f1", "support"])
        for i in range(D.NUM_CLASSES):
            w.writerow([LET[i], round(p[i], 4), round(r[i], 4), round(f[i], 4), int(s[i])])
    return {LET[i]: round(float(f[i]), 4) for i in range(D.NUM_CLASSES)}


def plot_errors(X, y, yhat, probs, n=18):
    wrong = np.where(y != yhat)[0]
    if len(wrong) == 0:
        return
    if len(wrong) <= 4:
        # Few errors: show each one beside a training example of the true and
        # the predicted letter, plus the model's top-3 probabilities.
        Xtr, ytr, *_ = D.load_splits()
        fig, axes = plt.subplots(len(wrong), 4, figsize=(12, 3 * len(wrong)), squeeze=False,
                                 gridspec_kw={"width_ratios": [1, 1, 1, 1.5]})
        for r, k in enumerate(wrong):
            t, p = y[k], yhat[k]
            axes[r, 0].imshow(X[k], cmap="gray")
            S.image_axes(axes[r, 0], f"test image: true {LET[t]}, predicted {LET[p]}",
                         fontsize=9.5, color=S.RED)
            axes[r, 1].imshow(Xtr[np.where(ytr == t)[0][0]], cmap="gray")
            S.image_axes(axes[r, 1], f"a training {LET[t]}", fontsize=9.5)
            axes[r, 2].imshow(Xtr[np.where(ytr == p)[0][0]], cmap="gray")
            S.image_axes(axes[r, 2], f"a training {LET[p]}", fontsize=9.5)
            top = np.argsort(probs[k])[-3:][::-1]
            dfp = pd.DataFrame({"letter": [LET[i] for i in top], "p": probs[k][top]})
            sns.barplot(data=dfp, x="p", y="letter", hue="letter", legend=False,
                        palette=[S.RED if i == p else (S.GREEN if i == t else GRAY) for i in top],
                        ax=axes[r, 3])
            for c in axes[r, 3].containers:
                axes[r, 3].bar_label(c, fmt=lambda v: f"{v:.0%}", padding=3, fontsize=9)
            axes[r, 3].set(xlim=(0, 1.15), xlabel="Probability", ylabel="")
            axes[r, 3].set_title("model's top-3 probabilities", fontsize=9.5)
        fig.suptitle("The only misclassified test image" if len(wrong) == 1
                     else f"All {len(wrong)} misclassified test images", y=1.02,
                     fontweight="semibold")
        fig.tight_layout()
        S.savefig(fig, FIG / "misclassified.png")
        return
    rng = np.random.default_rng(0)
    pick = rng.choice(wrong, size=min(n, len(wrong)), replace=False)
    fig, axes = plt.subplots(3, 6, figsize=(11, 6.3))
    for ax, k in zip(axes.ravel(), pick):
        ax.imshow(X[k], cmap="gray")
        S.image_axes(ax, f"true {LET[y[k]]} → pred {LET[yhat[k]]}\n({probs[k, yhat[k]]*100:.0f}% conf.)",
                     fontsize=8.5, color=S.RED)
    for ax in axes.ravel()[len(pick):]:
        ax.axis("off")
    fig.suptitle("Examples of misclassified test images", y=1.0, fontweight="semibold")
    S.savefig(fig, FIG / "misclassified.png")


def plot_experiments():
    path = RES / "experiments.json"
    if not path.exists():
        return None
    ex = json.loads(path.read_text())
    rows = ex["rows"]
    abl = [r for r in rows if r["group"] == "Ablation"]

    # --- ablation: validation vs test accuracy per step ----------------------
    names = ["Plain CNN", "+ BatchNorm", "+ Dropout", "+ Augmentation"][:len(abl)]
    df = pd.DataFrame(
        [{"step": n, "split": "validation (best)", "acc": r["best_val_acc"]} for n, r in zip(names, abl)] +
        [{"step": n, "split": "test (held out)", "acc": r["test_acc"]} for n, r in zip(names, abl)])
    fig, ax = plt.subplots(figsize=(9, 4.4))
    sns.barplot(data=df, x="step", y="acc", hue="split",
                palette={"validation (best)": BLUE, "test (held out)": ORANGE}, ax=ax)
    for c in ax.containers:
        ax.bar_label(c, fmt=lambda v: f"{v*100:.1f}", padding=2, fontsize=8.5)
    lo = df.acc.min()
    ax.set_ylim(max(0, lo - 0.08), 1.03)
    ax.set_yticks([t for t in ax.get_yticks() if t <= 1.0 + 1e-9])
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set(xlabel="", ylabel="Accuracy", title=f"Ablation study ({ex['epochs']} epochs each, same seed)")
    sns.move_legend(ax, "upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, title=None)
    S.savefig(fig, FIG / "ablation.png")

    # --- learning-rate study ---------------------------------------------------
    curves = ex["curves"]
    lr_tags = [("LR_1e-2", "lr = 1e-2", ORANGE), ("D_+augment", "lr = 1e-3", BLUE),
               ("LR_1e-4", "lr = 1e-4", GRAY)]
    rows_lr = []
    for t, lab, _ in lr_tags:
        if t in curves:
            for e, (tl, va) in enumerate(zip(curves[t]["train_loss"], curves[t]["val_acc"]), start=1):
                rows_lr.append({"epoch": e, "train_loss": tl, "val_acc": va, "lr": lab})
    dlr = pd.DataFrame(rows_lr)
    pal = {lab: c for _, lab, c in lr_tags}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    sns.lineplot(data=dlr, x="epoch", y="train_loss", hue="lr", palette=pal, marker="o",
                 markersize=5, linewidth=1.8, ax=ax[0])
    ax[0].set(title="Training loss by learning rate", xlabel="Epoch", ylabel="Loss (log scale)", yscale="log")
    sns.lineplot(data=dlr, x="epoch", y="val_acc", hue="lr", palette=pal, marker="o",
                 markersize=5, linewidth=1.8, ax=ax[1], legend=False)
    ax[1].set(title="Validation accuracy by learning rate", xlabel="Epoch", ylabel="Accuracy")
    sns.move_legend(ax[0], "best", title=None)
    S.savefig(fig, FIG / "lr_study.png")

    # --- overfitting view: train vs val loss for plain vs full ---------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for a, (t, title) in zip(ax, [("A_plain", "Plain CNN (no regularization)"),
                                  ("D_+augment", "Full model (BN + dropout + augmentation)")]):
        if t in curves:
            df = _history_long(curves[t], ["train_loss", "val_loss"], ["train loss", "validation loss"])
            sns.lineplot(data=df, x="epoch", y="value", hue="curve",
                         palette={"train loss": BLUE, "validation loss": ORANGE},
                         marker="o", markersize=5, linewidth=1.8, ax=a)
            a.set(title=title, xlabel="Epoch", yscale="log")
            sns.move_legend(a, "best", title=None)
    ax[0].set_ylabel("Loss (log scale)")
    S.savefig(fig, FIG / "regularization_effect.png")
    return rows


ROT_LEVELS = [0, 10, 20, 30, 45]
NOISE_LEVELS = [0.0, 0.05, 0.1, 0.2, 0.3]
BRIGHT_LEVELS = [-0.3, -0.15, 0.0, 0.15, 0.3]


@torch.no_grad()
def robustness_scores(model, X, y):
    """Accuracy under perturbations that mimic real camera conditions."""
    import torchvision.transforms.functional as TF
    Xt = torch.from_numpy(X).unsqueeze(1).float()
    res = {"rotation": [], "noise": [], "brightness": []}

    def acc_of(T):
        out = []
        for i in range(0, len(T), 512):
            out.append(model(T[i:i + 512]).argmax(1))
        return float((torch.cat(out).numpy() == y).mean())

    for deg in ROT_LEVELS:
        T = TF.rotate(Xt, deg) if deg else Xt
        res["rotation"].append((deg, acc_of(T)))
    g = torch.Generator().manual_seed(0)
    for s in NOISE_LEVELS:
        T = (Xt + s * torch.randn(Xt.shape, generator=g)).clamp(0, 1)
        res["noise"].append((s, acc_of(T)))
    for b in BRIGHT_LEVELS:
        T = (Xt + b).clamp(0, 1)
        res["brightness"].append((b, acc_of(T)))
    return res


def robustness(model, X, y):
    res = robustness_scores(model, X, y)
    robustness_panels([("final model", BLUE, res)], FIG / "robustness.png", annotate=True)
    return {k: [[float(a), round(b, 4)] for a, b in v] for k, v in res.items()}


def plot_filters_and_saliency(model, X, y):
    # --- first-layer filters, symmetric color scale (white = 0) --------------
    w = model.features[0].weight.detach().numpy()[:, 0]  # (32,3,3)
    m = np.abs(w).max()
    fig, axes = plt.subplots(4, 8, figsize=(8, 4.5))
    for i, ax in enumerate(axes.ravel()):
        ax.imshow(w[i], cmap=S.DIV_CMAP, vmin=-m, vmax=m)
        S.image_axes(ax)
    fig.suptitle("Learned 3×3 filters of the first convolutional layer\n"
                 "(red = positive, blue = negative weight)", y=1.02, fontweight="semibold")
    S.savefig(fig, FIG / "conv1_filters.png")

    # --- feature maps: what each convolution block outputs ------------------
    k = int(np.where(y == LET.index("V"))[0][0])
    x = torch.from_numpy(X[k]).float()[None, None]
    acts = {}
    with torch.no_grad():
        h = x
        for idx, layer in enumerate(model.features):
            h = layer(h)
            if idx in (5, 13):          # after the 2nd ReLU of each block
                acts[idx] = h[0].numpy()
    fig, axes = plt.subplots(3, 8, figsize=(13, 5.4))
    for a in axes.ravel():
        S.image_axes(a)
        a.set_visible(False)
    axes[0, 0].set_visible(True)
    axes[0, 0].imshow(X[k], cmap="gray"); axes[0, 0].set_title("input (letter V)", fontsize=9)
    for row, (idx, name) in zip([1, 2], [(5, "block 1 (28×28)"), (13, "block 2 (14×14)")]):
        a_ = acts[idx]
        strongest = np.argsort(a_.reshape(len(a_), -1).mean(1))[::-1][:8]
        for col, ch in enumerate(strongest):
            axes[row, col].set_visible(True)
            axes[row, col].imshow(a_[ch], cmap=S.ACT_CMAP)
            axes[row, col].set_title(f"{name}\nchannel {ch}" if col == 0 else f"channel {ch}", fontsize=8)
    fig.suptitle("Feature maps: the 8 most active channels after each convolution block",
                 y=1.0, fontweight="semibold")
    S.savefig(fig, FIG / "feature_maps.png")

    # --- SmoothGrad saliency: gradients averaged over 32 noisy copies -------
    picks = [np.where(y == LET.index(ch))[0][0] for ch in "ABCELOVY"]
    g = torch.Generator().manual_seed(0)
    fig, axes = plt.subplots(2, len(picks), figsize=(14, 4.2))
    for col, k in enumerate(picks):
        x0 = torch.from_numpy(X[k]).float()[None, None]
        target = int(model(x0).argmax())
        grads = torch.zeros_like(x0)
        for _ in range(32):
            xn = (x0 + 0.05 * torch.randn(x0.shape, generator=g)).requires_grad_(True)
            model(xn)[0, target].backward()
            grads += xn.grad.abs()
        sal = (grads / 32)[0, 0].numpy()
        axes[0, col].imshow(X[k], cmap="gray")
        S.image_axes(axes[0, col], f"letter {LET[y[k]]}")
        axes[1, col].imshow(X[k], cmap="gray")
        axes[1, col].imshow(sal, cmap=S.HEAT_CMAP, alpha=0.65)
        S.image_axes(axes[1, col])
    axes[1, 0].set_title("saliency", fontsize=9)
    fig.suptitle("What the network looks at: SmoothGrad saliency maps "
                 "(bright = pixels that most affect the prediction)", y=1.02, fontweight="semibold")
    S.savefig(fig, FIG / "saliency.png")


def main():
    model = load_model("final")
    _, _, _, _, Xte, yte = D.load_splits()
    probs = predict(model, Xte)
    yhat = probs.argmax(1)

    acc = accuracy_score(yte, yhat)
    pm, rm, fm, _ = precision_recall_fscore_support(yte, yhat, average="macro", zero_division=0)
    pw, rw, fw, _ = precision_recall_fscore_support(yte, yhat, average="weighted", zero_division=0)
    report = classification_report(yte, yhat, target_names=LET, digits=4, zero_division=0)
    (RES / "classification_report.txt").write_text(report)

    plot_curves("final")
    cm, top_pairs = plot_confusion(yte, yhat)
    per_class_f1 = plot_per_class(yte, yhat)
    plot_errors(Xte, yte, yhat, probs)
    exp_rows = plot_experiments()
    rob = robustness(model, Xte, yte)
    plot_filters_and_saliency(model, Xte, yte)

    # top-3 accuracy & confidence stats
    top3 = float(np.mean([yte[i] in np.argsort(probs[i])[-3:] for i in range(len(yte))]))
    conf = probs.max(1)
    metrics = {
        "test_accuracy": round(acc, 4),
        "top3_accuracy": round(top3, 4),
        "macro_precision": round(pm, 4), "macro_recall": round(rm, 4), "macro_f1": round(fm, 4),
        "weighted_precision": round(pw, 4), "weighted_recall": round(rw, 4), "weighted_f1": round(fw, 4),
        "n_test": int(len(yte)), "n_errors": int((yhat != yte).sum()),
        "mean_confidence_correct": round(float(conf[yhat == yte].mean()), 4),
        "mean_confidence_wrong": round(float(conf[yhat != yte].mean()), 4) if (yhat != yte).any() else None,
        "per_class_f1": per_class_f1,
        "top_confusions": top_pairs,
        "robustness": rob,
        "train_result": json.loads((RES / "train_result_final.json").read_text()),
    }
    (RES / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(report)
    print(json.dumps({k: v for k, v in metrics.items()
                      if k not in ("per_class_f1", "robustness", "top_confusions")}, indent=2))
    print("top confusions:", top_pairs[:6])
    print("robustness:", rob)


if __name__ == "__main__":
    main()
