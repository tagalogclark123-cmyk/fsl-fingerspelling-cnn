"""
followup.py — Two follow-up experiments run after the final evaluation.

1. Error analysis on the plain CNN (ablation row A). The final model makes only
   one test error, so its confusion matrix shows almost nothing. The plain CNN
   makes a few hundred, which shows which letters are genuinely hard to tell
   apart. Retrains row A with the same seed and saves it this time.

2. Noise augmentation. The robustness test showed that the final model fails
   under Gaussian noise. We retrain the final configuration with noise added to
   training images and compare robustness. This experiment was designed AFTER
   seeing test results, so it is reported as post-hoc: it shows the weakness is
   fixable, not that the fixed model is validated.

Outputs: models/plain_cnn.pt, models/noise_cnn.pt, results/followup.json and
figures confusion_plain.png, per_class_compare.png, misclassified_plain.png,
robustness_compare.png.

`--part plots` redraws the figures from the saved models and followup.json
without retraining anything.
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
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import data as D
import plotstyle as S
from evaluate import (BLUE, ORANGE, GREEN, LET, confusion_heatmap, load_model, predict,
                      robustness_panels, robustness_scores)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "pages" / "figures"
RES = ROOT / "results"
MODELS = ROOT / "models"


def save_run(model, history, result, tag):
    torch.save(model.state_dict(), MODELS / f"{tag}_cnn.pt")
    with open(RES / f"history_{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch"] + list(history.keys()))
        for i in range(len(history["val_acc"])):
            w.writerow([i + 1] + [history[k][i] for k in history])
    (RES / f"train_result_{tag}.json").write_text(json.dumps(result, indent=2))


def plot_plain(Xtr, ytr, Xte, yte, pred, final_pred):
    """Figures for the plain-CNN error analysis. Returns (confusion pairs, per-class F1)."""
    acc = float((pred == yte).mean())
    cm = confusion_matrix(yte, pred, labels=range(D.NUM_CLASSES))
    confusion_heatmap(cm, f"Plain CNN (no BN, dropout or augmentation): "
                          f"test accuracy {acc*100:.1f}%", FIG / "confusion_plain.png")

    pairs = []
    for i in range(D.NUM_CLASSES):
        for j in range(D.NUM_CLASSES):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": LET[i], "pred": LET[j], "count": int(cm[i, j]),
                              "share_of_true": round(float(cm[i, j] / cm[i].sum()), 4)})
    pairs.sort(key=lambda d: -d["count"])

    f_plain = precision_recall_fscore_support(yte, pred, labels=range(D.NUM_CLASSES), zero_division=0)[2]
    f_final = precision_recall_fscore_support(yte, final_pred, labels=range(D.NUM_CLASSES), zero_division=0)[2]
    order = [LET[i] for i in np.argsort(f_plain)]
    df = pd.DataFrame({"letter": LET * 2, "f1": np.concatenate([f_plain, f_final]),
                       "model": ["plain CNN"] * D.NUM_CLASSES + ["final model"] * D.NUM_CLASSES})
    fig, ax = plt.subplots(figsize=(11, 4.2))
    sns.barplot(data=df, x="letter", y="f1", hue="model", order=order,
                palette={"plain CNN": ORANGE, "final model": BLUE}, ax=ax)
    ax.set_ylim(max(0, f_plain.min() - 0.1), 1.02)
    ax.set(xlabel="Letter (sorted by plain-CNN F1)", ylabel="F1 on test set",
           title="Per-letter F1: plain CNN vs final model")
    sns.move_legend(ax, "upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, title=None)
    S.savefig(fig, FIG / "per_class_compare.png")

    # examples of the plain model's most common confusions
    top = pairs[:6]
    fig, axes = plt.subplots(3, 6, figsize=(13.6, 7.6))   # two confusions per row
    axes = axes.reshape(-1, 3)
    for r, p in enumerate(top):
        ti, pi = LET.index(p["true"]), LET.index(p["pred"])
        k = np.where((yte == ti) & (pred == pi))[0][0]
        axes[r, 0].imshow(Xte[k], cmap="gray")
        S.image_axes(axes[r, 0], f"test: true {p['true']} → pred {p['pred']}", fontsize=11.5, color=S.RED)
        axes[r, 1].imshow(Xtr[np.where(ytr == ti)[0][0]], cmap="gray")
        S.image_axes(axes[r, 1], f"a training {p['true']}", fontsize=11.5)
        axes[r, 2].imshow(Xtr[np.where(ytr == pi)[0][0]], cmap="gray")
        S.image_axes(axes[r, 2], f"a training {p['pred']}", fontsize=11.5)
    fig.suptitle("Plain CNN: its six most frequent confusions", y=1.0, fontweight="semibold")
    fig.tight_layout()
    S.savefig(fig, FIG / "misclassified_plain.png")
    return pairs, f_plain


def plot_noise(rob_final, rob_noise):
    robustness_panels([("final model", BLUE, rob_final),
                       ("+ noise augmentation", GREEN, rob_noise)],
                      FIG / "robustness_compare.png")


def plain_analysis(Xtr, ytr, Xte, yte, final_pred):
    from train import Config, run_training
    print("\n===== retraining plain CNN (ablation row A) =====")
    cfg = Config(epochs=8, patience=100, use_bn=False, dropout=0.0, augment=False, tag="plain")
    model, hist, res = run_training(cfg)
    save_run(model, hist, res, "plain")
    model.eval()
    pred = predict(model, Xte).argmax(1)
    acc = float((pred == yte).mean())
    print("plain test accuracy", acc)
    pairs, f_plain = plot_plain(Xtr, ytr, Xte, yte, pred, final_pred)
    return {
        "test_accuracy": round(acc, 4),
        "n_errors": int((pred != yte).sum()),
        "top_confusions": pairs[:12],
        "per_class_f1_plain": {LET[i]: round(float(f_plain[i]), 4) for i in range(D.NUM_CLASSES)},
        "train_result": res,
    }


def noise_experiment(Xte, yte, final_model, epochs=30):
    from train import Config, run_training
    print(f"\n===== final configuration + noise augmentation ({epochs} epochs) =====")
    cfg = Config(epochs=epochs, noise=0.1, tag="noise")
    model, hist, res = run_training(cfg)
    save_run(model, hist, res, "noise")
    model.eval()
    clean_acc = float((predict(model, Xte).argmax(1) == yte).mean())
    rob_final = robustness_scores(final_model, Xte, yte)
    rob_noise = robustness_scores(model, Xte, yte)
    plot_noise(rob_final, rob_noise)

    fmt = lambda r: {k: [[float(a), round(b, 4)] for a, b in v] for k, v in r.items()}
    return {
        "clean_test_accuracy": round(clean_acc, 4),
        "robustness_final": fmt(rob_final),
        "robustness_noise_aug": fmt(rob_noise),
        "train_result": res,
    }


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=["all", "plain", "noise", "plots"], default="all")
    p.add_argument("--noise-epochs", type=int, default=30)
    args = p.parse_args()

    Xtr, ytr, _, _, Xte, yte = D.load_splits()
    final = load_model("final")
    final_pred = predict(final, Xte).argmax(1)
    path = RES / "followup.json"
    out = json.loads(path.read_text()) if path.exists() else {}

    if args.part == "plots":
        pred = predict(load_model("plain"), Xte).argmax(1)
        plot_plain(Xtr, ytr, Xte, yte, pred, final_pred)
        plot_noise(out["noise"]["robustness_final"], out["noise"]["robustness_noise_aug"])
        print("plain test accuracy (reloaded):", float((pred == yte).mean()),
              "stored:", out["plain"]["test_accuracy"])
        print("DONE (plots only)")
        return

    if args.part in ("all", "plain"):
        out["plain"] = plain_analysis(Xtr, ytr, Xte, yte, final_pred)
        path.write_text(json.dumps(out, indent=2))
        print("plain:", out["plain"]["test_accuracy"], out["plain"]["top_confusions"][:8])
    if args.part in ("all", "noise"):
        out["noise"] = noise_experiment(Xte, yte, final, epochs=args.noise_epochs)
        path.write_text(json.dumps(out, indent=2))
        print("noise:", out["noise"]["clean_test_accuracy"], out["noise"]["robustness_noise_aug"])
    print("DONE")


if __name__ == "__main__":
    main()
