"""
experiments.py — Phase 3/4 experiment suite.

1. Ablation study: start from a plain CNN and add one technique at a time
   (BatchNorm -> Dropout -> Data augmentation) to measure each one's effect.
2. Learning-rate study on the full configuration.

Model selection uses the VALIDATION set only. Each run is additionally scored on
the held-out TEST set purely as a *generalization analysis* (the gap between
validation and test accuracy) — test numbers are never used to choose a model.

Every run uses the same seed and number of epochs for a fair comparison.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import data as D
from train import Config, run_training, evaluate_loader

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
EPOCHS = 8


def test_acc(model):
    _, _, test_ds = D.make_torch_datasets(augment=False)
    loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    device = next(model.parameters()).device
    _, acc = evaluate_loader(model, loader, nn.CrossEntropyLoss(), device)
    return acc


EXPERIMENTS = [
    # ---- ablation (lr = 1e-3) ----
    ("A_plain",        "Ablation", dict(use_bn=False, dropout=0.0, augment=False)),
    ("B_+batchnorm",   "Ablation", dict(use_bn=True,  dropout=0.0, augment=False)),
    ("C_+dropout",     "Ablation", dict(use_bn=True,  dropout=0.5, augment=False)),
    ("D_+augment",     "Ablation", dict(use_bn=True,  dropout=0.5, augment=True)),
    # ---- learning-rate study (full config) ----
    ("LR_1e-2",        "Learning rate", dict(use_bn=True, dropout=0.5, augment=True, lr=1e-2)),
    ("LR_1e-4",        "Learning rate", dict(use_bn=True, dropout=0.5, augment=True, lr=1e-4)),
]


def main():
    rows, curves = [], {}
    for tag, group, overrides in EXPERIMENTS:
        cfg = Config(epochs=EPOCHS, patience=100, tag=tag, **overrides)
        print(f"\n===== {tag} ({group}) {overrides} =====")
        model, hist, res = run_training(cfg, verbose=True)
        t_acc = test_acc(model)
        row = {
            "tag": tag,
            "group": group,
            "batchnorm": cfg.use_bn,
            "dropout": cfg.dropout,
            "augment": cfg.augment,
            "lr": cfg.lr,
            "best_val_acc": round(res["best_val_acc"], 4),
            "best_val_loss": round(res["best_val_loss"], 5),
            "best_epoch": res["best_epoch"],
            "final_train_acc": round(hist["train_acc"][-1], 4),
            "test_acc": round(t_acc, 4),
            "val_test_gap": round(res["best_val_acc"] - t_acc, 4),
            "elapsed_sec": res["elapsed_sec"],
        }
        rows.append(row)
        curves[tag] = hist
        print(row)
        # save incrementally so partial progress is never lost
        (RES / "experiments.json").write_text(json.dumps(
            {"epochs": EPOCHS, "rows": rows, "curves": curves}, indent=2))

    with open(RES / "experiments.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nDONE")


if __name__ == "__main__":
    main()
