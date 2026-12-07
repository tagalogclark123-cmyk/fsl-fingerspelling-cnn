"""
train.py — Training loop for the FSL fingerspelling CNN.

Exposes `run_training(cfg)` returning a history dict and the best model state,
plus a CLI that trains the final model and saves artifacts to models/ and
results/. Pure PyTorch (no Lightning) so it runs anywhere the course stack runs.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import data as D
from model import SignCNN, count_params

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODELS = ROOT / "models"
RES.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)


@dataclass
class Config:
    epochs: int = 25
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4
    dropout: float = 0.5
    augment: bool = True
    use_bn: bool = True
    width: int = 32
    noise: float = 0.0         # max std of Gaussian-noise augmentation (0 = off)
    patience: int = 6          # early-stopping patience (epochs)
    seed: int = 42
    tag: str = "final"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# Once training loss approaches zero, some values become "denormal" floats
# (smaller than ~1e-38) and CPU arithmetic on them is very slow. Flushing them
# to zero removes the slowdown without changing results in any meaningful way.
torch.set_flush_denormal(True)


@torch.no_grad()
def evaluate_loader(model, loader, criterion, device):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        out = model(xb)
        loss_sum += criterion(out, yb).item() * len(yb)
        correct += (out.argmax(1) == yb).sum().item()
        n += len(yb)
    return loss_sum / n, correct / n


def run_training(cfg: Config, verbose: bool = True):
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds, val_ds, _ = D.make_torch_datasets(augment=cfg.augment, seed=cfg.seed,
                                                noise=cfg.noise)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

    model = SignCNN(num_classes=D.NUM_CLASSES, dropout=cfg.dropout,
                    use_bn=cfg.use_bn, width=cfg.width).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                                 weight_decay=cfg.weight_decay)
    # Validation accuracy hits 100% within a few epochs on this dataset (see the
    # near-duplicate analysis), so it cannot rank epochs. Validation LOSS keeps
    # moving, so it drives the LR schedule, checkpointing and early stopping.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2)

    history = {"train_loss": [], "train_acc": [], "val_loss": [],
               "val_acc": [], "lr": []}
    best_loss, best_val, best_state, best_epoch, since_improve = float("inf"), 0.0, None, -1, 0
    t0 = time.time()

    for epoch in range(cfg.epochs):
        t_ep = time.time()
        model.train()
        loss_sum, correct, n = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            n += len(yb)
        tr_loss, tr_acc = loss_sum / n, correct / n
        va_loss, va_acc = evaluate_loader(model, val_loader, criterion, device)
        scheduler.step(va_loss)
        cur_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["lr"].append(cur_lr)

        if va_loss < best_loss:
            best_loss, best_val, best_epoch = va_loss, va_acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            since_improve = 0
        else:
            since_improve += 1

        if verbose:
            print(f"epoch {epoch+1:02d}/{cfg.epochs} "
                  f"| train loss {tr_loss:.4f} acc {tr_acc:.4f} "
                  f"| val loss {va_loss:.4f} acc {va_acc:.4f} "
                  f"| lr {cur_lr:.1e} | {time.time() - t_ep:.0f}s")

        if since_improve >= cfg.patience:
            if verbose:
                print(f"early stopping at epoch {epoch+1} (best epoch {best_epoch+1})")
            break

    elapsed = time.time() - t0
    model.load_state_dict(best_state)
    result = {
        "cfg": asdict(cfg),
        "best_val_acc": best_val,
        "best_val_loss": best_loss,
        "best_epoch": best_epoch + 1,
        "epochs_run": len(history["val_acc"]),
        "elapsed_sec": round(elapsed, 1),
        "n_params": count_params(model),
    }
    return model, history, result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--tag", type=str, default="final")
    args = p.parse_args()

    cfg = Config(epochs=args.epochs, tag=args.tag)
    model, history, result = run_training(cfg)

    torch.save(model.state_dict(), MODELS / f"{cfg.tag}_cnn.pt")
    # history as CSV
    import csv
    with open(RES / f"history_{cfg.tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch"] + list(history.keys()))
        for i in range(len(history["val_acc"])):
            w.writerow([i + 1] + [history[k][i] for k in history])
    (RES / f"train_result_{cfg.tag}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
