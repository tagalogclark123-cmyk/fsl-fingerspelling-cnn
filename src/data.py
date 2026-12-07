"""
data.py — Data loading, splitting and preprocessing for the Filipino Sign
Language (FSL) fingerspelling CNN case study.

The raw file `data/raw/asl_all.csv` is the Sign Language MNIST dataset
(CC0 / public domain). Each row is one 28x28 grayscale image flattened into
784 pixel columns plus a `label` (0-24, excluding 9 = "J") and a `datasetType`
column ("train" / "test") giving the canonical split.

The 24 classes are the *static* letters of the manual alphabet (A-Y, minus the
motion letters J and Z). The FSL manual alphabet is adapted from the American
manual alphabet, so this dataset is used here as an honest proxy for static FSL
fingerspelling. See the Phase 2 report for the full discussion and limitations.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Paths (resolved relative to the project root = parent of this file's folder)
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "asl_all.csv"

IMG_SIZE = 28
NUM_CLASSES = 24

# Numeric label -> letter. Labels skip 9 ("J") and 25 ("Z"); for any present
# label L the letter is simply chr(65 + L).
LABELS_PRESENT = [l for l in range(25) if l != 9]
IDX_TO_LETTER = {l: chr(65 + l) for l in LABELS_PRESENT}
# Contiguous class index (0..23) used by the network <-> raw label
RAW_TO_CLASS = {raw: i for i, raw in enumerate(LABELS_PRESENT)}
CLASS_TO_RAW = {i: raw for raw, i in RAW_TO_CLASS.items()}
CLASS_TO_LETTER = {i: IDX_TO_LETTER[raw] for raw, i in RAW_TO_CLASS.items()}
LETTERS = [CLASS_TO_LETTER[i] for i in range(NUM_CLASSES)]


def load_raw() -> pd.DataFrame:
    if not RAW_CSV.exists():
        raise FileNotFoundError(
            f"Dataset not found at {RAW_CSV}.\n"
            "Download it first, e.g.:\n"
            "  python src/download_data.py"
        )
    return pd.read_csv(RAW_CSV)


def _split_xy(df: pd.DataFrame):
    pixel_cols = [c for c in df.columns if c.startswith("pixel")]
    X = df[pixel_cols].to_numpy(dtype=np.float32).reshape(-1, IMG_SIZE, IMG_SIZE)
    y_raw = df["label"].to_numpy(dtype=np.int64)
    y = np.array([RAW_TO_CLASS[v] for v in y_raw], dtype=np.int64)
    return X, y


def load_splits(val_fraction: float = 0.15, seed: int = 42):
    """Return (X_train, y_train, X_val, y_val, X_test, y_test).

    Uses the dataset's own `datasetType` column for the train/test split, then
    carves a stratified validation set out of the training portion.
    Pixel values are scaled to [0, 1]. No data leakage: validation images come
    only from the training portion.
    """
    df = load_raw()
    dtype = df["datasetType"].astype(str).str.lower()
    train_df = df[dtype == "train"].reset_index(drop=True)
    test_df = df[dtype == "test"].reset_index(drop=True)

    X_tr_full, y_tr_full = _split_xy(train_df)
    X_test, y_test = _split_xy(test_df)

    # Stratified validation split
    rng = np.random.default_rng(seed)
    val_idx = []
    for c in range(NUM_CLASSES):
        idx = np.where(y_tr_full == c)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_fraction))
        val_idx.append(idx[:n_val])
    val_idx = np.concatenate(val_idx)
    mask = np.zeros(len(y_tr_full), dtype=bool)
    mask[val_idx] = True

    X_val, y_val = X_tr_full[mask], y_tr_full[mask]
    X_train, y_train = X_tr_full[~mask], y_tr_full[~mask]

    # Scale to [0, 1]
    X_train = X_train / 255.0
    X_val = X_val / 255.0
    X_test = X_test / 255.0
    return X_train, y_train, X_val, y_val, X_test, y_test


# ----------------------------------------------------------------------------
# Torch Dataset (imported lazily so this module is usable without torch for EDA)
# ----------------------------------------------------------------------------
class ArrayDataset:
    """Wraps (X, y) numpy arrays as a torch Dataset.

    If `augment` is True, applies light random affine jitter (rotation,
    translation, scaling) on the fly — the standard way to make an image
    classifier robust to how a hand is positioned in front of the camera.
    """

    def __init__(self, X, y, augment: bool = False, noise: float = 0.0):
        import torch

        self.X = torch.from_numpy(X).unsqueeze(1).float()  # (N,1,28,28)
        self.y = torch.from_numpy(y).long()
        self.augment = augment
        # Optional Gaussian-noise augmentation: each image gets noise with a
        # standard deviation drawn uniformly from [0, noise].
        self.noise = noise
        if augment:
            from torchvision.transforms import v2

            self.tf = v2.RandomAffine(
                degrees=12, translate=(0.1, 0.1), scale=(0.9, 1.1)
            )
        else:
            self.tf = None

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i]
        if self.tf is not None:
            x = self.tf(x)
        if self.noise > 0:
            import torch

            sigma = float(torch.rand(1)) * self.noise
            x = (x + sigma * torch.randn_like(x)).clamp(0, 1)
        return x, self.y[i]


def make_torch_datasets(augment: bool = True, val_fraction: float = 0.15, seed: int = 42,
                        noise: float = 0.0):
    Xtr, ytr, Xva, yva, Xte, yte = load_splits(val_fraction, seed)
    return (
        ArrayDataset(Xtr, ytr, augment=augment, noise=noise),
        ArrayDataset(Xva, yva, augment=False),
        ArrayDataset(Xte, yte, augment=False),
    )


if __name__ == "__main__":
    Xtr, ytr, Xva, yva, Xte, yte = load_splits()
    print("train", Xtr.shape, "val", Xva.shape, "test", Xte.shape)
    print("classes", NUM_CLASSES, "letters", "".join(LETTERS))
    print("pixel range", float(Xtr.min()), float(Xtr.max()))
