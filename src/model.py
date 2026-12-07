"""
model.py — CNN architecture for FSL fingerspelling classification.

A compact VGG-style convolutional network: two convolutional blocks that learn
local hand-shape features, followed by a classifier head. Batch normalization
stabilizes training; dropout regularizes. Designed to train quickly on CPU while
still being a genuine deep network (~0.88M parameters at width=32).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SignCNN(nn.Module):
    def __init__(self, num_classes: int = 24, dropout: float = 0.5,
                 use_bn: bool = True, width: int = 32):
        super().__init__()
        w1, w2 = width, width * 2

        def conv(cin, cout):
            layers = [nn.Conv2d(cin, cout, 3, padding=1)]
            if use_bn:
                layers.append(nn.BatchNorm2d(cout))
            layers.append(nn.ReLU(inplace=True))
            return layers

        self.features = nn.Sequential(
            *conv(1, w1), *conv(w1, w1),
            nn.MaxPool2d(2), nn.Dropout(dropout * 0.5),   # 28 -> 14
            *conv(w1, w2), *conv(w2, w2),
            nn.MaxPool2d(2), nn.Dropout(dropout * 0.5),   # 14 -> 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(w2 * 7 * 7, 256),
            nn.BatchNorm1d(256) if use_bn else nn.Identity(),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    m = SignCNN()
    x = torch.randn(4, 1, 28, 28)
    print("output", m(x).shape, "params", count_params(m))
