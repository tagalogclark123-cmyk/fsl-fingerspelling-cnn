"""
download_data.py — Fetch the Sign Language MNIST dataset (CC0 / public domain).

Downloads a single combined CSV (train + test, with a `datasetType` column) to
data/raw/asl_all.csv. Mirror: Hugging Face dataset Royi/AmericanSignLanguageMNIST
(license: CC0). The dataset originates from Kaggle `datamunge/sign-language-mnist`.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

URL = (
    "https://huggingface.co/datasets/Royi/AmericanSignLanguageMNIST/"
    "resolve/main/AmericanSignLanguageMNIST.csv"
)
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw" / "asl_all.csv"


def main() -> None:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"Already present: {DEST} ({DEST.stat().st_size/1e6:.1f} MB)")
        return
    print(f"Downloading -> {DEST} ...")
    urllib.request.urlretrieve(URL, DEST)
    print(f"Done: {DEST.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
