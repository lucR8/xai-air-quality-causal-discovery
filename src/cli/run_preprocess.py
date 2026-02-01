from __future__ import annotations

import argparse

from src.io import load_processed_or_synthetic
from src.preprocess import preprocess_for_pcmci
from src.paths import PROCESSED_DIR


def main():
    parser = argparse.ArgumentParser(description="Preprocess raw dataset into PCMCI-ready CSV.")
    parser.add_argument("--out", type=str, default="air_quality_pcmci_ready.csv", help="Output filename in data/processed/")
    args = parser.parse_args()

    df = load_processed_or_synthetic()
    df = preprocess_for_pcmci(df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / args.out
    df.to_csv(out, index=False)
    print("Saved:", out)


if __name__ == "__main__":
    main()
