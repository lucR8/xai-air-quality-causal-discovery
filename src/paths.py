# src/paths.py
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def raw_dir(dataset: str) -> Path:
    return RAW_DIR / dataset


def processed_dir(dataset: str) -> Path:
    return PROCESSED_DIR / dataset


def artifacts_dir(dataset: str) -> Path:
    return processed_dir(dataset) / "causal_artifacts"


def figures_dir(dataset: str) -> Path:
    return FIGURES_DIR / dataset


def ensure_dirs(dataset: str | None = None) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if dataset:
        processed_dir(dataset).mkdir(parents=True, exist_ok=True)
        artifacts_dir(dataset).mkdir(parents=True, exist_ok=True)
        figures_dir(dataset).mkdir(parents=True, exist_ok=True)
