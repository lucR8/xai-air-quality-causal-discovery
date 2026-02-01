# src/paths.py
from __future__ import annotations

from pathlib import Path

# Repo root = folder that contains "src/"
REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CAUSAL_ARTIFACTS_DIR = PROCESSED_DIR / "causal_artifacts"

RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"

# Files
RAW_CSV = RAW_DIR / "air_quality_health_dataset.csv"
PCMCI_READY_CSV = PROCESSED_DIR / "air_quality_pcmci_ready.csv"

# Subfolders for anomaly outputs
ANOMALY_DIR = CAUSAL_ARTIFACTS_DIR / "anomaly_detection"

def ensure_dirs() -> None:
    """Create expected output directories."""
    for d in [
        RAW_DIR,
        PROCESSED_DIR,
        CAUSAL_ARTIFACTS_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
        MODELS_DIR,
        ANOMALY_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)
