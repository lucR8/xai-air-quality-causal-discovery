from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

from typing import Iterable, Optional
from src.paths import PCMCI_READY_CSV, RAW_CSV, ensure_dirs

def load_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def make_synthetic_air_quality(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """
    Fallback synthetic dataset (reproducibility only).
    Keeps same columns as the real pipeline.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")

    # Create correlated structure
    temperature = rng.normal(20, 7, size=n)
    humidity = np.clip(rng.normal(55, 15, size=n), 0, 100)
    wind_speed = np.abs(rng.normal(4, 2, size=n))
    precipitation = np.abs(rng.normal(2, 3, size=n))

    pm25 = np.abs(rng.normal(30, 12, size=n) + 0.2 * humidity - 0.3 * wind_speed)
    so2 = np.abs(rng.normal(10, 5, size=n) + 0.05 * pm25)
    no2 = np.abs(rng.normal(25, 8, size=n) + 0.03 * pm25)
    co = np.abs(rng.normal(0.7, 0.2, size=n) + 0.002 * pm25)
    o3 = np.abs(rng.normal(30, 10, size=n) - 0.2 * humidity + 0.1 * temperature)
    pm10 = np.abs(rng.normal(60, 20, size=n) + 0.5 * pm25)
    aqi = 0.4 * pm25 + 0.2 * pm10 + 0.1 * no2 + rng.normal(0, 5, size=n)

    # Admissions: AR + lagged effects (weak)
    y = np.zeros(n, dtype=float)
    base = 10.0
    for t in range(n):
        ar = 0.6 * (y[t - 1] if t - 1 >= 0 else base) + 0.2 * (y[t - 2] if t - 2 >= 0 else base)
        exo = 0.02 * (pm25[t - 4] if t - 4 >= 0 else pm25[0]) + 0.01 * (so2[t - 7] if t - 7 >= 0 else so2[0])
        noise = rng.normal(0, 2)
        y[t] = base + (ar - base) + exo + noise

    df = pd.DataFrame({
        "date": dates.astype(str),
        "AQI": aqi,
        "PM2.5": pm25,
        "PM10": pm10,
        "NO2": no2,
        "SO2": so2,
        "CO": co,
        "O3": o3,
        "temperature": temperature,
        "humidity": humidity,
        "wind_speed": wind_speed,
        "precipitation": precipitation,
        "respiratory_admissions": np.round(np.clip(y, 0, None), 0),
    })
    return df


def load_processed_or_synthetic(path: Path | None = None) -> pd.DataFrame:
    path = path or PCMCI_READY_CSV
    if path.exists():
        df = load_csv(path)
        return df
    # fallback
    df = make_synthetic_air_quality(n=3000, seed=42)
    return df


def ensure_numeric_timeseries(
    df: pd.DataFrame,
    date_col: str = "date",
    drop_cols: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    - Drops date column (if present)
    - Coerces all remaining columns to numeric
    - Drops rows with NaNs introduced by coercion
    """
    out = df.copy()

    # drop date column if present
    if date_col in out.columns:
        out = out.drop(columns=[date_col])

    # optionally drop other columns
    if drop_cols:
        cols_to_drop = [c for c in drop_cols if c in out.columns]
        if cols_to_drop:
            out = out.drop(columns=cols_to_drop)

    # coerce to numeric
    for c in out.columns:
        out[c] = pd.to_numeric(out[c], errors="coerce")

    # drop rows with missing values
    out = out.dropna().reset_index(drop=True)
    return out
