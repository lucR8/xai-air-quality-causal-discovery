from __future__ import annotations

import pandas as pd

from src.io import ensure_numeric_timeseries


def preprocess_for_pcmci(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """
    Minimal preprocessing:
    - enforce numeric
    - keep date column if present (for plotting/time indexing), but models will drop it
    """
    out = ensure_numeric_timeseries(df)
    return out
