# src/io.py
from __future__ import annotations

import pandas as pd


def ensure_numeric_timeseries(df: pd.DataFrame, date_col: str | None = None) -> pd.DataFrame:
    """
    Ensure a clean numeric time series for PCMCI / forecasting.

    - Optionally parse and drop a date column
    - Keep only numeric columns
    - Forward-fill then zero-fill remaining NaNs

    Parameters
    ----------
    df : pd.DataFrame
    date_col : str | None
        Name of the date column to parse and drop

    Returns
    -------
    pd.DataFrame
    """
    out = df.copy()

    # Handle date column if provided
    if date_col is not None and date_col in out.columns:
        out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
        out = out.sort_values(date_col)
        out = out.drop(columns=[date_col])

    # Keep numeric only
    out = out.select_dtypes(include="number")

    # Fill missing values
    out = out.ffill().fillna(0.0)

    return out
