from __future__ import annotations

import pandas as pd
import numpy as np

from src.io import ensure_numeric_timeseries


def preprocess_for_pcmci(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """
    Minimal preprocessing:
    - enforce numeric
    - keep date column if present (for plotting/time indexing), but models will drop it
    """
    out = ensure_numeric_timeseries(df)
    return out



def aggregate_and_resample(
    df: pd.DataFrame,
    date_col: str = "date",
    region_col: str = "region",
    freq: str = "D",  # "D" (daily) or "W" (weekly)
    count_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    1) Parse + sort by date
    2) Aggregate across regions per day (mean for continuous, sum for count-like cols)
    3) Optional resample to weekly:
       - count_cols summed per week
       - other numeric columns averaged per week
    Returns: numeric-only time series (index is datetime).
    """
    out = df.copy()
    if date_col not in out.columns:
        raise KeyError(f"Missing '{date_col}' column; cannot resample.")

    out[date_col] = pd.to_datetime(out[date_col], errors="coerce")
    out = out.dropna(subset=[date_col]).sort_values(date_col)

    # Keep numeric cols only (but keep date for grouping)
    num_cols = out.select_dtypes(include=[np.number]).columns.tolist()

    # If no count_cols specified, use a safe default if present
    if count_cols is None:
        count_cols = [c for c in ["respiratory_admissions", "hospital_visits", "emergency_visits"] if c in num_cols]
    else:
        count_cols = [c for c in count_cols if c in num_cols]

    # ---- aggregate per day across regions (if region exists)
    if region_col in out.columns:
        agg_map = {c: ("sum" if c in count_cols else "mean") for c in num_cols}
        daily = out.groupby(date_col)[num_cols].agg(agg_map).sort_index()
    else:
        daily = out.set_index(date_col)[num_cols].sort_index()

    # ---- resample
    if freq != "D":
        agg_map = {c: ("sum" if c in count_cols else "mean") for c in daily.columns}
        daily = daily.resample(freq).agg(agg_map)

    # Fill remaining gaps (rare after aggregation)
    daily = daily.replace([np.inf, -np.inf], np.nan).ffill().bfill()

    return daily
