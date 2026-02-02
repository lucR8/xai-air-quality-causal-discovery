# src/forecasting.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge


# ============================================================
# Result container
# ============================================================

@dataclass(frozen=True)
class ForecastResult:
    pred_df: pd.DataFrame
    models: dict[str, Any]


# ============================================================
# Lagged dataset
# ============================================================

def make_lagged_dataset(
    df: pd.DataFrame,
    target: str,
    max_lag: int,
    extra_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    Build a supervised lagged dataset (1-step ahead forecasting).

    Input:
      - df: raw time series dataframe (can include non-numeric columns)
      - target: column name to predict
      - max_lag: maximum lag to include for target and extra_cols
      - extra_cols: additional predictors to include (each lagged 1..max_lag)

    Output columns:
      - t       : index AFTER dropna (for walk-forward)
      - orig_t  : index BEFORE dropna (for anomaly explanation / mapping)
      - true    : target at time t
      - <var>_lagk : lagged features

    Notes:
      - This function keeps only numeric columns.
      - NaN/inf are handled via ffill/bfill before lagging, then rows with lag NaNs are dropped.
    """
    if max_lag < 1:
        raise ValueError("max_lag must be >= 1")
    if target not in df.columns:
        raise KeyError(f"Target '{target}' not found in df columns.")

    # numeric only
    num = df.select_dtypes(include=[np.number]).copy()

    # build column list (target + extra)
    cols = [target]
    if extra_cols:
        cols += [c for c in extra_cols if c in num.columns and c != target]
    cols = list(dict.fromkeys(cols))  # preserve order + unique
    num = num[cols].copy()

    # sanitize
    num = num.replace([np.inf, -np.inf], np.nan)
    num = num.ffill().bfill()

    blocks: list[pd.DataFrame] = []

    # true target at time t
    blocks.append(pd.DataFrame({"true": num[target]}))

    # target lags
    for k in range(1, max_lag + 1):
        blocks.append(pd.DataFrame({f"{target}_lag{k}": num[target].shift(k)}))

    # extra_cols lags
    if extra_cols:
        for col in extra_cols:
            if col == target or col not in num.columns:
                continue
            for k in range(1, max_lag + 1):
                blocks.append(pd.DataFrame({f"{col}_lag{k}": num[col].shift(k)}))

    out = pd.concat(blocks, axis=1)

    # keep original row id BEFORE dropping NaNs (useful for explanations)
    out.insert(0, "orig_t", np.arange(len(out), dtype=int))

    # drop rows that have missing lag values, then reset
    out = out.dropna().reset_index(drop=True)
    out.insert(0, "t", np.arange(len(out), dtype=int))

    return out


# ============================================================
# PCMCI parents selection
# ============================================================

def _load_pcmci_parent_names(
    df_columns: Iterable[str],
    target: str,
    max_lag: int,
    parents_json_path: Path | str,
) -> list[str]:
    """
    Load PCMCI parents file (JSON) and return unique parent variable names
    that appear with lag in [1, max_lag] and exist in df_columns.
    """
    path = Path(parents_json_path)
    data = json.loads(path.read_text(encoding="utf-8"))

    if target not in data:
        raise KeyError(f"Target '{target}' not found in parents file: {path}")

    parents = data[target]
    if not isinstance(parents, list):
        raise ValueError(f"Invalid parents format for target '{target}' in {path}: expected list")

    df_cols = set(df_columns)
    names: set[str] = set()

    for item in parents:
        # expected: {"parent": "<name>", "lag": <int>, ...}
        if not isinstance(item, dict):
            continue
        p = item.get("parent")
        lag = item.get("lag", 0)

        if not isinstance(p, str):
            continue
        try:
            lag_i = int(lag)
        except Exception:
            continue

        if 1 <= lag_i <= max_lag and p in df_cols and p != target:
            names.add(p)

    return sorted(names)


def select_features_from_pcmci_parents(
    df: pd.DataFrame,
    target: str,
    max_lag: int,
    parents_path: Path | str | None = None,
    parents_json_path: Path | str | None = None,
) -> pd.DataFrame:
    """
    Backward-compatible helper:
    Returns df restricted to [target] + [parent variable columns].

    IMPORTANT:
    - This does NOT create lagged features. To build a supervised dataset,
      use make_lagged_dataset(..., extra_cols=parents).
    """
    path = parents_path or parents_json_path
    if path is None:
        raise ValueError("Either parents_path or parents_json_path must be provided.")

    num = df.select_dtypes(include=[np.number]).copy()
    if target not in num.columns:
        raise KeyError(f"Target '{target}' not found among numeric columns.")

    parent_names = _load_pcmci_parent_names(
        df_columns=num.columns,
        target=target,
        max_lag=max_lag,
        parents_json_path=Path(path),
    )

    return num[[target] + parent_names].copy()


def get_pcmci_parent_cols(
    df: pd.DataFrame,
    target: str,
    max_lag: int,
    parents_json_path: Path | str,
) -> list[str]:
    """
    Preferred helper for forecasting pipelines:
    returns list of parent variable names (not lagged),
    so you can call make_lagged_dataset(df, target, max_lag, extra_cols=parents).
    """
    num = df.select_dtypes(include=[np.number]).copy()
    if target not in num.columns:
        raise KeyError(f"Target '{target}' not found among numeric columns.")
    return _load_pcmci_parent_names(num.columns, target, max_lag, parents_json_path)


# ============================================================
# Walk-forward forecasting
# ============================================================

def walk_forward_predict(
    ds: pd.DataFrame,
    target: str = "true",
    ridge_alpha: float = 1.0,
    test_frac: float = 0.25,
    min_train: int = 20,
    min_test: int = 5,
) -> ForecastResult:
    """
    Walk-forward forecasting:
      for i in [split..n-1]:
         fit models on rows [:i], predict row i

    ds must contain:
      - target column (default 'true')
      - optional 't'/'orig_t'
      - feature columns
    """
    if target not in ds.columns:
        raise KeyError(f"'{target}' not in dataset columns.")

    # Features are everything except bookkeeping columns and target
    X_cols = [c for c in ds.columns if c not in (target, "t", "orig_t")]
    if not X_cols:
        raise ValueError("No feature columns found in ds (after excluding target/t/orig_t).")

    clean = ds.copy()

    # safe numeric coercion
    for c in X_cols + [target]:
        clean[c] = pd.to_numeric(clean[c], errors="coerce")

    # keep t/orig_t if present, but ensure they exist if missing
    if "t" not in clean.columns:
        clean.insert(0, "t", np.arange(len(clean), dtype=int))
    if "orig_t" not in clean.columns:
        clean.insert(1, "orig_t", np.arange(len(clean), dtype=int))

    clean = clean.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    n = len(clean)

    # realistic constraint for short series
    min_rows = max(min_train + min_test, 25)
    if n < min_rows:
        raise ValueError(
            f"Not enough rows for forecasting after cleaning: n={n}, min_rows={min_rows}. "
            "Reduce max_lag and/or number of predictors."
        )

    # split
    split = int((1.0 - float(test_frac)) * n)
    split = max(split, min_train)

    # ensure min_test points
    if n - split < min_test:
        split = max(min_train, n - min_test)

    lr = LinearRegression()
    ridge = Ridge(alpha=float(ridge_alpha))

    preds_lr: list[float] = []
    preds_rg: list[float] = []
    trues: list[float] = []
    ts: list[int] = []

    for i in range(split, n):
        train = clean.iloc[:i]
        test = clean.iloc[[i]]

        Xtr = train[X_cols].to_numpy(dtype=float)
        ytr = train[target].to_numpy(dtype=float)
        Xte = test[X_cols].to_numpy(dtype=float)
        yte = float(test[target].iloc[0])

        lr.fit(Xtr, ytr)
        ridge.fit(Xtr, ytr)

        preds_lr.append(float(lr.predict(Xte)[0]))
        preds_rg.append(float(ridge.predict(Xte)[0]))
        trues.append(yte)
        ts.append(int(test["t"].iloc[0]))

    out = pd.DataFrame(
        {
            "t": ts,
            "true": trues,
            "pred__LinearRegression": preds_lr,
            f"pred__Ridge(alpha={float(ridge_alpha)})": preds_rg,
        }
    )

    # models returned are the last fitted instances (useful for inspection)
    models = {
        "LinearRegression": lr,
        f"Ridge(alpha={float(ridge_alpha)})": ridge,
    }

    return ForecastResult(pred_df=out, models=models)
