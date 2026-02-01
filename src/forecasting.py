from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge

from src.metrics import compute_all_metrics


def make_lagged_dataset(
    df: pd.DataFrame,
    target: str,
    ar_lags: Iterable[int],
    parents: list[tuple[str, int]] | None = None,
) -> pd.DataFrame:
    """
    Build lagged regression table:
    y(t) as target column
    plus AR lags y(t-k)
    plus parent lags X(t-l)
    """
    parents = parents or []
    out = pd.DataFrame({target: df[target].astype(float).values})

    # AR lags
    for k in ar_lags:
        out[f"{target}_lag{k}"] = df[target].shift(k)

    # parents
    for var, lag in parents:
        out[f"{var}_lag{lag}"] = df[var].shift(lag)

    out = out.dropna().reset_index(drop=True)
    return out


def build_policy_dataset_aligned(
    df: pd.DataFrame,
    target: str,
    ar_lags: list[int],
    parents_list: list[list[tuple[str, int]]],
    train_ratio: float,
):
    """
    Enforce identical starting index across policies (same max lag).
    Returns a closure make_ds(parents) -> (dataset, split_index)
    """
    max_parent_lag = 0
    for parents in parents_list:
        if parents:
            max_parent_lag = max(max_parent_lag, max(lag for _, lag in parents))
    global_max_lag = max(max(ar_lags), max_parent_lag)

    def make_ds(parents: list[tuple[str, int]]):
        ds = make_lagged_dataset(df, target, ar_lags, parents=parents)
        # enforce same start time across policies
        ds = ds.iloc[global_max_lag:].dropna().reset_index(drop=True)
        split_index = int(len(ds) * train_ratio)
        return ds, split_index

    return make_ds


def walk_forward_predict(
    ds: pd.DataFrame,
    target: str,
    split_index: int,
    model,
    refit_each_step: bool = True,
) -> pd.DataFrame:
    X_cols = [c for c in ds.columns if c != target]
    y_true, y_pred = [], []

    for t in range(split_index, len(ds)):
        train_slice = ds.iloc[:t]
        test_row = ds.iloc[[t]]

        X_train = train_slice[X_cols].values
        y_train = train_slice[target].values
        X_test = test_row[X_cols].values

        if refit_each_step:
            model.fit(X_train, y_train)

        pred = float(model.predict(X_test)[0])
        y_true.append(float(test_row[target].values[0]))
        y_pred.append(pred)

    return pd.DataFrame({"y_true": y_true, "y_pred": y_pred})


def evaluate_forecast(out_df):
    return compute_all_metrics(out_df["y_true"].values, out_df["y_pred"].values)


def make_models():
    return {
        "LinearRegression": LinearRegression(),
        "Ridge(alpha=1.0)": Ridge(alpha=1.0),
    }
