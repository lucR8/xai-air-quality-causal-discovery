# src/metrics.py
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error


def compute_rmse_mae(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mse = mean_squared_error(y_true, y_pred)  # no squared arg (robust)
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"RMSE": rmse, "MAE": mae}


def compute_nmae_nstd(y_true, y_pred, eps: float = 1e-12) -> dict[str, float]:
    """
    TP-style normalized metrics:
    - NMAE = MAE / (range(y_true) + eps)
    - NSTD = std(residuals) / (range(y_true) + eps)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    resid = y_true - y_pred
    value_range = float(np.max(y_true) - np.min(y_true))

    nmae = float(np.mean(np.abs(resid)) / (value_range + eps))
    nstd = float(np.std(resid) / (value_range + eps))
    return {"NMAE": nmae, "NSTD": nstd}


def compute_all_metrics(y_true, y_pred) -> dict[str, float]:
    out: dict[str, float] = {}
    out.update(compute_rmse_mae(y_true, y_pred))
    out.update(compute_nmae_nstd(y_true, y_pred))
    return out
