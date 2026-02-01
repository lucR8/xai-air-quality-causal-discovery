from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.metrics import compute_nmae_nstd

def fit_linear_model(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> Ridge:
    model = Ridge(alpha=alpha)
    model.fit(X, y)
    return model


def rolling_coefficients(
    ds: pd.DataFrame,
    target: str,
    start_index: int,
    window: int,
    alpha: float = 1.0,
) -> pd.DataFrame:
    """
    Fit Ridge on each rolling window and collect coefficients.
    """
    X_cols = [c for c in ds.columns if c != target]
    coefs = []
    idxs = []

    for t in range(start_index, len(ds)):
        left = max(0, t - window)
        train = ds.iloc[left:t]
        if len(train) < max(30, window // 4):
            continue

        X = train[X_cols].values
        y = train[target].values
        m = fit_linear_model(X, y, alpha=alpha)

        coefs.append(m.coef_.astype(float))
        idxs.append(t)

    coef_df = pd.DataFrame(coefs, columns=X_cols)
    coef_df.insert(0, "t", idxs)
    return coef_df


def compute_anomaly_scores(
    ds: pd.DataFrame,
    target: str,
    monitor_start: int,
    baseline_end: int,
    rolling_window: int,
    alpha: float = 1.0,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    - baseline coefficients: fit on ds[0:baseline_end]
    - monitoring: rolling coefficients + residuals
    """
    X_cols = [c for c in ds.columns if c != target]

    # baseline model (reference)
    base = ds.iloc[:baseline_end]
    Xb, yb = base[X_cols].values, base[target].values
    base_model = fit_linear_model(Xb, yb, alpha=alpha)
    base_coef = pd.Series(base_model.coef_, index=X_cols)

    # monitoring predictions + residuals with expanding window (or fixed refit style)
    # here: for each t, refit on all past (simple & consistent with your walk-forward)
    rows = []
    for t in range(monitor_start, len(ds)):
        train = ds.iloc[:t]
        test = ds.iloc[[t]]

        Xt = train[X_cols].values
        yt = train[target].values
        X1 = test[X_cols].values
        y1 = float(test[target].values[0])

        m = fit_linear_model(Xt, yt, alpha=alpha)
        pred = float(m.predict(X1)[0])
        resid = y1 - pred

        rows.append({"t": t, "true": y1, "pred": pred, "resid": resid})

    out = pd.DataFrame(rows)

    # rolling coeffs to estimate drift locally
    coef_df = rolling_coefficients(ds, target, start_index=monitor_start, window=rolling_window, alpha=alpha)
    coef_df = coef_df.set_index("t")

    # align drift with monitoring rows
    drift_vals = []
    for t in out["t"].values:
        if t in coef_df.index:
            cur = coef_df.loc[t]
            drift = float(np.linalg.norm((cur - base_coef).values, ord=2))
        else:
            drift = np.nan
        drift_vals.append(drift)
    out["drift"] = drift_vals
    out["drift"] = out["drift"].interpolate().bfill().ffill()

    # residual score: robust scaling via MAD-ish
    resid_abs = np.abs(out["resid"].values)
    med = np.median(resid_abs)
    mad = np.median(np.abs(resid_abs - med)) + 1e-12
    resid_score = (resid_abs - med) / (1.4826 * mad + 1e-12)
    resid_score = np.maximum(resid_score, 0.0)
    out["resid_score"] = resid_score

    # combine: normalize drift to comparable scale (z-like on monitoring)
    d = out["drift"].values
    d_mu, d_sig = float(np.mean(d)), float(np.std(d) + 1e-12)
    drift_score = np.maximum((d - d_mu) / d_sig, 0.0)

    out["score"] = drift_score + out["resid_score"].values

    return out, base_coef, coef_df.reset_index()


def explain_top_anomalies(
    score_df: pd.DataFrame,
    base_coef: pd.Series,
    rolling_coef_df: pd.DataFrame,
    top_k: int = 5,
    top_features: int = 6,
) -> list[dict]:
    """
    For each top anomaly, show which coefficients moved the most.
    """
    rolling = rolling_coef_df.set_index("t")
    ranked = score_df.sort_values("score", ascending=False).head(top_k)

    explanations = []
    for _, row in ranked.iterrows():
        t = int(row["t"])
        if t not in rolling.index:
            continue
        cur = rolling.loc[t].drop(labels=[], errors="ignore")
        # cur contains X_cols columns
        delta = (cur - base_coef).sort_values(key=lambda s: np.abs(s), ascending=False)

        top = []
        for name in delta.index[:top_features]:
            top.append({
                "feature": name,
                "delta": float(delta[name]),
                "cur": float(cur[name]),
                "base": float(base_coef[name]),
            })

        explanations.append({
            "t": t,
            "score": float(row["score"]),
            "drift": float(row["drift"]),
            "resid_score": float(row["resid_score"]),
            "top_deltas": top,
        })

    return explanations
