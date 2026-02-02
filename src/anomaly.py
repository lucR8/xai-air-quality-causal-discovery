# src/anomaly.py
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


# ============================================================
# Sanitization
# ============================================================

def _sanitize_dataset(ds: pd.DataFrame, target: str) -> tuple[pd.DataFrame, list[str]]:
    """
    - Remove duplicate columns
    - Ensure target exists
    - Convert features + target to numeric
    - Drop rows with NaNs (strict for anomaly scoring stability)
    Returns:
      clean df, X_cols
    """
    clean = ds.copy()

    # remove duplicate columns
    if clean.columns.duplicated().any():
        clean = clean.loc[:, ~clean.columns.duplicated()].copy()

    if target not in clean.columns:
        raise KeyError(f"Target '{target}' missing from dataset after sanitization.")

    # ensure bookkeeping columns exist
    if "t" not in clean.columns:
        clean.insert(0, "t", np.arange(len(clean), dtype=int))
    if "orig_t" not in clean.columns:
        clean.insert(1, "orig_t", np.arange(len(clean), dtype=int))

    # X cols = features only
    X_cols = [c for c in clean.columns if c not in (target, "t", "orig_t")]

    # numeric coercion safe
    for c in X_cols + [target]:
        col = clean[c]
        if isinstance(col, pd.DataFrame):
            col = col.iloc[:, 0]
        clean[c] = pd.to_numeric(col, errors="coerce")

    clean = clean.replace([np.inf, -np.inf], np.nan)
    before = len(clean)
    clean = clean.dropna(axis=0).reset_index(drop=True)

    clean.attrs["sanitization_dropped_rows"] = int(before - len(clean))
    clean.attrs["clean_rows_kept"] = int(len(clean))

    return clean, X_cols


def fit_linear_model(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> Ridge:
    m = Ridge(alpha=float(alpha))
    m.fit(X, y)
    return m


# ============================================================
# Rolling coefficients
# ============================================================

def rolling_coefficients(
    ds: pd.DataFrame,
    target: str,
    start_index: int,
    window: int,
    alpha: float = 1.0,
) -> pd.DataFrame:
    """
    Fit Ridge on each rolling window and collect coefficients.
    Returns DataFrame with columns: t, orig_t, <features...> (even if empty).
    """
    if window < 2:
        raise ValueError("rolling window must be >= 2")

    X_cols = [c for c in ds.columns if c not in (target, "t", "orig_t")]
    rows: list[dict] = []

    for i in range(start_index, len(ds)):
        left = max(0, i - int(window))
        train = ds.iloc[left:i]

        # permissive threshold for short series
        if len(train) < max(12, window // 5):
            continue

        X = train[X_cols].to_numpy(dtype="float64")
        y = train[target].to_numpy(dtype="float64")

        if not (np.isfinite(X).all() and np.isfinite(y).all()):
            continue

        if X.shape[1] == 0:
            # no features -> no coefficients to track
            row = {
                "t": int(ds["t"].iloc[i]),
                "orig_t": int(ds["orig_t"].iloc[i]),
            }
            rows.append(row)
            continue

        m = fit_linear_model(X, y, alpha=alpha)

        row = {
            "t": int(ds["t"].iloc[i]),
            "orig_t": int(ds["orig_t"].iloc[i]),
        }
        for name, coef in zip(X_cols, m.coef_):
            row[name] = float(coef)
        rows.append(row)

    cols = ["t", "orig_t"] + X_cols
    if not rows:
        return pd.DataFrame(columns=cols)

    return pd.DataFrame(rows, columns=cols)


# ============================================================
# Main scoring
# ============================================================

def compute_anomaly_scores(
    ds: pd.DataFrame,
    target: str,
    monitor_start: int,
    baseline_end: int,
    rolling_window: int,
    alpha: float = 1.0,
    smooth_window: int = 7,   # ✅ daily=7 ; weekly=4 conseillé
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Compute anomaly score:
      score = resid_score + drift_score

    resid_score: robust z-score on |residual| using MAD
    drift_score: z-score of coefficient drift magnitude vs baseline coefficients

    Returns:
      out: dataframe (t, orig_t, true, pred, resid, drift, resid_score, score, score_smooth)
      base_coef: baseline coefficients (Series)
      rolling_df: rolling coefficients dataframe
    """
    clean, X_cols = _sanitize_dataset(ds, target=target)

    kept = int(clean.attrs.get("clean_rows_kept", len(clean)))
    dropped = int(clean.attrs.get("sanitization_dropped_rows", 0))

    if kept < 25:
        warnings.warn(
            f"[anomaly] Very small dataset: kept={kept}, dropped={dropped}. Results may be noisy.",
            RuntimeWarning,
        )

    # clamp indices
    baseline_end = min(int(baseline_end), len(clean))
    monitor_start = min(int(monitor_start), len(clean) - 1)

    if baseline_end <= 5:
        raise ValueError("baseline_end too small after cleaning")
    if monitor_start <= 1:
        raise ValueError("monitor_start too small after cleaning")
    if rolling_window < 5:
        warnings.warn("[anomaly] rolling_window is small; drift may be unstable.", RuntimeWarning)

    # baseline model
    base = clean.iloc[:baseline_end]
    yb = base[target].to_numpy(dtype="float64")

    if len(X_cols) == 0:
        # fallback: intercept-only baseline
        base_mean = float(np.mean(yb))
        base_coef = pd.Series(dtype="float64", name="base_coef")
    else:
        Xb = base[X_cols].to_numpy(dtype="float64")
        base_model = fit_linear_model(Xb, yb, alpha=alpha)
        base_coef = pd.Series(base_model.coef_, index=X_cols, name="base_coef")

    # monitoring walk-forward
    rows: list[dict] = []
    skipped_pred = 0

    for i in range(monitor_start, len(clean)):
        train = clean.iloc[:i]
        test = clean.iloc[[i]]

        y1 = float(test[target].iloc[0])
        t_val = int(test["t"].iloc[0])
        orig_t_val = int(test["orig_t"].iloc[0])

        if len(X_cols) == 0:
            # intercept-only prediction
            pred = float(np.mean(train[target].to_numpy(dtype="float64")))
            resid = y1 - pred
            rows.append({"t": t_val, "orig_t": orig_t_val, "true": y1, "pred": pred, "resid": resid})
            continue

        Xt = train[X_cols].to_numpy(dtype="float64")
        yt = train[target].to_numpy(dtype="float64")
        X1 = test[X_cols].to_numpy(dtype="float64")

        if not (np.isfinite(Xt).all() and np.isfinite(yt).all() and np.isfinite(X1).all() and np.isfinite(y1)):
            skipped_pred += 1
            rows.append({"t": t_val, "orig_t": orig_t_val, "true": y1, "pred": np.nan, "resid": np.nan})
            continue

        m = fit_linear_model(Xt, yt, alpha=alpha)
        pred = float(m.predict(X1)[0])
        resid = y1 - pred
        rows.append({"t": t_val, "orig_t": orig_t_val, "true": y1, "pred": pred, "resid": resid})

    out = pd.DataFrame(rows)

    # rolling coefficients => drift
    rolling_df = rolling_coefficients(clean, target, start_index=monitor_start, window=rolling_window, alpha=alpha)

    if rolling_df.empty or len(X_cols) == 0:
        # no rolling possible or no features => drift = 0
        out["drift"] = 0.0
        coef_df = pd.DataFrame(columns=["t", "orig_t"] + X_cols)
    else:
        coef_df = rolling_df.set_index("t")
        drift_vals: list[float] = []

        for t in out["t"].values:
            if t in coef_df.index:
                cur = coef_df.loc[t, X_cols]
                # ensure Series (can be DataFrame if duplicate t)
                if isinstance(cur, pd.DataFrame):
                    cur = cur.iloc[0]
                drift_vals.append(float(np.linalg.norm((cur - base_coef).to_numpy(dtype="float64"), ord=2)))
            else:
                drift_vals.append(np.nan)

        out["drift"] = pd.Series(drift_vals).interpolate().bfill().ffill()

    # residual score (robust MAD on |resid|)
    resid_abs = np.abs(out["resid"].to_numpy(dtype="float64"))
    resid_abs = resid_abs[np.isfinite(resid_abs)]
    if len(resid_abs) == 0:
        raise ValueError("All residuals are NaN (check features/target).")

    med = float(np.median(resid_abs))
    mad = float(np.median(np.abs(resid_abs - med)) + 1e-12)

    resid_full = np.abs(out["resid"].to_numpy(dtype="float64"))
    resid_score = (resid_full - med) / (1.4826 * mad + 1e-12)
    resid_score = np.where(np.isfinite(resid_score), np.maximum(resid_score, 0.0), np.nan)

    out["resid_score"] = pd.Series(resid_score).interpolate().bfill().ffill().to_numpy(dtype="float64")

    # drift score (z-score, robust to NaNs)
    d = out["drift"].to_numpy(dtype="float64")
    d_mu = float(np.nanmean(d))
    d_sig = float(np.nanstd(d) + 1e-12)
    if d_sig < 1e-10:
        drift_score = np.zeros_like(d)
    else:
        drift_score = np.maximum((d - d_mu) / d_sig, 0.0)

    out["score"] = drift_score + out["resid_score"].to_numpy(dtype="float64")

    # ✅ smooth score for plotting (daily=7, weekly≈4)
    smooth_window = int(max(1, smooth_window))
    out["score_smooth"] = (
        out["score"]
        .rolling(smooth_window, center=True)
        .mean()
        .bfill()
        .ffill()
    )

    # stats
    out.attrs["sanitization_dropped_rows"] = dropped
    out.attrs["monitoring_skipped_predictions"] = skipped_pred
    out.attrs["clean_rows_kept"] = kept

    return out, base_coef, rolling_df


# ============================================================
# Explanation
# ============================================================

def explain_top_anomalies(
    score_df: pd.DataFrame,
    base_coef: pd.Series,
    rolling_coef_df: pd.DataFrame,
    top_k: int = 5,
    top_features: int = 6,
) -> list[dict]:
    """
    Return explanations for top anomalies based on coefficient deltas (rolling - baseline).
    """
    if rolling_coef_df is None or rolling_coef_df.empty or base_coef is None or base_coef.empty:
        ranked = score_df.sort_values("score", ascending=False).head(top_k)
        return [
            {
                "t": int(r["t"]),
                "orig_t": int(r["orig_t"]),
                "score": float(r["score"]),
                "drift": float(r.get("drift", 0.0)),
                "resid_score": float(r.get("resid_score", 0.0)),
                "top_deltas": [],
            }
            for _, r in ranked.iterrows()
        ]

    rolling = rolling_coef_df.set_index("t")
    ranked = score_df.sort_values("score", ascending=False).head(top_k)

    explanations: list[dict] = []
    for _, row in ranked.iterrows():
        t = int(row["t"])
        orig_t = int(row["orig_t"])

        if t not in rolling.index:
            continue

        cur = rolling.loc[t]
        if isinstance(cur, pd.DataFrame):
            cur = cur.iloc[0]

        cur = cur.drop(labels=["orig_t"], errors="ignore")

        # align indices (safety)
        common = [c for c in base_coef.index if c in cur.index]
        if not common:
            continue

        delta = (cur[common] - base_coef[common]).sort_values(
            key=lambda s: np.abs(s),
            ascending=False,
        )

        top = []
        for name in delta.index[:top_features]:
            top.append(
                {
                    "feature": str(name),
                    "delta": float(delta[name]),
                    "cur": float(cur[name]),
                    "base": float(base_coef[name]),
                }
            )

        explanations.append(
            {
                "t": t,
                "orig_t": orig_t,
                "score": float(row["score"]),
                "drift": float(row.get("drift", 0.0)),
                "resid_score": float(row.get("resid_score", 0.0)),
                "top_deltas": top,
            }
        )

    return explanations
