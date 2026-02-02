# src/tau.py
from __future__ import annotations

import numpy as np
import pandas as pd


def _as_2d_numeric_array(x: object) -> np.ndarray:
    if isinstance(x, pd.DataFrame):
        return x.select_dtypes(include=[np.number]).to_numpy(copy=True)
    if isinstance(x, np.ndarray):
        return x.reshape(-1, 1) if x.ndim == 1 else x
    arr = np.asarray(list(x), dtype=float).reshape(-1, 1)
    return arr


def estimate_tau_max_fft(
    data: object,
    fallback: int = 7,
    max_tau: int = 14,
    verbose: bool = False,
    cap: int | None = None,  # alias
) -> int:
    if cap is not None:
        max_tau = cap

    arr = _as_2d_numeric_array(data)

    if arr.shape[0] < 16 or arr.shape[1] == 0:
        if verbose:
            print(f"[tau_max] fallback={fallback} (too few samples/cols)")
        return int(fallback)

    dom_periods: list[float] = []

    for j in range(arr.shape[1]):
        x = arr[:, j].astype(float)
        x = x[np.isfinite(x)]
        if x.size < 16 or np.nanstd(x) < 1e-12:
            continue

        x = x - np.nanmean(x)
        w = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(x.size, d=1.0)
        mags = np.abs(w)

        if freqs.size <= 1:
            continue
        freqs = freqs[1:]
        mags = mags[1:]

        idx = int(np.argmax(mags))
        f = float(freqs[idx])
        if f <= 0:
            continue

        period = 1.0 / f
        if np.isfinite(period) and period > 0:
            dom_periods.append(period)

    if not dom_periods:
        if verbose:
            print(f"[tau_max] fallback={fallback} (no usable FFT peaks)")
        return int(fallback)

    median_period = float(np.median(dom_periods))
    est = int(np.clip(round(median_period), 1, max_tau))

    if verbose:
        print(f"[tau_max] auto-estimated from FFT: {est} (fallback={fallback}, cap={max_tau})")

    return est
