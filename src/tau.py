# src/tau.py
from __future__ import annotations

import numpy as np


def estimate_tau_max_fft(
    series: np.ndarray,
    *,
    max_tau: int = 10,
    fallback: int = 7,
    min_tau: int = 1,
) -> int:
    """
    Estimate tau_max from the dominant frequency (FFT), as in the lab template.

    Notes:
    - Works best if the series has a clear periodic component.
    - If spectrum is noisy / dominant freq ~ 0, returns fallback.
    """
    x = np.asarray(series, dtype=float)
    x = x - np.nanmean(x)

    n = len(x)
    if n < 16:
        return int(np.clip(fallback, min_tau, max_tau))

    # FFT
    fft = np.fft.fft(x)
    freqs = np.fft.fftfreq(n)

    # Remove DC component
    fft[0] = 0

    dom_idx = int(np.argmax(np.abs(fft)))
    dom_freq = float(abs(freqs[dom_idx]))

    if dom_freq == 0.0 or np.isclose(dom_freq, 0.0):
        return int(np.clip(fallback, min_tau, max_tau))

    tau = int(round(1.0 / dom_freq))
    tau = int(np.clip(tau, min_tau, max_tau))
    return tau
