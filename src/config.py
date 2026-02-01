from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

@dataclass(frozen=True)
class ProjectConfig:
    # Data
    target: str = "respiratory_admissions"
    date_col: str = "date"

    # PCMCI
    tau_min: int = 1
    
    # tau_max defaults
    tau_max: Union[int, str, None] = "auto"   # "auto" | int | None
    tau_max_fallback: int = 7       # used if auto fails
    tau_max_cap: int = 10           # max allowed tau in auto estimation
    
    pc_alpha: float = 0.05
    alpha_level_graph: float = 0.05  # for visualization threshold
    fdr_method: str = "fdr_bh"

    # Forecasting (walk-forward)
    ar_lags: tuple[int, ...] = (1, 2, 3)
    train_ratio: float = 0.8
    refit_each_step: bool = True

    # Anomaly detection
    normal_ratio: float = 0.70              # first part is "normal"
    baseline_window_ratio: float = 0.80     # window size inside the normal part
    anomaly_quantile: float = 0.99          # threshold on anomaly score
    rolling_window: int = 200               # rolling coeff estimation window

    # Plotting
    dpi: int = 150


CFG = ProjectConfig()
