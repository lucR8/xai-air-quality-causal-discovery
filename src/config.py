# src/config.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class ProjectConfig:
    # Causal discovery defaults
    tau_min: int = 1
    pc_alpha: float = 0.05  # single alpha for CLI simplicity

    # Forecasting defaults
    test_frac: float = 0.3
    target: str = "respiratory_admissions"

    # IO defaults
    date_col: str = "date"  # dropped if present


CFG = ProjectConfig()

DATASETS: dict[str, dict[str, Any]] = {
    "air-quality": {
        "raw": "data/raw/air_quality_health_dataset.csv",
        "date_col": "date",
        "target": "respiratory_admissions",
        "drop_cols": [],
        "categorical_cols": [],
    },
    "greek-finance": {
        "raw": "data/raw/greek-finance/financial_sector_s12_quarterly_wide_with_growth_en.csv",
        "date_col": "date",
        "target": "B.1g_yoy",
        "drop_cols": ["year", "quarter", "period"],
        "categorical_cols": ["crisis_label"],
    },
}

FEATURE_SETS: dict[str, dict[str, list[str]]] = {
    "air-quality": {
        "CO": [
            "CO",
            "AQI", "PM2.5", "PM10", "NO2", "O3",
            "temperature", "humidity", "wind_speed", "precipitation",
            "vehicle_count", "industrial_activity", "construction_activity", "mobility_index",
        ],
        "respiratory_admissions": [
            "respiratory_admissions",
            "AQI", "PM2.5", "PM10", "NO2", "SO2", "O3", "CO",
            "temperature", "humidity", "wind_speed", "precipitation",
            "mobility_index", "public_transport_usage", "mask_usage_rate", "lockdown_status",
            # optionnel :
            "hospital_visits", "emergency_visits",
        ],
    }
}
