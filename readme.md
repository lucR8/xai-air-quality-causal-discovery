# XAI Air Quality – Causal Discovery, Forecasting & Anomaly Detection

## Overview

This repository implements a **complete, end‑to‑end Explainable AI (XAI) pipeline** for multivariate time‑series analysis, with a focus on **air quality, meteorological variables, and public health outcomes (respiratory admissions)**.

The project is designed to be:
- **Scientifically rigorous** (causal discovery with PCMCI)
- **Interpretable by design** (explicit causal graphs, rolling coefficients)
- **Operational / plug‑and‑play** (CLI‑driven pipeline, reproducible artifacts)

The pipeline covers **four main stages**:
1. Data preprocessing
2. Causal discovery (PCMCI)
3. Causal‑aware forecasting
4. Causal anomaly detection

All steps are reproducible from the command line and produce versioned artifacts (CSV, JSON, figures).

---

## Repository Structure

```
.
├── data/
│   ├── raw/                         # Raw input data (air quality, weather, health)
│   └── processed/                   # Cleaned and transformed datasets
│       └── causal_artifacts/
│           ├── pcmci/                # Causal discovery outputs
│           ├── forecast/             # Forecasting metrics and predictions
│           └── anomaly_detection/    # Anomaly scores and explanations
│
├── results/
│   └── figures/                     # All generated plots (graphs, forecasts, anomalies)
│
├── src/
│   ├── cli/                         # Command‑line entry points
│   │   ├── run_preprocess.py
│   │   ├── run_pcmci.py
│   │   ├── run_forecast.py
│   │   └── run_anomaly.py
│   │
│   ├── preprocess.py                # Data cleaning and PCMCI‑ready formatting
│   ├── io.py                        # Data loading, saving, and validation utilities
│   ├── metrics.py                   # Forecasting and error metrics
│   ├── causal.py                    # PCMCI wrapper and graph extraction
│   ├── forecast.py                  # AR and AR+PCMCI forecasting models
│   ├── anomaly.py                   # Causal anomaly detection logic
│   ├── config.py                    # Centralized project configuration
│   └── utils.py                     # Shared helper functions
│
├── notebooks/                       # Exploratory and explanatory notebooks
├── environment.yml                  # Conda environment specification
├── README.md                        # This file
└── .gitignore
```

---

## Pipeline – Conceptual Overview

### 1. Preprocessing

**Goal:** transform heterogeneous raw time‑series into a clean, numeric, aligned dataset suitable for causal discovery.

Key steps:
- Date parsing and indexing
- Variable selection
- Missing value handling
- Conversion to fully numeric time‑series
- Lag‑ready formatting for PCMCI

**Entry point:**
```bash
python -m src.cli.run_preprocess
```

**Main outputs:**
- `data/processed/air_quality_pcmci_ready.csv`

---

### 2. Causal Discovery (PCMCI)

**Goal:** identify **directed, time‑lagged causal relationships** between variables.

We use the **PCMCI algorithm** (from Tigramite), which combines:
- PC‑style conditional independence testing (lag selection)
- MCI (Momentary Conditional Independence) for causal validation

#### Key features
- Supports **automatic estimation of tau_max** (maximum lag)
- Optional **FDR correction** to control false discoveries
- Outputs both raw and corrected causal graphs

**Entry point:**
```bash
python -m src.cli.run_pcmci --tau-max auto
```

**Produced artifacts:**
- `pcmci_parents_uncorrected.json`
- `pcmci_parents_fdr.json`
- `pcmci_run_meta.json` (parameters, tau_max used)
- Causal graphs (PNG):
  - `pcmci_graph_uncorrected.png`
  - `pcmci_graph_fdr.png`

These graphs represent **interpretable causal structures** rather than black‑box correlations.

---

### 3. Causal‑Aware Forecasting

**Goal:** evaluate whether causal information improves time‑series forecasting.

We compare:
- **AR‑only models** (autoregressive baseline)
- **AR + PCMCI parents** (causal‑augmented models)

Models implemented:
- Linear Regression
- Ridge Regression

Forecasting strategy:
- 1‑step‑ahead **walk‑forward validation**

**Entry point:**
```bash
python -m src.cli.run_forecast
```

**Produced artifacts:**
- `forecast_metrics.csv` (NMAE, NSTD)
- Forecast time‑series plot
- Scatter plots (true vs predicted):
  - AR + PCMCI (FDR / uncorrected)
  - Linear & Ridge variants

Interpretation:
- Causal predictors stabilize mean‑level forecasts
- Extreme events remain difficult to predict (latent drivers)

---

### 4. Causal Anomaly Detection

**Goal:** detect **structural changes in causal mechanisms**, not just outliers.

Methodology:
- Use causal‑augmented regression as a baseline model
- Track prediction errors and coefficient drift
- Compute anomaly scores over time
- Flag extreme deviations using percentile‑based thresholds

Additionally, we compute **rolling regression coefficients**, enabling:
- Detection of **non‑stationary causal effects**
- Identification of which causal links change over time

**Entry point:**
```bash
python -m src.cli.run_anomaly
```

**Produced artifacts:**
- `anomaly_scores.csv`
- `baseline_coefficients.csv`
- `rolling_coefficients.csv`
- `top_anomalies_explanations.json`
- Figures:
  - Anomaly score over time
  - Rolling coefficient trajectories

---

## Key Scientific Takeaways

- Automatic tau_max estimation improves **parsimony and interpretability**
- FDR correction is essential to avoid spurious causal claims
- Causal features stabilize forecasts but do not fully explain extreme events
- Rolling coefficients reveal **time‑varying causal dynamics**
- Anomalies correspond to **structural regime changes**, not simple noise

---

## Notebooks (Exploration & Experimental Analysis)

The `notebooks/` directory contains exploratory and experimental work used to:
- understand the dataset,
- test assumptions,
- compare causal discovery algorithms,
- validate modeling choices before building the final pipeline.

These notebooks are **not required** to run the main pipeline, but they document the scientific reasoning behind the project.

### Notebook overview

- `00_setup.ipynb`  
  Environment checks and library imports.

- `01_eda_and_cleaning.ipynb`  
  Exploratory data analysis, missing values, trends, and basic statistics.

- `02_preprocessing_and_assumptions.ipynb`  
  Stationarity checks, normalization, lag assumptions.

- `03_pcmci_causal_discovery.ipynb`  
  Core PCMCI causal discovery experiments and visualization.

- `04_interpretation_and_xai.ipynb`  
  Interpretation of causal links and health-related insights.

- `05_forecasting_baseline.ipynb`  
  Baseline autoregressive forecasting models.

- `06_alternative_causal_discovery_algorithms.ipynb`  
  Experiments with Granger causality and LiNGAM (comparison with PCMCI).

- `07_causal_forecasting.ipynb`  
  Forecasting using causal parents identified by PCMCI.

- `08_anomaly_detection_pcmci.ipynb`  
  Anomaly detection based on deviations of causal mechanisms.

---

## Reproducibility

### Environments

This project uses a single Conda environment for the production pipeline (`src/`):

- `environment.yml`: main environment used to run preprocessing, causal discovery, forecasting and anomaly detection.

The notebooks were developed using similar dependencies; no additional environment is required to run them.

Create the environment:
```bash
conda env create -f environment.yml
conda activate xai-air-pcmci
```

Run the full pipeline:
```bash
python -m src.cli.run_preprocess
python -m src.cli.run_pcmci --tau-max auto
python -m src.cli.run_forecast
python -m src.cli.run_anomaly
```

All outputs are written to `data/processed/` and `results/figures/`.

---

## Author

Luc Renaud  
Explainable AI – Final Project

