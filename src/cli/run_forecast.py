# src/cli/run_forecast.py
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import CFG, DATASETS
from src.forecasting import (
    make_lagged_dataset,
    select_features_from_pcmci_parents,
    walk_forward_predict,
)
from src.io import ensure_numeric_timeseries
from src.metrics import compute_all_metrics  # <-- use NMAE/NSTD too
from src.paths import artifacts_dir, figures_dir, processed_dir, ensure_dirs
from src.tau import estimate_tau_max_fft


# ======================
# Plot helpers
# ======================

def _plot_timeseries(df: pd.DataFrame, pred_col: str, title: str, out_path: Path) -> None:
    plt.figure(figsize=(9, 4))

    # raw
    plt.plot(df["t"], df["true"], alpha=0.35, label="true (raw)")
    plt.plot(df["t"], df[pred_col], alpha=0.35, label="pred (raw)")

    # smooth (visual only)
    true_s = df["true"].rolling(7, center=True).mean()
    pred_s = df[pred_col].rolling(7, center=True).mean()

    plt.plot(df["t"], true_s, linewidth=2.0, label="true (smooth)")
    plt.plot(df["t"], pred_s, linewidth=2.0, label="pred (smooth)")

    plt.title(title)
    plt.xlabel("t")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def _scatter(df: pd.DataFrame, pred_col: str, title: str, metrics: dict, out_path: Path) -> None:
    plt.figure(figsize=(4.8, 4.8))

    x = df["true"].values
    y = df[pred_col].values

    plt.scatter(x, y, alpha=0.45, s=28)

    lo = float(min(x.min(), y.min()))
    hi = float(max(x.max(), y.max()))
    plt.plot([lo, hi], [lo, hi], "k--", alpha=0.7)

    plt.xlabel("true")
    plt.ylabel("pred")

    # Show both absolute + normalized metrics
    mae = metrics.get("MAE", float("nan"))
    rmse = metrics.get("RMSE", float("nan"))
    nmae = metrics.get("NMAE", float("nan"))
    nstd = metrics.get("NSTD", float("nan"))

    plt.title(
        f"{title}\n"
        f"MAE={mae:.3f}  RMSE={rmse:.3f}\n"
        f"NMAE={nmae:.3f}  NSTD={nstd:.3f}  (n={len(x)})"
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


# ======================
# Main
# ======================

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="air-quality", choices=list(DATASETS.keys()))
    p.add_argument("--target", type=str, default=None)
    p.add_argument("--use-fdr", action="store_true")

    p.add_argument("--max-lag", type=str, default="auto")
    p.add_argument("--fft-fallback", type=int, default=7)
    p.add_argument("--fft-max-tau", type=int, default=14)

    p.add_argument("--test-frac", type=float, default=CFG.test_frac)
    p.add_argument("--ridge-alpha", type=float, default=1.0)
    args = p.parse_args()

    dataset = args.dataset
    ensure_dirs(dataset)

    # Resolve target
    target = args.target or DATASETS.get(dataset, {}).get("target", CFG.target)

    # ----------------------
    # Load data (target-specific preprocessed file)
    # ----------------------
    in_csv = processed_dir(dataset) / f"{dataset}__pcmci_ready__{target}.csv"
    if not in_csv.exists():
        # Backward-compat fallback (old filename)
        fallback = processed_dir(dataset) / f"{dataset}__pcmci_ready.csv"
        if fallback.exists():
            in_csv = fallback
        else:
            raise FileNotFoundError(
                f"Missing preprocessed file.\nTried:\n- {processed_dir(dataset) / f'{dataset}__pcmci_ready__{target}.csv'}\n"
                f"- {fallback}\n"
                f"Tip: run preprocess:\n"
                f"  python -m src.cli.run_preprocess --dataset {dataset} --target {target}\n"
            )

    df = pd.read_csv(in_csv)
    date_col = DATASETS.get(dataset, {}).get("date_col", CFG.date_col)
    df = ensure_numeric_timeseries(df, date_col=date_col)

    if target not in df.columns:
        raise KeyError(f"Target '{target}' not in columns. Available: {list(df.columns)}")

    # ----------------------
    # Max lag
    # ----------------------
    max_lag = (
        estimate_tau_max_fft(df, fallback=args.fft_fallback, max_tau=args.fft_max_tau, verbose=True)
        if args.max_lag.lower() == "auto"
        else int(args.max_lag)
    )

    # ----------------------
    # PCMCI parents
    # ----------------------
    pcmci_dir = artifacts_dir(dataset) / "pcmci"
    parents_path = pcmci_dir / (
        "pcmci_parents_fdr.json" if args.use_fdr else "pcmci_parents_uncorrected.json"
    )

    # ----------------------
    # Build datasets
    # ----------------------
    ds_ar = make_lagged_dataset(df, target=target, max_lag=max_lag, extra_cols=None)

    reduced = select_features_from_pcmci_parents(
        df, parents_path=parents_path, target=target, max_lag=max_lag
    )
    extra_cols = [c for c in reduced.columns if c != target]

    ds_pcmci = make_lagged_dataset(df, target=target, max_lag=max_lag, extra_cols=extra_cols)

    experiments = [
        ("AR-only", ds_ar),
        (f"AR_+_PCMCI_({'FDR' if args.use_fdr else 'uncorrected'})", ds_pcmci),
    ]

    # ----------------------
    # Output dirs
    # ----------------------
    out_dir = artifacts_dir(dataset) / "forecast"
    fdir = figures_dir(dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []

    # ----------------------
    # Run experiments
    # ----------------------
    for exp_name, ds in experiments:
        res = walk_forward_predict(
            ds,
            target="true",
            test_frac=args.test_frac,
            ridge_alpha=args.ridge_alpha,
        )

        out_df = res.pred_df
        pred_cols = [c for c in out_df.columns if c.startswith("pred__")]
        if not pred_cols:
            raise RuntimeError(f"No prediction columns found for experiment '{exp_name}'.")

        n = len(out_df)
        test_n = max(1, int(args.test_frac * n))
        test_df = out_df.iloc[-test_n:].copy()

        for pred_col in pred_cols:
            model_name = pred_col.replace("pred__", "")

            metrics = compute_all_metrics(
                test_df["true"].values.astype(float),
                test_df[pred_col].values.astype(float),
            )

            fig_sc = fdir / f"scatter__{dataset}__{target}__{exp_name}__{model_name}.png"
            _scatter(test_df, pred_col, f"{dataset} — {target} — {exp_name} — {model_name}", metrics, fig_sc)

            all_rows.append(
                dict(dataset=dataset, target=target, experiment=exp_name, model=model_name, **metrics)
            )

        fig_ts = fdir / f"forecast_timeseries__{dataset}__{target}__{exp_name}.png"
        _plot_timeseries(out_df, pred_cols[0], f"{dataset} — {target} — {exp_name}", fig_ts)

    pd.DataFrame(all_rows).to_csv(out_dir / f"forecast_metrics__{dataset}__{target}.csv", index=False)

    print("Saved forecasting artifacts.")
    print(f"[forecast] dataset={dataset} target={target} max_lag={max_lag} use_fdr={args.use_fdr}")
    print(f"[forecast] metrics -> {out_dir / f'forecast_metrics__{dataset}__{target}.csv'}")


if __name__ == "__main__":
    main()
