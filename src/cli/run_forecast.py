from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.config import CFG
from src.io import load_processed_or_synthetic, ensure_numeric_timeseries
from src.paths import CAUSAL_ARTIFACTS_DIR, FIGURES_DIR
from src.forecasting import (
    build_policy_dataset_aligned,
    walk_forward_predict,
    evaluate_forecast,
    make_models,
)
from src.metrics import compute_all_metrics


def plot_time_series(outputs: dict, target: str, outpath: Path, title: str, dpi: int):
    plt.figure(figsize=(14, 5))
    ref = next(iter(outputs.values()))
    plt.plot(ref["y_true"].values, label="y_true", linewidth=2)

    for name, df_out in outputs.items():
        plt.plot(df_out["y_pred"].values, label=f"{name} pred", linewidth=1.2)

    plt.title(title)
    plt.xlabel("test time index")
    plt.ylabel(target)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=dpi)
    plt.close()


def scatter_true_vs_pred(y_true, y_pred, outpath: Path, title: str, dpi: int):
    metrics = compute_all_metrics(y_true, y_pred)
    plt.figure(figsize=(6, 6), dpi=dpi)
    plt.scatter(y_true, y_pred, alpha=0.5, s=10)
    vmin = min(float(min(y_true)), float(min(y_pred)))
    vmax = max(float(max(y_true)), float(max(y_pred)))
    plt.plot([vmin, vmax], [vmin, vmax], "k-")
    plt.title(f"{title}\nNMAE={metrics['NMAE']:.2f}  NSTD={metrics['NSTD']:.2f}")
    plt.xlabel("True test data")
    plt.ylabel("Predicted test data")
    plt.tight_layout()
    plt.savefig(outpath, dpi=dpi)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Run causal-restricted forecasting experiments.")
    parser.add_argument("--target", type=str, default=CFG.target)
    parser.add_argument("--train-ratio", type=float, default=float(CFG.train_ratio))
    parser.add_argument("--refit-each-step", action="store_true", default=bool(CFG.refit_each_step))
    parser.add_argument("--no-refit-each-step", dest="refit_each_step", action="store_false")
    parser.add_argument("--dpi", type=int, default=int(CFG.dpi))
    args = parser.parse_args()

    df = ensure_numeric_timeseries(load_processed_or_synthetic())
    df_num = df.drop(columns=[CFG.date_col], errors="ignore")

    # Load parents from PCMCI artifacts if exists, else empty
    pcmci_dir = CAUSAL_ARTIFACTS_DIR / "pcmci"
    parents_unc_path = pcmci_dir / "pcmci_parents_uncorrected.json"
    parents_fdr_path = pcmci_dir / "pcmci_parents_fdr.json"

    parents_unc = json.loads(parents_unc_path.read_text()) if parents_unc_path.exists() else []
    parents_fdr = json.loads(parents_fdr_path.read_text()) if parents_fdr_path.exists() else []
    parents_unc = [(a, int(b)) for a, b in parents_unc]
    parents_fdr = [(a, int(b)) for a, b in parents_fdr]

    policies = {
        "AR-only": [],
        "AR + PCMCI (uncorrected)": parents_unc,
        "AR + PCMCI (FDR)": parents_fdr,
    }

    make_ds = build_policy_dataset_aligned(
        df=df_num,
        target=args.target,
        ar_lags=list(CFG.ar_lags),
        parents_list=list(policies.values()),
        train_ratio=float(args.train_ratio),
    )

    models = make_models()

    results_rows = []
    outputs_ts = {}

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = CAUSAL_ARTIFACTS_DIR / "forecast"
    out_dir.mkdir(parents=True, exist_ok=True)

    for policy_name, parents in policies.items():
        ds, split = make_ds(parents)
        for model_name, model in models.items():
            out_df = walk_forward_predict(ds, args.target, split, model, refit_each_step=bool(args.refit_each_step))
            metrics = evaluate_forecast(out_df)

            results_rows.append(
                {
                    "experiment": policy_name,
                    "model": model_name,
                    **metrics,
                    "#features": int(ds.shape[1] - 1),
                    "n_test_points": int(len(out_df)),
                }
            )

            out_df.to_csv(out_dir / f"outputs__{policy_name.replace(' ', '_')}__{model_name}.csv", index=False)

            if model_name == "LinearRegression":
                outputs_ts[policy_name] = out_df

            scatter_true_vs_pred(
                out_df["y_true"].values,
                out_df["y_pred"].values,
                FIGURES_DIR / f"scatter__{policy_name.replace(' ', '_')}__{model_name}.png",
                title=f"{policy_name} ({model_name})",
                dpi=int(args.dpi),
            )

    summary = pd.DataFrame(results_rows).sort_values(["model", "experiment"])
    summary.to_csv(out_dir / "forecast_metrics.csv", index=False)

    plot_time_series(
        outputs_ts,
        target=args.target,
        outpath=FIGURES_DIR / "forecast_timeseries.png",
        title=f"{args.target} — 1-step ahead walk-forward forecast",
        dpi=int(args.dpi),
    )

    print("Saved forecasting artifacts:")
    print(" -", out_dir / "forecast_metrics.csv")
    print(" -", FIGURES_DIR / "forecast_timeseries.png")
    print(" -", FIGURES_DIR / "scatter__*.png")


if __name__ == "__main__":
    main()
