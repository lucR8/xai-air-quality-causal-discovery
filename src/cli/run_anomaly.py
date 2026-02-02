# src/cli/run_anomaly.py
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.anomaly import compute_anomaly_scores, explain_top_anomalies
from src.config import CFG, DATASETS
from src.forecasting import make_lagged_dataset, select_features_from_pcmci_parents
from src.io import ensure_numeric_timeseries
from src.metrics import compute_nmae_nstd
from src.paths import artifacts_dir, figures_dir, processed_dir, ensure_dirs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="air-quality", choices=list(DATASETS.keys()))
    p.add_argument("--target", type=str, default=None)
    p.add_argument("--use-fdr", action="store_true")
    p.add_argument("--max-lag", type=int, default=7)
    p.add_argument("--baseline-frac", type=float, default=0.5)
    p.add_argument("--monitor-frac", type=float, default=0.7)
    p.add_argument("--rolling-window", type=int, default=60)
    p.add_argument("--ridge-alpha", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=10)
    args = p.parse_args()

    dataset = args.dataset
    ensure_dirs(dataset)

    in_csv = processed_dir(dataset) / f"{dataset}__pcmci_ready.csv"
    if not in_csv.exists():
        raise FileNotFoundError(f"Missing preprocessed file: {in_csv}. Run preprocess first.")

    df = pd.read_csv(in_csv)
    date_col = DATASETS.get(dataset, {}).get("date_col", CFG.date_col)
    df = ensure_numeric_timeseries(df, date_col=date_col)

    target = args.target or DATASETS.get(dataset, {}).get("target", CFG.target)
    if target not in df.columns:
        raise KeyError(f"Target '{target}' not in columns. Pick one with --target.")

    pcmci_dir = artifacts_dir(dataset) / "pcmci"
    parents_path = pcmci_dir / ("pcmci_parents_fdr.json" if args.use_fdr else "pcmci_parents_uncorrected.json")
    if not parents_path.exists():
        raise FileNotFoundError(f"Missing parents file: {parents_path}. Run PCMCI first.")

    # -----------------------------
    # Build dataset for anomaly detection
    # -----------------------------
    reduced = select_features_from_pcmci_parents(df, parents_path=parents_path, target=target, max_lag=args.max_lag)

    extra = [c for c in reduced.columns if c != target]
    ds = make_lagged_dataset(df, target=target, max_lag=args.max_lag, extra_cols=extra)

    n = len(ds)
    # rolling window ne doit pas dépasser la taille exploitable
    args.rolling_window = min(args.rolling_window, max(10, n // 2))
    if n < 10:
        raise ValueError(f"Lagged dataset too small (n={n}). Lower --max-lag or check dataset.")

    baseline_end = int(args.baseline_frac * n)
    monitor_start = int(args.monitor_frac * n)

    # guardrails
    baseline_end = max(5, min(baseline_end, n - 1))
    monitor_start = max(2, min(monitor_start, n - 1))
    if monitor_start <= baseline_end:
        monitor_start = min(n - 1, baseline_end + 1)

    # -----------------------------
    # Output dirs
    # -----------------------------
    out_dir = artifacts_dir(dataset) / "anomaly_detection"
    out_dir.mkdir(parents=True, exist_ok=True)
    fdir = figures_dir(dataset)
    fdir.mkdir(parents=True, exist_ok=True)

    # -----------------------------
    # Run anomaly scoring
    # -----------------------------
    # ds contient une colonne cible "true" (supervisée)
    anom_target = "true"

    # rolling_window trop grand => on le borne
    rolling_window = min(args.rolling_window, max(10, n // 2))

    score_df, base_coef, rolling_coef_df = compute_anomaly_scores(
        ds=ds,
        target=anom_target,
        monitor_start=monitor_start,
        baseline_end=baseline_end,
        rolling_window=rolling_window,
        alpha=args.ridge_alpha,
    )


    print("[anomaly] clean_rows_kept:", score_df.attrs.get("clean_rows_kept"))
    print("[anomaly] dropped_rows_sanitization:", score_df.attrs.get("sanitization_dropped_rows"))
    print("[anomaly] skipped_predictions:", score_df.attrs.get("monitoring_skipped_predictions"))

    # -----------------------------
    # Metrics (ignore NaNs)
    # -----------------------------
    y_true = score_df["true"].to_numpy(dtype="float64")
    y_pred = score_df["pred"].to_numpy(dtype="float64")
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    if ok.sum() == 0:
        m = {"nmae": float("nan"), "nstd": float("nan"), "n_points": 0}
    else:
        m_raw = compute_nmae_nstd(y_true[ok], y_pred[ok])
        # keep backward compatibility (dict-like or tuple-like)
        if isinstance(m_raw, dict):
            m = {**m_raw, "n_points": int(ok.sum())}
        else:
            # assume (nmae, nstd)
            m = {"nmae": float(m_raw[0]), "nstd": float(m_raw[1]), "n_points": int(ok.sum())}

    # -----------------------------
    # Save artifacts
    # -----------------------------
    out_scores = out_dir / "anomaly_scores.csv"
    out_baseline = out_dir / "baseline_coefficients.csv"
    out_rolling = out_dir / "rolling_coefficients.csv"
    out_top = out_dir / "top_anomalies_explanations.json"

    score_df.to_csv(out_scores, index=False)
    base_coef.to_csv(out_baseline)
    rolling_coef_df.to_csv(out_rolling, index=False)

    explanations = explain_top_anomalies(score_df, base_coef, rolling_coef_df, top_k=args.top_k)
    out_top.write_text(json.dumps({"metrics": m, "top_anomalies": explanations}, indent=2), encoding="utf-8")

    # -----------------------------
    # Figures
    # -----------------------------
    import matplotlib.pyplot as plt

    fig1 = fdir / "anomaly_score_over_time.png"
    plt.figure()
    xcol = "orig_t" if "orig_t" in score_df.columns else "t"
    plt.plot(score_df[xcol], score_df["score"])
    plt.title(f"{dataset} — anomaly score ({target})")
    plt.xlabel(xcol)
    plt.ylabel("score")
    plt.tight_layout()
    plt.savefig(fig1, dpi=150)
    plt.close()

    fig2 = fdir / "rolling_coefficients.png"
    plt.figure()
    sub = rolling_coef_df.copy()
    if "t" in sub.columns:
        sub = sub.set_index("t")

    # keep only numeric coefficient columns (exclude orig_t if present)
    num_cols = [c for c in sub.columns if c != "orig_t" and pd.api.types.is_numeric_dtype(sub[c])]
    for col in num_cols[:8]:
        plt.plot(sub.index, sub[col], label=col)

    plt.title(f"{dataset} — rolling coefficients (first features)")
    plt.xlabel("t")
    plt.tight_layout()
    plt.savefig(fig2, dpi=150)
    plt.close()

    print("Saved anomaly detection artifacts:")
    print(f" - {out_scores}")
    print(f" - {out_top}")
    print(f" - {fig1}")
    print(f" - {fig2}")
    print(f"Forecast-quality metrics (monitoring window): {m}")


if __name__ == "__main__":
    main()
