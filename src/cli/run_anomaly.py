from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt

from src.config import CFG
from src.io import load_processed_or_synthetic, ensure_numeric_timeseries
from src.paths import CAUSAL_ARTIFACTS_DIR, FIGURES_DIR
from src.forecasting import make_lagged_dataset
from src.anomaly import compute_anomaly_scores, explain_top_anomalies


def main():
    parser = argparse.ArgumentParser(description="Run causal anomaly detection (rolling coefficients + residual).")
    parser.add_argument("--target", type=str, default=CFG.target)
    parser.add_argument("--normal-ratio", type=float, default=float(CFG.normal_ratio))
    parser.add_argument("--baseline-window-ratio", type=float, default=float(CFG.baseline_window_ratio))
    parser.add_argument("--rolling-window", type=int, default=int(CFG.rolling_window))
    parser.add_argument("--anomaly-quantile", type=float, default=float(CFG.anomaly_quantile))
    parser.add_argument("--dpi", type=int, default=int(CFG.dpi))
    args = parser.parse_args()

    df = ensure_numeric_timeseries(load_processed_or_synthetic())
    df_num = df.drop(columns=[CFG.date_col], errors="ignore")

    # Load parents: prefer PCMCI uncorrected for monitoring sensitivity
    pcmci_dir = CAUSAL_ARTIFACTS_DIR / "pcmci"
    parents_unc_path = pcmci_dir / "pcmci_parents_uncorrected.json"
    parents_unc = json.loads(parents_unc_path.read_text()) if parents_unc_path.exists() else []
    parents_unc = [(a, int(b)) for a, b in parents_unc]

    ar_lags = list(CFG.ar_lags)
    parents = parents_unc

    ds = make_lagged_dataset(df_num, args.target, ar_lags=ar_lags, parents=parents)

    normal_end = int(len(ds) * float(args.normal_ratio))
    baseline_end = int(normal_end * float(args.baseline_window_ratio))
    monitor_start = normal_end

    score_df, base_coef, rolling_coef_df = compute_anomaly_scores(
        ds=ds,
        target=args.target,
        monitor_start=monitor_start,
        baseline_end=baseline_end,
        rolling_window=int(args.rolling_window),
        alpha=1.0,
    )

    q = float(args.anomaly_quantile)
    thr = float(score_df["score"].quantile(q))
    flagged = score_df[score_df["score"] >= thr].copy()

    explanations = explain_top_anomalies(score_df, base_coef, rolling_coef_df, top_k=5, top_features=6)

    out_dir = CAUSAL_ARTIFACTS_DIR / "anomaly_detection"
    out_dir.mkdir(parents=True, exist_ok=True)

    score_df.to_csv(out_dir / "anomaly_scores.csv", index=False)
    rolling_coef_df.to_csv(out_dir / "rolling_coefficients.csv", index=False)
    base_coef.to_frame("baseline_coef").to_csv(out_dir / "baseline_coefficients.csv")

    (out_dir / "monitoring_parents.json").write_text(json.dumps(parents, indent=2))
    (out_dir / "top_anomalies_explanations.json").write_text(json.dumps(explanations, indent=2))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(14, 5))
    plt.plot(score_df["t"].values, score_df["score"].values, label="anomaly score", linewidth=1.2)
    plt.axhline(thr, linestyle="--", label=f"{int(q*100)}th percentile threshold")
    plt.scatter(flagged["t"].values, flagged["score"].values, s=20, label="flagged anomalies")
    plt.title("Causal anomaly score over time")
    plt.xlabel("time index (in lagged table)")
    plt.ylabel("score")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "anomaly_score_over_time.png", dpi=int(args.dpi))
    plt.close()

    coef_cols = [c for c in rolling_coef_df.columns if c not in ["t"]]
    top_cols = coef_cols[:6] if len(coef_cols) > 6 else coef_cols

    plt.figure(figsize=(14, 5))
    for c in top_cols:
        plt.plot(rolling_coef_df["t"].values, rolling_coef_df[c].values, label=c, linewidth=1.2)
    plt.title("Rolling coefficient trajectories (standardized predictors)")
    plt.xlabel("time index (in lagged table)")
    plt.ylabel("coefficient")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "rolling_coefficients.png", dpi=int(args.dpi))
    plt.close()

    print("Saved anomaly detection artifacts:")
    print(" -", out_dir / "anomaly_scores.csv")
    print(" -", out_dir / "baseline_coefficients.csv")
    print(" -", out_dir / "rolling_coefficients.csv")
    print(" -", out_dir / "top_anomalies_explanations.json")
    print(" -", FIGURES_DIR / "anomaly_score_over_time.png")
    print(" -", FIGURES_DIR / "rolling_coefficients.png")


if __name__ == "__main__":
    main()
