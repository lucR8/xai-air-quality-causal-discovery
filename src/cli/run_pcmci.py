from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from tigramite import plotting as tp

from src.config import CFG
from src.io import load_processed_or_synthetic, ensure_numeric_timeseries
from src.paths import CAUSAL_ARTIFACTS_DIR, FIGURES_DIR
from src.tigramite_utils import (
    run_pcmci_parcorr,
    get_graph_uncorrected,
    get_graph_fdr,
    extract_target_parents_from_pmatrix,
)


def _estimate_tau_max_fft(series: np.ndarray, fallback: int, max_cap: int) -> int:
    """
    Baset-like heuristic: estimate tau_max from dominant FFT frequency.
    - Remove mean
    - Ignore DC component
    - tau ≈ round(1 / f_dom)
    - Cap to [1, max_cap]
    """
    x = np.asarray(series, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 10:
        return int(fallback)

    x = x - np.mean(x)
    fft = np.fft.fft(x)
    freqs = np.fft.fftfreq(len(x))

    # ignore DC
    fft[0] = 0.0

    dom_idx = int(np.argmax(np.abs(fft)))
    dom_freq = float(abs(freqs[dom_idx]))
    if dom_freq <= 0 or np.isclose(dom_freq, 0.0):
        return int(fallback)

    tau = int(round(1.0 / dom_freq))
    tau = max(1, min(int(max_cap), tau))
    return tau


def _parse_tau_max(value: str) -> str | int:
    v = value.strip().lower()
    if v == "auto":
        return "auto"
    return int(v)


def main():
    parser = argparse.ArgumentParser(description="Run PCMCI (ParCorr) on the processed air-quality dataset.")
    parser.add_argument("--target", type=str, default=CFG.target, help="Target variable (used for parent extraction + tau_max auto).")
    parser.add_argument("--tau-min", type=int, default=int(CFG.tau_min), help="Minimum lag for PCMCI.")
    parser.add_argument(
        "--tau-max",
        type=_parse_tau_max,
        default="auto" if (CFG.tau_max in [None, "auto"]) else int(CFG.tau_max),
        help="Maximum lag for PCMCI. Use 'auto' or an integer.",
    )
    parser.add_argument("--tau-max-fallback", type=int, default=7, help="Fallback tau_max when auto-estimation fails.")
    parser.add_argument("--tau-max-cap", type=int, default=14, help="Upper cap for auto-estimated tau_max.")
    parser.add_argument("--pc-alpha", type=float, default=float(CFG.pc_alpha), help="pc_alpha for PCMCI.")
    parser.add_argument("--alpha-graph", type=float, default=float(CFG.alpha_level_graph), help="alpha for graph thresholding (viz/parents extraction).")
    parser.add_argument("--dpi", type=int, default=int(CFG.dpi), help="Figure DPI.")
    args = parser.parse_args()

    df = load_processed_or_synthetic()
    df = ensure_numeric_timeseries(df)

    df_num = df.drop(columns=[CFG.date_col], errors="ignore")
    var_names = list(df_num.columns)

    if args.target not in var_names:
        raise ValueError(f"Target '{args.target}' not found in columns: {var_names}")

    # tau_max: auto or fixed
    if args.tau_max == "auto":
        tau_max = _estimate_tau_max_fft(
            series=df_num[args.target].values,
            fallback=args.tau_max_fallback,
            max_cap=args.tau_max_cap,
        )
        print(f"[tau_max] auto-estimated from FFT: {tau_max} (fallback={args.tau_max_fallback}, cap={args.tau_max_cap})")
    else:
        tau_max = int(args.tau_max)
        print(f"[tau_max] forced via CLI: {tau_max}")

    results, pcmci = run_pcmci_parcorr(
        df_numeric=df_num,
        tau_min=int(args.tau_min),
        tau_max=int(tau_max),
        pc_alpha=float(args.pc_alpha),
    )

    # Extract parents (uncorrected)
    parents_unc = extract_target_parents_from_pmatrix(
        p_matrix=results["p_matrix"],
        val_matrix=results["val_matrix"],
        var_names=var_names,
        target=args.target,
        alpha_level=float(args.alpha_graph),
        tau_min=int(args.tau_min),
        tau_max=int(tau_max),
    )

    # FDR parents
    q_matrix, graph_fdr = get_graph_fdr(
        p_matrix=results["p_matrix"],
        pcmci=pcmci,
        alpha_level=float(args.alpha_graph),
        tau_min=int(args.tau_min),
        tau_max=int(tau_max),
        fdr_method=CFG.fdr_method,
    )
    parents_fdr = extract_target_parents_from_pmatrix(
        p_matrix=q_matrix,
        val_matrix=results["val_matrix"],
        var_names=var_names,
        target=args.target,
        alpha_level=float(args.alpha_graph),
        tau_min=int(args.tau_min),
        tau_max=int(tau_max),
    )

    # Save artifacts
    out_dir = CAUSAL_ARTIFACTS_DIR / "pcmci"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "pcmci_parents_uncorrected.json").write_text(json.dumps(parents_unc, indent=2))
    (out_dir / "pcmci_parents_fdr.json").write_text(json.dumps(parents_fdr, indent=2))
    (out_dir / "pcmci_run_meta.json").write_text(
        json.dumps(
            {
                "target": args.target,
                "tau_min": int(args.tau_min),
                "tau_max": int(tau_max),
                "tau_max_mode": "auto" if args.tau_max == "auto" else "fixed",
                "pc_alpha": float(args.pc_alpha),
                "alpha_graph": float(args.alpha_graph),
                "fdr_method": CFG.fdr_method,
            },
            indent=2,
        )
    )

    # Plot graphs
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    graph_unc = get_graph_uncorrected(
        p_matrix=results["p_matrix"],
        pcmci=pcmci,
        alpha_level=float(args.alpha_graph),
        tau_min=int(args.tau_min),
        tau_max=int(tau_max),
    )

    plt.figure(figsize=(10, 6))
    tp.plot_graph(graph=graph_unc, var_names=var_names, figsize=(10, 6))
    plt.title(f"PCMCI graph (uncorrected, alpha={args.alpha_graph}, tau_max={tau_max})")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pcmci_graph_uncorrected.png", dpi=int(args.dpi))
    plt.close()

    plt.figure(figsize=(10, 6))
    tp.plot_graph(graph=graph_fdr, var_names=var_names, figsize=(10, 6))
    plt.title(f"PCMCI graph (FDR-corrected, alpha={args.alpha_graph}, tau_max={tau_max})")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pcmci_graph_fdr.png", dpi=int(args.dpi))
    plt.close()

    print("Saved PCMCI parents + figures:")
    print(" -", out_dir / "pcmci_parents_uncorrected.json")
    print(" -", out_dir / "pcmci_parents_fdr.json")
    print(" -", out_dir / "pcmci_run_meta.json")
    print(" -", FIGURES_DIR / "pcmci_graph_uncorrected.png")
    print(" -", FIGURES_DIR / "pcmci_graph_fdr.png")


if __name__ == "__main__":
    main()
