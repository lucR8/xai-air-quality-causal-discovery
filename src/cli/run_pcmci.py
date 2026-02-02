# src/cli/run_pcmci.py
from __future__ import annotations

import argparse
import json

import pandas as pd
from tigramite import plotting as tp

from src.config import CFG, DATASETS
from src.io import ensure_numeric_timeseries
from src.paths import artifacts_dir, figures_dir, processed_dir, ensure_dirs
from src.tau import estimate_tau_max_fft
from src.tigramite_utils import run_pcmci_parcorr


def parents_dict_from_pcmci(var_names, p_matrix, val_matrix, alpha: float) -> dict:
    out = {}
    n = len(var_names)
    # p_matrix: [i, j, tau] means link i(t-tau) -> j(t)
    for j in range(n):
        y = var_names[j]
        links = []
        for i in range(n):
            x = var_names[i]
            for tau in range(p_matrix.shape[2]):
                pval = float(p_matrix[i, j, tau])
                val = float(val_matrix[i, j, tau])
                if pval <= alpha:
                    links.append({"parent": x, "lag": int(tau), "pval": pval, "val": val})
        links.sort(key=lambda d: d["pval"])
        out[y] = links
    return out


def _default_alpha() -> float:
    # CFG.pc_alpha might be float or list[float]
    pc_alpha = getattr(CFG, "pc_alpha", 0.05)
    if isinstance(pc_alpha, (list, tuple)) and len(pc_alpha) > 0:
        return float(pc_alpha[0])
    return float(pc_alpha)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="air-quality", choices=list(DATASETS.keys()))
    p.add_argument("--tau-min", type=int, default=int(getattr(CFG, "tau_min", 1)))
    p.add_argument("--tau-max", type=str, default="auto")
    p.add_argument("--alpha", type=float, default=_default_alpha())
    p.add_argument("--fdr", action="store_true")
    p.add_argument("--fft-fallback", type=int, default=7)
    p.add_argument("--fft-max-tau", type=int, default=14)
    args = p.parse_args()

    dataset = args.dataset
    ensure_dirs(dataset)

    in_csv = processed_dir(dataset) / f"{dataset}__pcmci_ready.csv"
    if not in_csv.exists():
        raise FileNotFoundError(f"Missing preprocessed file: {in_csv}. Run preprocess first.")

    df = pd.read_csv(in_csv)
    date_col = DATASETS.get(dataset, {}).get("date_col", getattr(CFG, "date_col", "date"))
    df = ensure_numeric_timeseries(df, date_col=date_col)

    # -------- tau_max (auto or manual) --------
    if args.tau_max.lower() == "auto":
        tau_max = estimate_tau_max_fft(
            df, fallback=args.fft_fallback, max_tau=args.fft_max_tau, verbose=True
        )
    else:
        tau_max = int(args.tau_max)

    # -------- PATCH: cap tau_max using sample size --------
    # With short series (e.g., T=42), large tau_max can make PCMCI extremely slow/unstable.
    T = len(df)
    hard_cap = max(1, (T - 1) // 4)  # rule of thumb: tau_max <= ~T/4
    if tau_max > hard_cap:
        print(f"[tau_max] capped by sample size: {tau_max} -> {hard_cap} (T={T})")
        tau_max = hard_cap

    # -------- run PCMCI --------
    pcmci, results, var_names = run_pcmci_parcorr(
        df=df, tau_min=args.tau_min, tau_max=tau_max, pc_alpha=args.alpha
    )

    adir = artifacts_dir(dataset) / "pcmci"
    fdir = figures_dir(dataset)
    adir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)

    out_unc = adir / "pcmci_parents_uncorrected.json"
    out_fdr = adir / "pcmci_parents_fdr.json"
    out_meta = adir / "pcmci_run_meta.json"

    fig_unc = fdir / "pcmci_graph_uncorrected.png"
    fig_fdr = fdir / "pcmci_graph_fdr.png"

    # Save parents dict (uncorrected)
    parents_unc = parents_dict_from_pcmci(
        var_names, results["p_matrix"], results["val_matrix"], alpha=float(args.alpha)
    )
    out_unc.write_text(json.dumps(parents_unc, indent=2), encoding="utf-8")

    meta = {
        "dataset": dataset,
        "tau_min": int(args.tau_min),
        "tau_max": int(tau_max),
        "alpha": float(args.alpha),
        "fdr": bool(args.fdr),
        "n_obs": int(T),
        "n_vars": int(len(var_names)),
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Plot uncorrected
    graph = pcmci.get_graph_from_pmatrix(
        results["p_matrix"], alpha_level=float(args.alpha), tau_min=args.tau_min, tau_max=tau_max
    )
    tp.plot_graph(
        val_matrix=results["val_matrix"],
        graph=graph,
        var_names=var_names,
        save_name=str(fig_unc),
    )

    # Optional FDR
    if args.fdr:
        q_matrix = pcmci.get_corrected_pvalues(p_matrix=results["p_matrix"], fdr_method="fdr_bh")
        parents_fdr = parents_dict_from_pcmci(
            var_names, q_matrix, results["val_matrix"], alpha=float(args.alpha)
        )
        out_fdr.write_text(json.dumps(parents_fdr, indent=2), encoding="utf-8")

        graph_fdr = pcmci.get_graph_from_pmatrix(
            q_matrix, alpha_level=float(args.alpha), tau_min=args.tau_min, tau_max=tau_max
        )
        tp.plot_graph(
            val_matrix=results["val_matrix"],
            graph=graph_fdr,
            var_names=var_names,
            save_name=str(fig_fdr),
        )

    print("Saved PCMCI parents + figures:")
    print(f" - {out_unc}")
    if args.fdr:
        print(f" - {out_fdr}")
    print(f" - {out_meta}")
    print(f" - {fig_unc}")
    if args.fdr:
        print(f" - {fig_fdr}")


if __name__ == "__main__":
    main()
