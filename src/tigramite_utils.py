from __future__ import annotations

import numpy as np
import pandas as pd

from typing import Any

from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr


def to_tigramite_dataframe(df_numeric: pd.DataFrame) -> tuple[pp.DataFrame, list[str]]:
    """
    Expects a numeric-only dataframe (no date column).
    """
    var_names = list(df_numeric.columns)
    data = df_numeric.values
    tig_df = pp.DataFrame(data, var_names=var_names)
    return tig_df, var_names


def _clean_for_pcmci(
    df: pd.DataFrame,
    *,
    max_vars: int | None = 40,        # IMPORTANT pour Greek-finance (T petit)
    nan_col_thresh: float = 0.25,     # drop col si >25% NaN
    near_const_eps: float = 1e-8,
) -> pd.DataFrame:
    out = df.copy()

    # keep numeric only + float
    out = out.select_dtypes(include="number").astype(float)

    # replace inf -> nan
    out = out.replace([np.inf, -np.inf], np.nan)

    # drop columns with too many NaNs
    na_frac = out.isna().mean(axis=0)
    out = out.loc[:, na_frac <= nan_col_thresh]

    # fill remaining NaNs (safe)
    out = out.ffill().bfill().fillna(0.0)

    # drop near-constant columns
    std = out.std(axis=0, ddof=0)
    out = out.loc[:, std > near_const_eps]

    # standardize (z-score) to improve conditioning
    mu = out.mean(axis=0)
    sigma = out.std(axis=0, ddof=0).replace(0.0, np.nan)
    out = (out - mu) / sigma
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # (optionnel) limiter le nb de variables si T petit
    if max_vars is not None and out.shape[1] > max_vars:
        # garder les colonnes qui varient le plus
        var = out.var(axis=0, ddof=0).sort_values(ascending=False)
        out = out[var.index[:max_vars]]

    return out


def run_pcmci_parcorr(
    df: pd.DataFrame,
    tau_min: int,
    tau_max: int,
    pc_alpha: float,
):
    """
    Returns: (pcmci, results, var_names)
    """
    dfc = _clean_for_pcmci(df)

    data = pp.DataFrame(dfc.values, var_names=list(dfc.columns))

    pcmci = PCMCI(
        dataframe=data,
        cond_ind_test=ParCorr(significance="analytic"),
        verbosity=1,
    )

    results = pcmci.run_pcmci(tau_min=tau_min, tau_max=tau_max, pc_alpha=pc_alpha)

    return pcmci, results, list(dfc.columns)



def get_graph_uncorrected(p_matrix: np.ndarray, pcmci: PCMCI, alpha_level: float, tau_min: int, tau_max: int):
    return pcmci.get_graph_from_pmatrix(p_matrix=p_matrix, alpha_level=alpha_level, tau_min=tau_min, tau_max=tau_max)


def get_graph_fdr(p_matrix: np.ndarray, pcmci: PCMCI, alpha_level: float, tau_min: int, tau_max: int, fdr_method: str = "fdr_bh"):
    q_matrix = pcmci.get_corrected_pvalues(p_matrix=p_matrix, fdr_method=fdr_method)
    graph = pcmci.get_graph_from_pmatrix(p_matrix=q_matrix, alpha_level=alpha_level, tau_min=tau_min, tau_max=tau_max)
    return q_matrix, graph


def extract_target_parents_from_pmatrix(
    p_matrix: np.ndarray,
    val_matrix: np.ndarray,
    var_names: list[str],
    target: str,
    alpha_level: float,
    tau_min: int,
    tau_max: int,
) -> list[tuple[str, int]]:
    """
    Extract parents X(t-lag) -> target(t) with p <= alpha_level in [tau_min..tau_max].
    Returns list[(var_name, lag)] with lag>0.
    """
    tgt_idx = var_names.index(target)
    parents: list[tuple[str, int]] = []

    # p_matrix shape: [N, N, tau_max+1]
    for src_idx, src_name in enumerate(var_names):
        for lag in range(tau_min, tau_max + 1):
            p = p_matrix[src_idx, tgt_idx, lag]
            if np.isfinite(p) and p <= alpha_level:
                parents.append((src_name, lag))

    # optional: sort by abs MCI strength desc
    def strength(item):
        name, lag = item
        src_idx = var_names.index(name)
        return abs(val_matrix[src_idx, tgt_idx, lag])

    parents = sorted(parents, key=strength, reverse=True)
    return parents
