from __future__ import annotations

import numpy as np
import pandas as pd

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


def run_pcmci_parcorr(
    df_numeric: pd.DataFrame,
    tau_min: int,
    tau_max: int,
    pc_alpha: float,
) -> tuple[dict, PCMCI]:
    """
    Run PCMCI with ParCorr analytic test.
    Returns results dict + pcmci instance.
    """
    tig_df, _ = to_tigramite_dataframe(df_numeric)
    parcorr = ParCorr(significance="analytic")
    pcmci = PCMCI(dataframe=tig_df, cond_ind_test=parcorr, verbosity=1)
    results = pcmci.run_pcmci(tau_min=tau_min, tau_max=tau_max, pc_alpha=pc_alpha)
    return results, pcmci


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
