# src/cli/run_preprocess.py
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import DATASETS, CFG
from src.io import ensure_numeric_timeseries
from src.paths import processed_dir, raw_dir, ensure_dirs


def resolve_input_csv(dataset: str, explicit: str | None) -> Path:
    if explicit is not None:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"Input CSV not found: {p}")
        return p

    raw_cfg = Path(str(DATASETS[dataset]["raw"]))

    p1 = Path(raw_cfg)
    if p1.exists():
        return p1

    candidate = raw_dir(dataset) / raw_cfg.name
    if candidate.exists():
        return candidate

    candidate2 = Path("data/raw") / raw_cfg.name
    if candidate2.exists():
        return candidate2

    raise FileNotFoundError(
        f"Input CSV not found.\nTried:\n- {p1}\n- {candidate}\n- {candidate2}\n"
        f"Tip: put the file under data/raw/{dataset}/"
    )


def apply_dataset_transforms(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    cfg = DATASETS.get(dataset, {})
    drop_cols = list(cfg.get("drop_cols", []))
    cat_cols = [c for c in cfg.get("categorical_cols", []) if c in df.columns]

    out = df.copy()

    for c in drop_cols:
        if c in out.columns:
            out = out.drop(columns=[c])

    # One-hot encode categorical columns if present
    if cat_cols:
        out = pd.get_dummies(out, columns=cat_cols, drop_first=False)

    return out


def apply_feature_subset(df: pd.DataFrame, dataset: str, target: str, feature_set: str = "core") -> pd.DataFrame:
    """
    Optionally reduce the dataset to a curated subset of columns.
    Requires FEATURE_SETS in src/config.py:
        FEATURE_SETS = {"air-quality": {"CO": [...], "respiratory_admissions": [...]}}
    """
    try:
        from src.config import FEATURE_SETS  # type: ignore
    except Exception:
        FEATURE_SETS = None  # noqa: N806

    if feature_set == "full" or FEATURE_SETS is None:
        return df

    ds_map = FEATURE_SETS.get(dataset, {}) if FEATURE_SETS else {}
    keep = ds_map.get(target)
    if not keep:
        return df

    # keep only columns that exist
    keep_existing = [c for c in keep if c in df.columns]
    if not keep_existing:
        return df

    return df[keep_existing].copy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=str, default="air-quality", choices=list(DATASETS.keys()))
    ap.add_argument("--target", type=str, default=None, help="Optional: used for feature-subset selection & naming.")
    ap.add_argument("--feature-set", type=str, default="core", choices=["core", "full"])
    ap.add_argument("--input-csv", type=str, default=None)
    ap.add_argument("--output-csv", type=str, default=None)
    args = ap.parse_args()

    dataset = args.dataset
    ensure_dirs(dataset)

    input_csv = resolve_input_csv(dataset, args.input_csv)
    out_dir = processed_dir(dataset)

    # Resolve target
    target = args.target or DATASETS.get(dataset, {}).get("target", CFG.target)

    # Default output naming: one file per target (so CO & respiratory_admissions can coexist)
    default_name = f"{dataset}__pcmci_ready__{target}.csv"
    output_csv = Path(args.output_csv) if args.output_csv else (out_dir / default_name)

    df = pd.read_csv(input_csv)
    df = apply_dataset_transforms(df, dataset)

    # Apply optional curated subset BEFORE numeric sanitization
    df = apply_feature_subset(df, dataset=dataset, target=target, feature_set=args.feature_set)

    date_col = DATASETS.get(dataset, {}).get("date_col", CFG.date_col)
    df = ensure_numeric_timeseries(df, date_col=date_col)

    if target not in df.columns:
        raise KeyError(
            f"Target '{target}' not in columns after preprocessing.\n"
            f"Available columns: {list(df.columns)}"
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved: {output_csv}")
    print(f"[preprocess] dataset={dataset} target={target} feature_set={args.feature_set} n_cols={df.shape[1]}")


if __name__ == "__main__":
    main()
