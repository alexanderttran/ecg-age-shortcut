"""Preprocessing pipeline for PTB-XL (100 Hz) and PTB-XL+ features."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

from src.config import (
    CACHE_DIR,
    DEIDENTIFIED_AGE_REPLACEMENT,
    DEIDENTIFIED_AGE_VALUE,
    NUM_LEADS,
    PTBXL_DIR,
    PTBXL_PLUS_DIR,
    SIGNAL_LENGTH,
    SUPERCLASSES,
    TEST_FOLD,
    TRAIN_FOLDS,
    VAL_FOLD,
)


def aggregate_superclasses(
    df: pd.DataFrame,
    scp_df: pd.DataFrame,
) -> pd.DataFrame:
    """Map PTB-XL scp_codes to the 5 binary diagnostic superclasses.

    Follows Strodthoff et al. (2021): any diagnostic SCP code present in
    scp_statements.csv (diagnostic == 1) activates its diagnostic_class.
    """
    diag_map = (
        scp_df.loc[scp_df["diagnostic"] == 1.0, "diagnostic_class"]
        .dropna()
        .to_dict()
    )

    def _parse_codes(val):
        if isinstance(val, dict):
            return val
        return ast.literal_eval(val)

    parsed = df["scp_codes"].apply(_parse_codes)
    out = df.copy()
    for cls in SUPERCLASSES:
        out[cls] = 0

    for idx, codes in parsed.items():
        classes = {diag_map[k] for k in codes.keys() if k in diag_map}
        for cls in classes:
            if cls in SUPERCLASSES:
                out.at[idx, cls] = 1

    out["has_diagnostic_superclass"] = (out[SUPERCLASSES].sum(axis=1) > 0).astype(int)
    out["is_norm_only"] = (
        (out["NORM"] == 1) & (out[SUPERCLASSES].sum(axis=1) == 1)
    ).astype(int)
    return out


def clean_ages(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Audit and clean age column: drop missing ages, flag and cap de-identified (>89 -> 300)."""
    n_total = len(df)
    n_missing = int(df["age"].isna().sum())
    cleaned = df.dropna(subset=["age"]).copy()

    cleaned["age_raw"] = cleaned["age"].astype(float)
    cleaned["is_age_capped"] = cleaned["age_raw"] >= DEIDENTIFIED_AGE_VALUE
    n_capped = int(cleaned["is_age_capped"].sum())

    cleaned["age_clean"] = np.where(
        cleaned["is_age_capped"],
        DEIDENTIFIED_AGE_REPLACEMENT,
        cleaned["age_raw"],
    ).astype(float)

    stats = {
        "n_total_raw": n_total,
        "n_missing_age_dropped": n_missing,
        "n_remaining": len(cleaned),
        "n_deidentified_age_300": n_capped,
        "deidentified_replacement": DEIDENTIFIED_AGE_REPLACEMENT,
        "age_clean_min": float(cleaned["age_clean"].min()),
        "age_clean_max": float(cleaned["age_clean"].max()),
        "age_clean_median": float(cleaned["age_clean"].median()),
    }
    return cleaned, stats


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Assign train (folds 1-8), val (fold 9), test (fold 10) and verify patient-level disjointness."""
    out = df.copy()
    fold = out["strat_fold"].astype(int)
    out["split"] = np.where(
        fold.isin(TRAIN_FOLDS),
        "train",
        np.where(fold == VAL_FOLD, "val", np.where(fold == TEST_FOLD, "test", "other")),
    )
    if (out["split"] == "other").any():
        raise ValueError("Unexpected strat_fold values outside 1..10.")

    # Verify zero patient leakage across splits
    train_pts = set(out.loc[out["split"] == "train", "patient_id"])
    val_pts = set(out.loc[out["split"] == "val", "patient_id"])
    test_pts = set(out.loc[out["split"] == "test", "patient_id"])

    if train_pts & val_pts:
        raise ValueError(f"Patient leakage between train and val: {len(train_pts & val_pts)}")
    if train_pts & test_pts:
        raise ValueError(f"Patient leakage between train and test: {len(train_pts & test_pts)}")
    if val_pts & test_pts:
        raise ValueError(f"Patient leakage between val and test: {len(val_pts & test_pts)}")

    return out


def prepare_metadata(
    ptbxl_dir: Path = PTBXL_DIR,
) -> Tuple[pd.DataFrame, dict]:
    """Load, aggregate labels, clean ages, and assign patient-level splits."""
    db_df = pd.read_csv(ptbxl_dir / "ptbxl_database.csv", index_col="ecg_id")
    scp_df = pd.read_csv(ptbxl_dir / "scp_statements.csv", index_col=0)

    df = aggregate_superclasses(db_df, scp_df)
    df, age_stats = clean_ages(df)
    df = assign_splits(df)
    df = df.reset_index()  # keep ecg_id as explicit column
    return df, age_stats


def compute_lead_stats(
    signals: np.ndarray,
    train_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-lead mean and std on training records only.

    signals: (N, 12, 1000)
    Returns mean (12,) and std (12,) in float32.
    """
    train_sigs = signals[train_mask]
    mean = train_sigs.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
    std = train_sigs.std(axis=(0, 2), dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def standardize_signals(
    signals: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Standardize (N, 12, 1000) or (12, 1000) signals using per-lead train stats."""
    if signals.ndim == 3:
        return (signals - mean[None, :, None]) / std[None, :, None]
    if signals.ndim == 2:
        return (signals - mean[:, None]) / std[:, None]
    raise ValueError(f"Expected 2D or 3D array, got shape {signals.shape}")


def load_and_cache_signals(
    df: pd.DataFrame,
    ptbxl_dir: Path = PTBXL_DIR,
    cache_dir: Path = CACHE_DIR,
    force_rebuild: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load 100 Hz 12-lead ECGs into a cached (N, 12, 1000) float32 array and compute train lead stats."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    sig_path = cache_dir / "signals_100hz.npy"
    stats_path = cache_dir / "lead_stats.npz"
    meta_path = cache_dir / "metadata_clean.csv"

    if not force_rebuild and sig_path.exists() and stats_path.exists() and meta_path.exists():
        cached_meta = pd.read_csv(meta_path)
        if len(cached_meta) == len(df) and np.array_equal(
            cached_meta["ecg_id"].values, df["ecg_id"].values
        ):
            signals = np.load(sig_path, mmap_mode="r")
            stats = np.load(stats_path)
            return signals, stats["mean"], stats["std"]

    n = len(df)
    signals = np.empty((n, NUM_LEADS, SIGNAL_LENGTH), dtype=np.float32)
    for i, rel_fn in enumerate(tqdm(df["filename_lr"].values, desc="Reading 100 Hz ECGs")):
        sig, _ = wfdb.rdsamp(str(ptbxl_dir / rel_fn))
        # wfdb returns (T, 12); transpose to (12, T)
        signals[i] = sig.T.astype(np.float32)

    train_mask = (df["split"] == "train").values
    mean, std = compute_lead_stats(signals, train_mask)

    np.save(sig_path, signals)
    np.savez(stats_path, mean=mean, std=std)
    df.to_csv(meta_path, index=False)

    return np.load(sig_path, mmap_mode="r"), mean, std


def load_ptbxl_plus_features(
    ecg_ids: np.ndarray,
    ptbxl_plus_dir: Path = PTBXL_PLUS_DIR,
) -> Tuple[pd.DataFrame, str]:
    """Load PTB-XL+ ECG feature table aligned to ecg_ids, excluding any demographic columns.

    Prefers unig_features.csv (University of Glasgow ECG features) and falls back to
    12sl_features.csv if unavailable.
    """
    candidates = [
        ("unig", ptbxl_plus_dir / "features" / "unig_features.csv"),
        ("12sl", ptbxl_plus_dir / "features" / "12sl_features.csv"),
    ]
    chosen_name = None
    chosen_path = None
    for name, path in candidates:
        if path.exists():
            chosen_name, chosen_path = name, path
            break

    if chosen_path is None:
        raise FileNotFoundError(
            f"No PTB-XL+ feature CSV found in {ptbxl_plus_dir / 'features'}"
        )

    feat_df = pd.read_csv(chosen_path)
    if "ecg_id" not in feat_df.columns:
        raise ValueError(f"Expected 'ecg_id' column in {chosen_path}")

    feat_df = feat_df.drop_duplicates(subset=["ecg_id"]).set_index("ecg_id")

    # Keep strictly numeric ECG measurement columns; exclude any demographic or ID fields
    forbidden_substrings = ("age", "sex", "patient", "ecg_id", "fold", "weight", "height")
    numeric_cols = feat_df.select_dtypes(include=[np.number]).columns.tolist()
    keep_cols = [
        c
        for c in numeric_cols
        if not any(bad in c.lower() for bad in forbidden_substrings)
    ]
    feat_df = feat_df[keep_cols]

    # Align to requested ecg_ids
    aligned = feat_df.reindex(ecg_ids)

    # Drop all-NaN or zero-variance columns
    non_empty = aligned.columns[aligned.notna().mean() > 0.05]
    aligned = aligned[non_empty]
    stds = aligned.std(skipna=True)
    aligned = aligned[stds[stds > 0].index]

    return aligned.reset_index(drop=True), chosen_name
