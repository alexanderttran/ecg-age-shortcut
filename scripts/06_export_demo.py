"""Step 6: Export compact demo assets (<5 MB total) for the <1 min self-contained demo notebook."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CACHE_DIR,
    CHECKPOINTS_DIR,
    DEMO_ASSETS_DIR,
    SEEDS,
    SUPERCLASSES,
    TABLES_DIR,
    ensure_dirs,
)


def main() -> None:
    ensure_dirs()
    df = pd.read_csv(CACHE_DIR / "metadata_clean.csv")
    signals = np.load(CACHE_DIR / "signals_100hz.npy", mmap_mode="r")
    stats = np.load(CACHE_DIR / "lead_stats.npz")

    test_mask = (df["split"] == "test").values
    test_global_idx = np.where(test_mask)[0]
    df_test = df.loc[test_mask].reset_index(drop=True)

    # Always include failure example ECGs if available, then fill to 180 stratified by superclass
    rng = np.random.default_rng(42)
    selected_local = set()

    fail_path = TABLES_DIR / "e4_failure_examples.csv"
    if fail_path.exists():
        fail_df = pd.read_csv(fail_path)
        for idx in fail_df["test_row_idx"].values:
            selected_local.add(int(idx))

    target_total = 180
    per_cls = 36
    for cls in SUPERCLASSES:
        cand = np.where(df_test[cls].values == 1)[0]
        rng.shuffle(cand)
        added = 0
        for c in cand:
            if int(c) not in selected_local:
                selected_local.add(int(c))
                added += 1
            if added >= per_cls or len(selected_local) >= target_total:
                break

    selected_local = sorted(selected_local)[:target_total]
    selected_global = test_global_idx[selected_local]

    # Store signals as int16 scaled by 1000 (1 microvolt resolution, matches WFDB 16-bit storage)
    sub_sigs = np.array(signals[selected_global], dtype=np.float32)
    sub_sigs_i16 = np.clip(np.round(sub_sigs * 1000.0), -32768, 32767).astype(np.int16)

    np.savez_compressed(
        DEMO_ASSETS_DIR / "demo_test_sample.npz",
        signals_int16=sub_sigs_i16,
        scale=np.float32(1000.0),
        lead_mean=stats["mean"],
        lead_std=stats["std"],
    )

    keep_meta_cols = [
        "ecg_id",
        "patient_id",
        "age_clean",
        "sex",
        "is_age_capped",
        "is_norm_only",
    ] + SUPERCLASSES
    df_test.iloc[selected_local][keep_meta_cols].to_csv(
        DEMO_ASSETS_DIR / "demo_test_metadata.csv", index=False
    )

    # Save compact float16 weights for ResNet1D (seed 42)
    state = torch.load(CHECKPOINTS_DIR / f"resnet1d_seed{SEEDS[0]}.pt", map_location="cpu", weights_only=True)
    fp16_state = {
        k: (v.half() if v.is_floating_point() else v) for k, v in state.items()
    }
    torch.save(fp16_state, DEMO_ASSETS_DIR / "resnet1d_seed42_fp16.pt")

    # Copy compact age-only models
    shutil.copy2(CHECKPOINTS_DIR / "age_only_models.joblib", DEMO_ASSETS_DIR / "age_only_models.joblib")

    # Check total size of demo_assets/
    total_bytes = sum(p.stat().st_size for p in DEMO_ASSETS_DIR.rglob("*") if p.is_file())
    total_mb = total_bytes / (1024 * 1024)
    print(f"Exported {len(selected_local)} stratified test ECGs + compact weights to {DEMO_ASSETS_DIR}")
    for p in sorted(DEMO_ASSETS_DIR.iterdir()):
        if p.is_file():
            print(f"  {p.name:30s}: {p.stat().st_size / 1024:7.1f} KB")
    print(f"Total demo_assets size: {total_mb:.2f} MB (limit: 5.00 MB)")
    if total_mb >= 5.0:
        raise RuntimeError(f"demo_assets exceeds 5 MB limit ({total_mb:.2f} MB)!")


if __name__ == "__main__":
    main()
