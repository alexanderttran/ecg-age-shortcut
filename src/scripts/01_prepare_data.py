"""Step 1: Download PTB-XL (100 Hz) & PTB-XL+, clean ages, cache signals, and plot Week 7 EDA."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CACHE_DIR, FIGURES_DIR, SUPERCLASSES, TABLES_DIR, ensure_dirs
from src.data.download import download_ptbxl, download_ptbxl_plus
from src.data.preprocessing import (
    load_and_cache_signals,
    load_ptbxl_plus_features,
    prepare_metadata,
)
from src.visualization.plots import plot_age_distributions, plot_prevalence_by_age


def main() -> None:
    ensure_dirs()
    download_ptbxl()
    download_ptbxl_plus()

    df, age_stats = prepare_metadata()
    print("\n=== Age Audit Summary ===")
    for k, v in age_stats.items():
        print(f"  {k}: {v}")

    print("\n=== Split Counts (Zero Patient Overlap Verified) ===")
    for sp in ["train", "val", "test"]:
        sub = df[df["split"] == sp]
        print(
            f"  {sp:5s}: {len(sub):5d} ECGs | {sub['patient_id'].nunique():5d} patients | "
            + " ".join(f"{c}={int(sub[c].sum())}" for c in SUPERCLASSES)
        )

    signals, mean, std = load_and_cache_signals(df)
    print(f"\nCached 100 Hz signals: shape={signals.shape}, dtype={signals.dtype}")
    print(f"Train lead mean range: [{mean.min():.4f}, {mean.max():.4f}]")
    print(f"Train lead std  range: [{std.min():.4f}, {std.max():.4f}]")

    feat_df, feat_source = load_ptbxl_plus_features(df["ecg_id"].values)
    feat_coverage = float(feat_df.notna().any(axis=1).mean())
    print(
        f"\nPTB-XL+ features ({feat_source}): shape={feat_df.shape}, "
        f"record coverage={feat_coverage:.4%}"
    )

    audit = {
        **age_stats,
        "ptbxl_plus_source": feat_source,
        "ptbxl_plus_num_features": int(feat_df.shape[1]),
        "ptbxl_plus_record_coverage": feat_coverage,
        "split_counts": {
            sp: {
                "n_ecgs": int((df["split"] == sp).sum()),
                "n_patients": int(df.loc[df["split"] == sp, "patient_id"].nunique()),
            }
            for sp in ["train", "val", "test"]
        },
    }
    with open(TABLES_DIR / "data_audit.json", "w") as f:
        json.dump(audit, f, indent=2)

    plot_age_distributions(df, FIGURES_DIR / "fig01_age_distributions.png")
    plot_prevalence_by_age(df, FIGURES_DIR / "fig02_prevalence_by_age.png")
    print(f"\nSaved Week 7 EDA figures to {FIGURES_DIR} and audit to {TABLES_DIR / 'data_audit.json'}.")


if __name__ == "__main__":
    main()
