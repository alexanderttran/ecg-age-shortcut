"""Step 2: Train age-only, age+sex, and PTB-XL+ LightGBM feature baselines."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACTS_DIR, CACHE_DIR, CHECKPOINTS_DIR, SUPERCLASSES, TABLES_DIR, ensure_dirs
from src.data.preprocessing import load_ptbxl_plus_features
from src.evaluation.metrics import compute_multilabel_metrics
from src.models.baselines import train_age_baselines, train_feature_baseline


def main() -> None:
    ensure_dirs()
    df = pd.read_csv(CACHE_DIR / "metadata_clean.csv")
    y_test = df.loc[df["split"] == "test", SUPERCLASSES].values.astype(int)

    # 1. Age-only & age+sex logistic regression baselines
    print("Training age-only and age+sex logistic regression baselines...")
    age_res = train_age_baselines(df)
    for name, bundle in age_res.items():
        metrics = compute_multilabel_metrics(y_test, bundle["test_probs"])
        print(
            f"  [{name:10s}] Fold 10 Macro AUROC = {metrics['auroc']['MACRO']:.4f} | "
            + " ".join(f"{c}={metrics['auroc'][c]:.3f}" for c in SUPERCLASSES)
        )
        joblib.dump(bundle["models"], CHECKPOINTS_DIR / f"{name}_models.joblib")
        np.savez_compressed(
            ARTIFACTS_DIR / f"preds_{name}.npz",
            val_probs=bundle["val_probs"],
            test_probs=bundle["test_probs"],
        )

    # 2. LightGBM feature baseline on PTB-XL+ (no age/sex)
    print("\nTraining LightGBM feature baseline on PTB-XL+ ECG measurements...")
    feat_df, feat_source = load_ptbxl_plus_features(df["ecg_id"].values)
    lgb_bundle, imp_df = train_feature_baseline(df, feat_df, seed=42)
    lgb_metrics = compute_multilabel_metrics(y_test, lgb_bundle["test_probs"])
    print(
        f"  [lgbm_{feat_source}] Fold 10 Macro AUROC = {lgb_metrics['auroc']['MACRO']:.4f} | "
        + " ".join(f"{c}={lgb_metrics['auroc'][c]:.3f}" for c in SUPERCLASSES)
    )

    joblib.dump(
        {"models": lgb_bundle["models"], "feature_cols": lgb_bundle["feature_cols"], "source": feat_source},
        CHECKPOINTS_DIR / "lgbm_features_models.joblib",
    )
    np.savez_compressed(
        ARTIFACTS_DIR / "preds_lgbm_features.npz",
        val_probs=lgb_bundle["val_probs"],
        test_probs=lgb_bundle["test_probs"],
    )
    imp_df.sort_values(["class", "gain"], ascending=[True, False]).to_csv(
        TABLES_DIR / "lgbm_feature_importance.csv", index=False
    )
    print("Saved baseline checkpoints and predictions.")


if __name__ == "__main__":
    main()
