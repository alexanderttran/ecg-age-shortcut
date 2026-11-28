"""Age-only / age+sex logistic regression baselines and LightGBM PTB-XL+ feature baseline."""

from __future__ import annotations

from typing import Dict, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import SUPERCLASSES


def train_age_baselines(
    df: pd.DataFrame,
) -> Dict[str, dict]:
    """Train per-superclass logistic regression baselines on (1) age only and (2) age + sex."""
    train_mask = (df["split"] == "train").values
    val_mask = (df["split"] == "val").values
    test_mask = (df["split"] == "test").values

    y_train = df.loc[train_mask, SUPERCLASSES].values.astype(int)

    feature_sets = {
        "age_only": ["age_clean"],
        "age_sex": ["age_clean", "sex"],
    }

    results: Dict[str, dict] = {}
    for name, cols in feature_sets.items():
        X_train = df.loc[train_mask, cols].values.astype(float)
        X_val = df.loc[val_mask, cols].values.astype(float)
        X_test = df.loc[test_mask, cols].values.astype(float)

        models = {}
        val_probs = np.zeros((val_mask.sum(), len(SUPERCLASSES)), dtype=np.float32)
        test_probs = np.zeros((test_mask.sum(), len(SUPERCLASSES)), dtype=np.float32)

        for i, cls in enumerate(SUPERCLASSES):
            pipe = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
                ]
            )
            pipe.fit(X_train, y_train[:, i])
            models[cls] = pipe
            val_probs[:, i] = pipe.predict_proba(X_val)[:, 1]
            test_probs[:, i] = pipe.predict_proba(X_test)[:, 1]

        results[name] = {
            "models": models,
            "val_probs": val_probs,
            "test_probs": test_probs,
            "feature_cols": cols,
        }

    return results


def train_feature_baseline(
    df: pd.DataFrame,
    feat_df: pd.DataFrame,
    seed: int = 42,
) -> Tuple[dict, pd.DataFrame]:
    """Train per-superclass LightGBM classifiers on PTB-XL+ ECG features (no age/sex)."""
    train_mask = (df["split"] == "train").values
    val_mask = (df["split"] == "val").values
    test_mask = (df["split"] == "test").values

    X_train = feat_df.loc[train_mask]
    X_val = feat_df.loc[val_mask]
    X_test = feat_df.loc[test_mask]

    y_train = df.loc[train_mask, SUPERCLASSES].values.astype(int)
    y_val = df.loc[val_mask, SUPERCLASSES].values.astype(int)

    models = {}
    val_probs = np.zeros((val_mask.sum(), len(SUPERCLASSES)), dtype=np.float32)
    test_probs = np.zeros((test_mask.sum(), len(SUPERCLASSES)), dtype=np.float32)
    importance_rows = []

    for i, cls in enumerate(SUPERCLASSES):
        clf = lgb.LGBMClassifier(
            n_estimators=1500,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(
            X_train,
            y_train[:, i],
            eval_set=[(X_val, y_val[:, i])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        models[cls] = clf
        val_probs[:, i] = clf.predict_proba(X_val)[:, 1]
        test_probs[:, i] = clf.predict_proba(X_test)[:, 1]

        imp = clf.booster_.feature_importance(importance_type="gain")
        for feat_name, gain in zip(feat_df.columns, imp):
            importance_rows.append({"class": cls, "feature": feat_name, "gain": float(gain)})

    bundle = {
        "models": models,
        "val_probs": val_probs,
        "test_probs": test_probs,
        "feature_cols": list(feat_df.columns),
    }
    imp_df = pd.DataFrame(importance_rows)
    return bundle, imp_df
