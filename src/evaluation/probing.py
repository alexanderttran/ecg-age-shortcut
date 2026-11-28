"""E5: Linear age probe (Ridge regression) on penultimate-layer embeddings."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import BOOTSTRAP_SEED, N_BOOTSTRAP
from src.evaluation.metrics import _build_patient_groups


def run_linear_age_probe(
    emb_train: np.ndarray,
    age_train: np.ndarray,
    emb_val: np.ndarray,
    age_val: np.ndarray,
    emb_test: np.ndarray,
    age_test: np.ndarray,
    patient_ids_test: np.ndarray,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0),
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, object]:
    """Fit Ridge regression predicting age from embeddings; tune alpha on fold 9, evaluate on fold 10."""
    best_alpha = None
    best_val_mae = float("inf")
    best_pipe = None

    for alpha in alphas:
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=float(alpha), random_state=42)),
            ]
        )
        pipe.fit(emb_train, age_train)
        val_pred = pipe.predict(emb_val)
        val_mae = float(mean_absolute_error(age_val, val_pred))
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_alpha = float(alpha)
            best_pipe = pipe

    test_pred = best_pipe.predict(emb_test)
    pt_r2 = float(r2_score(age_test, test_pred))
    pt_mae = float(mean_absolute_error(age_test, test_pred))

    # Patient-level bootstrap CIs
    groups = _build_patient_groups(np.asarray(patient_ids_test))
    n_patients = len(groups)
    rng = np.random.default_rng(seed)
    b_r2 = np.empty(n_bootstrap, dtype=np.float64)
    b_mae = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        sampled_pts = rng.integers(0, n_patients, size=n_patients)
        idx = np.concatenate([groups[p] for p in sampled_pts])
        b_r2[b] = r2_score(age_test[idx], test_pred[idx])
        b_mae[b] = mean_absolute_error(age_test[idx], test_pred[idx])

    r2_lo, r2_hi = np.nanpercentile(b_r2, [2.5, 97.5])
    mae_lo, mae_hi = np.nanpercentile(b_mae, [2.5, 97.5])

    return {
        "best_alpha": best_alpha,
        "val_mae": best_val_mae,
        "r2": (pt_r2, float(r2_lo), float(r2_hi)),
        "mae": (pt_mae, float(mae_lo), float(mae_hi)),
        "test_pred": test_pred.astype(np.float32),
        "model": best_pipe,
    }
