"""Unit tests for patient-level bootstrap metrics and shortcut gap."""

import numpy as np

from src.evaluation.metrics import (
    patient_bootstrap_metrics,
    patient_bootstrap_shortcut_gap,
)


def test_patient_bootstrap_metrics_and_gap():
    rng = np.random.default_rng(7)
    n_patients = 120
    # 2 ECGs per patient
    patient_ids = np.repeat(np.arange(n_patients), 2)
    y = rng.integers(0, 2, size=(2 * n_patients, 5))
    # Correlated probabilities
    prob = np.clip(y * 0.6 + rng.uniform(0, 0.4, size=y.shape), 0.01, 0.99)

    res = patient_bootstrap_metrics(y, prob, patient_ids, n_bootstrap=100, seed=42)
    pt, lo, hi = res["auroc"]["MACRO"]
    assert 0.5 < lo <= pt <= hi <= 1.0

    matched_mask = np.zeros(len(patient_ids), dtype=bool)
    matched_mask[:120] = True
    gap = patient_bootstrap_shortcut_gap(
        y[:, 0], prob[:, 0], patient_ids, matched_mask, n_bootstrap=100, seed=42
    )
    g_pt, g_lo, g_hi = gap["gap_auroc"]
    assert g_lo <= g_pt <= g_hi
