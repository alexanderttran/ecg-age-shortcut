"""Unit tests for patient-level bootstrap metrics, single-model drops, and two-model paired drop CIs."""

import numpy as np

from src.evaluation.metrics import (
    _build_patient_groups,
    patient_bootstrap_metrics,
    patient_bootstrap_model_drop_diff,
    patient_bootstrap_shortcut_gap,
)


def test_patient_bootstrap_metrics_and_gap():
    rng = np.random.default_rng(7)
    n_patients = 120
    # 2 ECGs per patient
    patient_ids = np.repeat(np.arange(n_patients), 2)
    y = rng.integers(0, 2, size=(2 * n_patients, 5))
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


def test_patient_bootstrap_model_drop_diff():
    rng = np.random.default_rng(19)
    n_patients = 150
    patient_ids = np.repeat(np.arange(n_patients), 2)
    y = rng.integers(0, 2, size=2 * n_patients)
    matched_mask = np.zeros(len(y), dtype=bool)
    matched_mask[:150] = True

    # Model B performs similarly on full & matched; Model A degrades on matched subset
    prob_b = np.clip(y * 0.6 + rng.uniform(0, 0.4, size=len(y)), 0.01, 0.99)
    prob_a_seeds = []
    for _ in range(3):
        p = np.clip(y * 0.6 + rng.uniform(0, 0.4, size=len(y)), 0.01, 0.99)
        p[matched_mask] = rng.uniform(0, 1, size=int(matched_mask.sum()))
        prob_a_seeds.append(p)

    groups = _build_patient_groups(patient_ids)
    boot_indices = [
        np.concatenate([groups[p] for p in rng.integers(0, len(groups), size=len(groups))])
        for _ in range(200)
    ]

    res = patient_bootstrap_model_drop_diff(y, prob_a_seeds, prob_b, matched_mask, boot_indices)
    # 99% Bonferroni CI must be at least as wide as 95% CI, and Model A drop > Model B drop
    assert res["diff_3seed_avg_minus_lgbm"] > 0.1
    assert res["diff_3seed_avg_ci99_low"] <= res["diff_3seed_avg_ci95_low"]
    assert res["diff_3seed_avg_ci95_high"] <= res["diff_3seed_avg_ci99_high"]
    assert res["diff_ensemble_ci99_low"] <= res["diff_ensemble_ci95_low"]
    assert res["diff_ensemble_ci95_high"] <= res["diff_ensemble_ci99_high"]
