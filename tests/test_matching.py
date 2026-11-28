"""Unit tests for age-matched subset construction."""

import numpy as np

from src.evaluation.matching import age_match_class


def test_age_match_invariants_and_balance():
    rng = np.random.default_rng(123)
    # Positives are much older than negatives on average
    ages_pos = rng.normal(72, 8, size=150)
    ages_neg = rng.normal(52, 12, size=400)
    y = np.concatenate([np.ones(150, dtype=int), np.zeros(400, dtype=int)])
    ages = np.concatenate([ages_pos, ages_neg])

    res = age_match_class(y, ages, tolerance=2.0, seed=42)

    assert res.n_matched_pairs > 50
    assert len(res.matched_indices) == 2 * res.n_matched_pairs
    # Strictly 1-to-1 without replacement
    assert len(np.unique(res.matched_indices)) == len(res.matched_indices)
    # Every pair within tolerance
    assert res.max_abs_age_diff <= 2.0 + 1e-9
    # Age alone should carry ~0.50 AUROC on the matched subset
    assert abs(res.age_only_matched_auroc - 0.5) < 0.05
