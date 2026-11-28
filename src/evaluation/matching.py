"""Age-matched test subset construction (1-to-1 nearest-neighbor within ±tolerance years)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score


@dataclass
class AgeMatchResult:
    matched_indices: np.ndarray
    pos_indices: np.ndarray
    neg_indices: np.ndarray
    tolerance: float
    n_pos_total: int
    n_neg_total: int
    n_matched_pairs: int
    match_rate_pos: float
    mean_age_pos: float
    mean_age_neg: float
    mean_abs_age_diff: float
    max_abs_age_diff: float
    age_only_matched_auroc: float


def age_match_class(
    y_binary: np.ndarray,
    ages: np.ndarray,
    tolerance: float = 2.0,
    seed: int = 42,
) -> AgeMatchResult:
    """Pair positive and negative examples 1-to-1 without replacement within ±tolerance years.

    Uses sorted greedy matching on the 1D age axis (provably maximum cardinality for
    1D interval bipartite matching), with deterministic random tie-breaking for equal ages.
    """
    y_binary = np.asarray(y_binary, dtype=int)
    ages = np.asarray(ages, dtype=float)
    rng = np.random.default_rng(seed)

    pos_all = np.where(y_binary == 1)[0]
    neg_all = np.where(y_binary == 0)[0]

    # Deterministic random tie-breaking before sorting by age
    pos_perm = rng.permutation(pos_all)
    neg_perm = rng.permutation(neg_all)

    pos_sorted = pos_perm[np.argsort(ages[pos_perm], kind="mergesort")]
    neg_sorted = neg_perm[np.argsort(ages[neg_perm], kind="mergesort")]

    neg_ages = ages[neg_sorted]
    neg_used = np.zeros(len(neg_sorted), dtype=bool)

    matched_pos = []
    matched_neg = []
    diffs = []

    # Two-pointer window over sorted negatives; pick the closest unused negative in [a-tol, a+tol]
    left = 0
    n_neg = len(neg_sorted)
    for p_idx in pos_sorted:
        p_age = ages[p_idx]
        while left < n_neg and neg_ages[left] < p_age - tolerance:
            left += 1

        best_j = -1
        best_diff = tolerance + 1.0
        j = left
        while j < n_neg and neg_ages[j] <= p_age + tolerance:
            if not neg_used[j]:
                diff = abs(neg_ages[j] - p_age)
                if diff < best_diff:
                    best_diff = diff
                    best_j = j
                    if diff == 0.0:
                        break
            j += 1

        if best_j != -1:
            neg_used[best_j] = True
            matched_pos.append(int(p_idx))
            matched_neg.append(int(neg_sorted[best_j]))
            diffs.append(float(best_diff))

    pos_arr = np.asarray(matched_pos, dtype=np.int64)
    neg_arr = np.asarray(matched_neg, dtype=np.int64)
    matched_indices = np.concatenate([pos_arr, neg_arr])

    if len(pos_arr) > 0:
        mean_pos = float(ages[pos_arr].mean())
        mean_neg = float(ages[neg_arr].mean())
        mean_diff = float(np.mean(diffs))
        max_diff = float(np.max(diffs))
        age_auroc = float(roc_auc_score(y_binary[matched_indices], ages[matched_indices]))
    else:
        mean_pos = mean_neg = mean_diff = max_diff = age_auroc = float("nan")

    return AgeMatchResult(
        matched_indices=matched_indices,
        pos_indices=pos_arr,
        neg_indices=neg_arr,
        tolerance=float(tolerance),
        n_pos_total=len(pos_all),
        n_neg_total=len(neg_all),
        n_matched_pairs=len(pos_arr),
        match_rate_pos=float(len(pos_arr) / max(len(pos_all), 1)),
        mean_age_pos=mean_pos,
        mean_age_neg=mean_neg,
        mean_abs_age_diff=mean_diff,
        max_abs_age_diff=max_diff,
        age_only_matched_auroc=age_auroc,
    )
