"""E4: Validation-tuned thresholds, error rates by age group, and qualitative failure cases."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from src.config import AGE_BINS, DISEASE_CLASSES, SUPERCLASSES


def select_validation_thresholds(
    y_val: np.ndarray,
    prob_val: np.ndarray,
    classes: Sequence[str] = SUPERCLASSES,
) -> Dict[str, float]:
    """Select per-class decision threshold maximizing Youden's J (TPR - FPR) on validation fold."""
    thresholds: Dict[str, float] = {}
    for i, cls in enumerate(classes):
        fpr, tpr, thr = roc_curve(y_val[:, i], prob_val[:, i])
        j_scores = tpr - fpr
        best_idx = int(np.argmax(j_scores))
        thresholds[cls] = float(thr[best_idx])
    return thresholds


def _wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def compute_age_group_errors(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    prob_test: np.ndarray,
    thresholds: Dict[str, float],
    classes: Sequence[str] = SUPERCLASSES,
    age_bins: Sequence[Tuple[float, float, str]] = AGE_BINS,
) -> pd.DataFrame:
    """Compute FPR on NORM-only patients and FNR on diseased patients across age groups with Wilson 95% CIs."""
    ages = df_test["age_clean"].values
    is_norm_only = df_test["is_norm_only"].values == 1

    preds = np.zeros_like(y_test, dtype=int)
    for i, cls in enumerate(classes):
        preds[:, i] = (prob_test[:, i] >= thresholds[cls]).astype(int)

    rows: List[dict] = []
    for lo, hi, label in age_bins:
        in_bin = (ages >= lo) & (ages < hi)
        norm_bin = in_bin & is_norm_only
        n_norm = int(norm_bin.sum())

        # Any-disease FPR on NORM-only patients (flagged as any of MI, STTC, CD, HYP)
        disease_idx = [classes.index(c) for c in DISEASE_CLASSES if c in classes]
        any_disease_pred = preds[:, disease_idx].any(axis=1)
        any_disease_true = y_test[:, disease_idx].any(axis=1)

        k_fp_any = int(any_disease_pred[norm_bin].sum()) if n_norm > 0 else 0
        fpr_any = float(k_fp_any / n_norm) if n_norm > 0 else float("nan")
        fpr_lo, fpr_hi = _wilson_ci(k_fp_any, n_norm)

        dis_bin = in_bin & any_disease_true
        n_dis = int(dis_bin.sum())
        k_fn_any = int((~any_disease_pred[dis_bin]).sum()) if n_dis > 0 else 0
        fnr_any = float(k_fn_any / n_dis) if n_dis > 0 else float("nan")
        fnr_lo, fnr_hi = _wilson_ci(k_fn_any, n_dis)

        rows.append(
            {
                "age_group": label,
                "class": "ANY_DISEASE",
                "n_norm_only": n_norm,
                "n_fp_norm_only": k_fp_any,
                "fpr_norm_only": fpr_any,
                "fpr_ci_low": fpr_lo,
                "fpr_ci_high": fpr_hi,
                "n_diseased": n_dis,
                "n_fn_diseased": k_fn_any,
                "fnr_diseased": fnr_any,
                "fnr_ci_low": fnr_lo,
                "fnr_ci_high": fnr_hi,
            }
        )

        for cls in DISEASE_CLASSES:
            if cls not in classes:
                continue
            ci = classes.index(cls)
            k_fp_c = int(preds[norm_bin, ci].sum()) if n_norm > 0 else 0
            fpr_c = float(k_fp_c / n_norm) if n_norm > 0 else float("nan")
            fpr_c_lo, fpr_c_hi = _wilson_ci(k_fp_c, n_norm)

            pos_bin = in_bin & (y_test[:, ci] == 1)
            n_pos = int(pos_bin.sum())
            k_fn_c = int((preds[pos_bin, ci] == 0).sum()) if n_pos > 0 else 0
            fnr_c = float(k_fn_c / n_pos) if n_pos > 0 else float("nan")
            fnr_c_lo, fnr_c_hi = _wilson_ci(k_fn_c, n_pos)

            rows.append(
                {
                    "age_group": label,
                    "class": cls,
                    "n_norm_only": n_norm,
                    "n_fp_norm_only": k_fp_c,
                    "fpr_norm_only": fpr_c,
                    "fpr_ci_low": fpr_c_lo,
                    "fpr_ci_high": fpr_c_hi,
                    "n_diseased": n_pos,
                    "n_fn_diseased": k_fn_c,
                    "fnr_diseased": fnr_c,
                    "fnr_ci_low": fnr_c_lo,
                    "fnr_ci_high": fnr_c_hi,
                }
            )

    return pd.DataFrame(rows)


def select_failure_examples(
    df_test: pd.DataFrame,
    y_test: np.ndarray,
    prob_test: np.ndarray,
    thresholds: Dict[str, float],
    classes: Sequence[str] = SUPERCLASSES,
    n_per_type: int = 3,
) -> pd.DataFrame:
    """Select illustrative shortcut failures:
    1. Healthy older patients (age >= 75, NORM-only) falsely flagged with high disease probability.
    2. Younger diseased patients (age < 50, MI/STTC/CD/HYP) missed with low predicted probability.
    """
    ages = df_test["age_clean"].values
    is_norm_only = df_test["is_norm_only"].values == 1
    disease_idx = [classes.index(c) for c in DISEASE_CLASSES if c in classes]

    records = []

    # Type 1: Older healthy false positives
    older_norm = np.where(is_norm_only & (ages >= 75))[0]
    if len(older_norm) > 0:
        max_dis_prob = prob_test[older_norm][:, disease_idx].max(axis=1)
        order = np.argsort(-max_dis_prob)[:n_per_type]
        for rank in order:
            idx = int(older_norm[rank])
            best_c = DISEASE_CLASSES[int(np.argmax(prob_test[idx, disease_idx]))]
            ci = classes.index(best_c)
            records.append(
                {
                    "failure_type": "older_healthy_fp",
                    "test_row_idx": idx,
                    "ecg_id": int(df_test.iloc[idx]["ecg_id"]),
                    "patient_id": float(df_test.iloc[idx]["patient_id"]),
                    "age": float(ages[idx]),
                    "sex": float(df_test.iloc[idx]["sex"]),
                    "true_labels": "NORM",
                    "target_class": best_c,
                    "pred_prob": float(prob_test[idx, ci]),
                    "threshold": float(thresholds[best_c]),
                }
            )

    # Type 2: Younger diseased false negatives
    young_mask = ages < 50
    fn_candidates = []
    for cls in DISEASE_CLASSES:
        ci = classes.index(cls)
        idx_list = np.where(young_mask & (y_test[:, ci] == 1) & (prob_test[:, ci] < thresholds[cls]))[0]
        for idx in idx_list:
            fn_candidates.append((float(prob_test[idx, ci]), int(idx), cls))
    fn_candidates.sort(key=lambda t: t[0])

    seen_ecgs = set()
    for prob_val, idx, cls in fn_candidates:
        ecg_id = int(df_test.iloc[idx]["ecg_id"])
        if ecg_id in seen_ecgs:
            continue
        seen_ecgs.add(ecg_id)
        true_lbls = ",".join([c for i, c in enumerate(classes) if y_test[idx, i] == 1])
        records.append(
            {
                "failure_type": "younger_diseased_fn",
                "test_row_idx": idx,
                "ecg_id": ecg_id,
                "patient_id": float(df_test.iloc[idx]["patient_id"]),
                "age": float(ages[idx]),
                "sex": float(df_test.iloc[idx]["sex"]),
                "true_labels": true_lbls,
                "target_class": cls,
                "pred_prob": prob_val,
                "threshold": float(thresholds[cls]),
            }
        )
        if len([r for r in records if r["failure_type"] == "younger_diseased_fn"]) >= n_per_type:
            break

    return pd.DataFrame(records)
