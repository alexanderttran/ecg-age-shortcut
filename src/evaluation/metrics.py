"""Multi-label AUROC/AUPRC metrics and 1,000x patient-level bootstrap confidence intervals."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import BOOTSTRAP_SEED, N_BOOTSTRAP, SUPERCLASSES


def _safe_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def _safe_auprc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_prob))


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    classes: Sequence[str] = SUPERCLASSES,
) -> Dict[str, Dict[str, float]]:
    """Compute per-class and macro AUROC and AUPRC."""
    aurocs = {}
    auprcs = {}
    for i, cls in enumerate(classes):
        aurocs[cls] = _safe_auroc(y_true[:, i], y_prob[:, i])
        auprcs[cls] = _safe_auprc(y_true[:, i], y_prob[:, i])

    aurocs["MACRO"] = float(np.nanmean(list(aurocs.values())))
    auprcs["MACRO"] = float(np.nanmean(list(auprcs.values())))
    return {"auroc": aurocs, "auprc": auprcs}


def _build_patient_groups(patient_ids: np.ndarray) -> List[np.ndarray]:
    """Group row indices by unique patient_id for fast patient-level bootstrap sampling."""
    order = np.argsort(patient_ids, kind="mergesort")
    sorted_ids = patient_ids[order]
    _, split_idx = np.unique(sorted_ids, return_index=True)
    return np.split(order, split_idx[1:])


def patient_bootstrap_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: np.ndarray,
    classes: Sequence[str] = SUPERCLASSES,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Dict[str, Tuple[float, float, float]]]:
    """Compute point estimates and 95% patient-level bootstrap CIs for AUROC & AUPRC.

    Returns dict[metric][class] = (point, ci_low, ci_high).
    """
    point = compute_multilabel_metrics(y_true, y_prob, classes=classes)
    groups = _build_patient_groups(np.asarray(patient_ids))
    n_patients = len(groups)
    rng = np.random.default_rng(seed)

    keys = list(classes) + ["MACRO"]
    boot_auroc = {k: np.empty(n_bootstrap, dtype=np.float64) for k in keys}
    boot_auprc = {k: np.empty(n_bootstrap, dtype=np.float64) for k in keys}

    for b in range(n_bootstrap):
        sampled_pts = rng.integers(0, n_patients, size=n_patients)
        row_idx = np.concatenate([groups[p] for p in sampled_pts])
        yb = y_true[row_idx]
        pb = y_prob[row_idx]

        cls_aurocs = []
        cls_auprcs = []
        for i, cls in enumerate(classes):
            a = _safe_auroc(yb[:, i], pb[:, i])
            ap = _safe_auprc(yb[:, i], pb[:, i])
            boot_auroc[cls][b] = a
            boot_auprc[cls][b] = ap
            cls_aurocs.append(a)
            cls_auprcs.append(ap)

        boot_auroc["MACRO"][b] = float(np.nanmean(cls_aurocs))
        boot_auprc["MACRO"][b] = float(np.nanmean(cls_auprcs))

    out: Dict[str, Dict[str, Tuple[float, float, float]]] = {"auroc": {}, "auprc": {}}
    for k in keys:
        lo_a, hi_a = np.nanpercentile(boot_auroc[k], [2.5, 97.5])
        lo_p, hi_p = np.nanpercentile(boot_auprc[k], [2.5, 97.5])
        out["auroc"][k] = (point["auroc"][k], float(lo_a), float(hi_a))
        out["auprc"][k] = (point["auprc"][k], float(lo_p), float(hi_p))

    return out


def patient_bootstrap_binary_metric(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Tuple[float, float, float]]:
    """Single-class patient-level bootstrap for AUROC and AUPRC."""
    pt_auroc = _safe_auroc(y_true, y_prob)
    pt_auprc = _safe_auprc(y_true, y_prob)

    groups = _build_patient_groups(np.asarray(patient_ids))
    n_patients = len(groups)
    rng = np.random.default_rng(seed)

    b_auroc = np.empty(n_bootstrap, dtype=np.float64)
    b_auprc = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        sampled_pts = rng.integers(0, n_patients, size=n_patients)
        idx = np.concatenate([groups[p] for p in sampled_pts])
        b_auroc[b] = _safe_auroc(y_true[idx], y_prob[idx])
        b_auprc[b] = _safe_auprc(y_true[idx], y_prob[idx])

    lo_a, hi_a = np.nanpercentile(b_auroc, [2.5, 97.5])
    lo_p, hi_p = np.nanpercentile(b_auprc, [2.5, 97.5])
    return {
        "auroc": (pt_auroc, float(lo_a), float(hi_a)),
        "auprc": (pt_auprc, float(lo_p), float(hi_p)),
    }


def patient_bootstrap_shortcut_gap(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: np.ndarray,
    matched_mask: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> Dict[str, Tuple[float, float, float]]:
    """Compute E2 (full), E3 (matched), and gap (E2 - E3) AUROC with paired patient-level bootstrap CIs."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    matched_mask = np.asarray(matched_mask, dtype=bool)
    patient_ids = np.asarray(patient_ids)

    pt_full = _safe_auroc(y_true, y_prob)
    pt_matched = _safe_auroc(y_true[matched_mask], y_prob[matched_mask])
    pt_gap = pt_full - pt_matched

    groups = _build_patient_groups(patient_ids)
    n_patients = len(groups)
    rng = np.random.default_rng(seed)

    b_full = np.empty(n_bootstrap, dtype=np.float64)
    b_matched = np.empty(n_bootstrap, dtype=np.float64)
    b_gap = np.empty(n_bootstrap, dtype=np.float64)

    for b in range(n_bootstrap):
        sampled_pts = rng.integers(0, n_patients, size=n_patients)
        idx = np.concatenate([groups[p] for p in sampled_pts])
        af = _safe_auroc(y_true[idx], y_prob[idx])
        sub_mask = matched_mask[idx]
        am = _safe_auroc(y_true[idx][sub_mask], y_prob[idx][sub_mask])
        b_full[b] = af
        b_matched[b] = am
        b_gap[b] = af - am

    def _ci(pt, arr):
        lo, hi = np.nanpercentile(arr, [2.5, 97.5])
        return (float(pt), float(lo), float(hi))

    return {
        "full_auroc": _ci(pt_full, b_full),
        "matched_auroc": _ci(pt_matched, b_matched),
        "gap_auroc": _ci(pt_gap, b_gap),
    }


def patient_bootstrap_model_drop_diff(
    y_true: np.ndarray,
    prob_a_list: Sequence[np.ndarray],
    prob_b: np.ndarray,
    matched_mask: np.ndarray,
    boot_indices: Sequence[np.ndarray],
) -> Dict[str, float]:
    """Paired patient-level bootstrap for (mean AUROC drop of model A seeds minus AUROC drop of model B).

    Also computes the difference for the probability ensemble of model A seeds, returning
    both 95% and Bonferroni 99% percentile CIs.
    """
    y_true = np.asarray(y_true)
    matched_mask = np.asarray(matched_mask, dtype=bool)
    prob_b = np.asarray(prob_b)
    prob_a_arrs = [np.asarray(p) for p in prob_a_list]
    prob_a_ens = np.mean(prob_a_arrs, axis=0)

    drop_b = float(_safe_auroc(y_true, prob_b) - _safe_auroc(y_true[matched_mask], prob_b[matched_mask]))
    drop_a_ens = float(
        _safe_auroc(y_true, prob_a_ens) - _safe_auroc(y_true[matched_mask], prob_a_ens[matched_mask])
    )
    drops_a = [
        float(_safe_auroc(y_true, p) - _safe_auroc(y_true[matched_mask], p[matched_mask]))
        for p in prob_a_arrs
    ]
    drop_a_avg = float(np.mean(drops_a))
    drop_a_std = float(np.std(drops_a, ddof=1)) if len(drops_a) > 1 else 0.0

    n_b = len(boot_indices)
    b_diff_ens = np.empty(n_b, dtype=np.float64)
    b_diff_avg = np.empty(n_b, dtype=np.float64)
    for b, idx in enumerate(boot_indices):
        sm = matched_mask[idx]
        yi = y_true[idx]
        db = _safe_auroc(yi, prob_b[idx]) - _safe_auroc(yi[sm], prob_b[idx][sm])
        de = _safe_auroc(yi, prob_a_ens[idx]) - _safe_auroc(yi[sm], prob_a_ens[idx][sm])
        da = float(
            np.mean([_safe_auroc(yi, p[idx]) - _safe_auroc(yi[sm], p[idx][sm]) for p in prob_a_arrs])
        )
        b_diff_ens[b] = de - db
        b_diff_avg[b] = da - db

    lo95_e, hi95_e = np.nanpercentile(b_diff_ens, [2.5, 97.5])
    lo99_e, hi99_e = np.nanpercentile(b_diff_ens, [0.5, 99.5])
    lo95_a, hi95_a = np.nanpercentile(b_diff_avg, [2.5, 97.5])
    lo99_a, hi99_a = np.nanpercentile(b_diff_avg, [0.5, 99.5])

    return {
        "lgbm_drop": drop_b,
        "resnet_3seed_avg_drop": drop_a_avg,
        "resnet_3seed_std_drop": drop_a_std,
        "diff_3seed_avg_minus_lgbm": drop_a_avg - drop_b,
        "diff_3seed_avg_ci95_low": float(lo95_a),
        "diff_3seed_avg_ci95_high": float(hi95_a),
        "diff_3seed_avg_ci99_low": float(lo99_a),
        "diff_3seed_avg_ci99_high": float(hi99_a),
        "resnet_ensemble_drop": drop_a_ens,
        "diff_ensemble_minus_lgbm": drop_a_ens - drop_b,
        "diff_ensemble_ci95_low": float(lo95_e),
        "diff_ensemble_ci95_high": float(hi95_e),
        "diff_ensemble_ci99_low": float(lo99_e),
        "diff_ensemble_ci99_high": float(hi99_e),
    }
