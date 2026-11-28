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
