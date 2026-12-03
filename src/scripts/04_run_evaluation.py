"""Step 4: Run E1–E5, ResNet vs. LightGBM paired drop tests (95% & Bonferroni 99% CIs),
probability-age correlations, spectrum-shift diagnostics, sensitivity checks, and figures.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALT_AGE_BINS,
    ARTIFACTS_DIR,
    BOOTSTRAP_SEED,
    CACHE_DIR,
    DEFAULT_MATCH_TOL,
    DISEASE_CLASSES,
    FIGURES_DIR,
    N_BOOTSTRAP,
    SEEDS,
    SENSITIVITY_MATCH_TOLS,
    SUPERCLASSES,
    TABLES_DIR,
    ensure_dirs,
)
from src.data.preprocessing import load_ptbxl_plus_features
from src.evaluation.error_analysis import (
    compute_age_group_errors,
    select_failure_examples,
    select_validation_thresholds,
)
from src.evaluation.matching import age_match_class
from src.evaluation.metrics import (
    _build_patient_groups,
    patient_bootstrap_metrics,
    patient_bootstrap_model_drop_diff,
    patient_bootstrap_shortcut_gap,
)
from src.evaluation.probing import run_linear_age_probe
from src.visualization.plots import (
    plot_e1_e2_e3_comparison,
    plot_e4_errors_by_age,
    plot_e5_age_probe,
    plot_ecg_waveform,
    plot_sensitivity_tolerances,
)


def _load_preds(name: str):
    d = np.load(ARTIFACTS_DIR / f"preds_{name}.npz")
    return d["val_probs"], d["test_probs"]


def _paired_resnet_vs_lgbm_drop(
    y_col: np.ndarray,
    lgb_col: np.ndarray,
    seed_cols: List[np.ndarray],
    ens_col: np.ndarray,
    matched_mask: np.ndarray,
    boot_indices: List[np.ndarray],
) -> dict:
    """Delegate to patient_bootstrap_model_drop_diff for paired 95% and Bonferroni 99% CIs."""
    del ens_col  # computed internally as mean of seed_cols
    return patient_bootstrap_model_drop_diff(
        y_true=y_col,
        prob_a_list=seed_cols,
        prob_b=lgb_col,
        matched_mask=matched_mask,
        boot_indices=boot_indices,
    )


def run_matching_seed_sensitivity(
    y_test: np.ndarray,
    ages_test: np.ndarray,
    lgb_tp: np.ndarray,
    resnet_test_list: List[np.ndarray],
    n_seeds: int = 20,
    tolerance: float = DEFAULT_MATCH_TOL,
) -> pd.DataFrame:
    """Measure AUROC-drop stability across n_seeds independent random age-matching draws."""
    ens_tp = np.mean(resnet_test_list, axis=0)
    rows = []
    for i, cls in enumerate(SUPERCLASSES):
        lgb_drops, res_avg_drops, ens_drops, diffs_avg, diffs_ens = [], [], [], [], []
        for mseed in range(n_seeds):
            mres = age_match_class(y_test[:, i], ages_test, tolerance=tolerance, seed=mseed)
            idx = mres.matched_indices
            yi = y_test[:, i]
            ld = float(roc_auc_score(yi, lgb_tp[:, i]) - roc_auc_score(yi[idx], lgb_tp[idx, i]))
            ed = float(roc_auc_score(yi, ens_tp[:, i]) - roc_auc_score(yi[idx], ens_tp[idx, i]))
            rd = float(
                np.mean(
                    [
                        roc_auc_score(yi, sp[:, i]) - roc_auc_score(yi[idx], sp[idx, i])
                        for sp in resnet_test_list
                    ]
                )
            )
            lgb_drops.append(ld)
            res_avg_drops.append(rd)
            ens_drops.append(ed)
            diffs_avg.append(rd - ld)
            diffs_ens.append(ed - ld)
        rows.append(
            {
                "class": cls,
                "n_matching_seeds": n_seeds,
                "tolerance": tolerance,
                "lgbm_drop_mean": float(np.mean(lgb_drops)),
                "lgbm_drop_std": float(np.std(lgb_drops, ddof=1)),
                "resnet_3seed_avg_drop_mean": float(np.mean(res_avg_drops)),
                "resnet_3seed_avg_drop_std": float(np.std(res_avg_drops, ddof=1)),
                "diff_3seed_avg_mean": float(np.mean(diffs_avg)),
                "diff_3seed_avg_std": float(np.std(diffs_avg, ddof=1)),
                "diff_3seed_avg_min": float(np.min(diffs_avg)),
                "diff_3seed_avg_max": float(np.max(diffs_avg)),
                "n_draws_positive": int(sum(d > 0 for d in diffs_avg)),
                "diff_ensemble_mean": float(np.mean(diffs_ens)),
                "diff_ensemble_std": float(np.std(diffs_ens, ddof=1)),
            }
        )
    out_df = pd.DataFrame(rows)
    out_df.to_csv(TABLES_DIR / "sensitivity_matching_seeds.csv", index=False)
    return out_df


def _bootstrap_pearson_r(
    x: np.ndarray,
    y: np.ndarray,
    patient_ids: np.ndarray,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> Tuple[float, float, float]:
    """Compute Pearson r(x, y) with 95% patient-level bootstrap CI."""
    pt_r = float(np.corrcoef(x, y)[0, 1])
    groups = _build_patient_groups(np.asarray(patient_ids))
    n_pts = len(groups)
    rng = np.random.default_rng(seed)
    b_r = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        sampled = rng.integers(0, n_pts, size=n_pts)
        idx = np.concatenate([groups[p] for p in sampled])
        b_r[b] = np.corrcoef(x[idx], y[idx])[0, 1]
    lo, hi = np.nanpercentile(b_r, [2.5, 97.5])
    return pt_r, float(lo), float(hi)


def main() -> None:
    ensure_dirs()
    df = pd.read_csv(CACHE_DIR / "metadata_clean.csv")
    signals = np.load(CACHE_DIR / "signals_100hz.npy", mmap_mode="r")

    train_mask = (df["split"] == "train").values
    val_mask = (df["split"] == "val").values
    test_mask = (df["split"] == "test").values

    df_val = df.loc[val_mask].reset_index(drop=True)
    df_test = df.loc[test_mask].reset_index(drop=True)
    test_global_idx = np.where(test_mask)[0]

    y_val = df_val[SUPERCLASSES].values.astype(int)
    y_test = df_test[SUPERCLASSES].values.astype(int)
    ages_train = df.loc[train_mask, "age_clean"].values
    ages_val = df_val["age_clean"].values
    ages_test = df_test["age_clean"].values
    pts_test = df_test["patient_id"].values
    norm_only_test = df_test["is_norm_only"].values == 1

    model_preds = {
        "age_only": _load_preds("age_only"),
        "age_sex": _load_preds("age_sex"),
        "lgbm_features": _load_preds("lgbm_features"),
    }
    resnet_val_list = []
    resnet_test_list = []
    for seed in SEEDS:
        vp, tp = _load_preds(f"resnet1d_seed{seed}")
        model_preds[f"resnet1d_seed{seed}"] = (vp, tp)
        resnet_val_list.append(vp)
        resnet_test_list.append(tp)

    model_preds["resnet1d_3seed_ensemble"] = (
        np.mean(resnet_val_list, axis=0),
        np.mean(resnet_test_list, axis=0),
    )

    # =========================================================================
    # E1 & E2: Standard Fold-10 AUROC / AUPRC with 1,000x Patient Bootstrap CIs
    # =========================================================================
    print("Running E1 & E2 (standard Fold 10 AUROC/AUPRC with 1,000x patient bootstrap)...")
    e12_rows = []
    for m_name, (_, tp) in model_preds.items():
        boot = patient_bootstrap_metrics(y_test, tp, pts_test)
        for cls in list(SUPERCLASSES) + ["MACRO"]:
            a_pt, a_lo, a_hi = boot["auroc"][cls]
            p_pt, p_lo, p_hi = boot["auprc"][cls]
            e12_rows.append(
                {
                    "model": m_name,
                    "class": cls,
                    "auroc": a_pt,
                    "auroc_ci_low": a_lo,
                    "auroc_ci_high": a_hi,
                    "auprc": p_pt,
                    "auprc_ci_low": p_lo,
                    "auprc_ci_high": p_hi,
                }
            )
    e12_df = pd.DataFrame(e12_rows)
    e12_df.to_csv(TABLES_DIR / "e1_e2_standard_metrics.csv", index=False)

    seed_models = [f"resnet1d_seed{s}" for s in SEEDS]
    seed_sub = e12_df[e12_df["model"].isin(seed_models)]
    seed_agg = (
        seed_sub.groupby("class")[["auroc", "auprc"]]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    seed_agg.columns = ["_".join(c).rstrip("_") for c in seed_agg.columns]
    seed_agg.to_csv(TABLES_DIR / "e2_resnet1d_3seed_spread.csv", index=False)

    # =========================================================================
    # E3: Age-Matched Evaluation (±2 years) & AUROC Drop (E2 - E3)
    # =========================================================================
    print("Running E3 (age-matched evaluation ±2y and paired bootstrap AUROC drops)...")
    match_diag_rows = []
    matched_masks = {}
    for i, cls in enumerate(SUPERCLASSES):
        mres = age_match_class(y_test[:, i], ages_test, tolerance=DEFAULT_MATCH_TOL, seed=42)
        mask = np.zeros(len(df_test), dtype=bool)
        mask[mres.matched_indices] = True
        matched_masks[cls] = mask
        neg_all = np.where(y_test[:, i] == 0)[0]
        match_diag_rows.append(
            {
                "class": cls,
                "tolerance": DEFAULT_MATCH_TOL,
                "n_pos_total": mres.n_pos_total,
                "n_matched_pairs": mres.n_matched_pairs,
                "match_rate_pos": mres.match_rate_pos,
                "mean_age_pos": mres.mean_age_pos,
                "mean_age_neg": mres.mean_age_neg,
                "mean_abs_age_diff": mres.mean_abs_age_diff,
                "max_abs_age_diff": mres.max_abs_age_diff,
                "age_only_matched_auroc": mres.age_only_matched_auroc,
                "neg_mean_age_full": float(ages_test[neg_all].mean()),
                "neg_pct_norm_only_full": float(norm_only_test[neg_all].mean()),
                "neg_pct_norm_only_matched": float(norm_only_test[mres.neg_indices].mean()),
            }
        )
    pd.DataFrame(match_diag_rows).to_csv(TABLES_DIR / "e3_matching_diagnostics.csv", index=False)

    e3_rows = []
    for m_name, (_, tp) in model_preds.items():
        for i, cls in enumerate(SUPERCLASSES):
            res = patient_bootstrap_shortcut_gap(
                y_test[:, i], tp[:, i], pts_test, matched_masks[cls]
            )
            e3_rows.append(
                {
                    "model": m_name,
                    "class": cls,
                    "full_auroc": res["full_auroc"][0],
                    "full_ci_low": res["full_auroc"][1],
                    "full_ci_high": res["full_auroc"][2],
                    "matched_auroc": res["matched_auroc"][0],
                    "matched_ci_low": res["matched_auroc"][1],
                    "matched_ci_high": res["matched_auroc"][2],
                    "gap_auroc": res["gap_auroc"][0],
                    "gap_ci_low": res["gap_auroc"][1],
                    "gap_ci_high": res["gap_auroc"][2],
                }
            )
    e3_df = pd.DataFrame(e3_rows)
    e3_df.to_csv(TABLES_DIR / "e3_age_matched_gaps.csv", index=False)

    e3_seed_sub = e3_df[e3_df["model"].isin(seed_models)]
    e3_seed_agg = (
        e3_seed_sub.groupby("class")[["full_auroc", "matched_auroc", "gap_auroc"]]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    e3_seed_agg.columns = ["_".join(c).rstrip("_") for c in e3_seed_agg.columns]
    e3_seed_agg.to_csv(TABLES_DIR / "e3_resnet1d_3seed_spread.csv", index=False)

    # Paired bootstrap: (ResNet drop - LightGBM drop) with 95% and Bonferroni 99% CIs
    print("Running paired bootstrap (ResNet drop vs. LightGBM drop, 95% & Bonferroni 99% CIs)...")
    lgb_tp = model_preds["lgbm_features"][1]
    ens_tp = model_preds["resnet1d_3seed_ensemble"][1]
    groups = _build_patient_groups(pts_test)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot_indices = [
        np.concatenate([groups[p] for p in rng.integers(0, len(groups), size=len(groups))])
        for _ in range(N_BOOTSTRAP)
    ]

    diff_rows = []
    for i, cls in enumerate(SUPERCLASSES):
        res_d = _paired_resnet_vs_lgbm_drop(
            y_test[:, i],
            lgb_tp[:, i],
            [sp[:, i] for sp in resnet_test_list],
            ens_tp[:, i],
            matched_masks[cls],
            boot_indices,
        )
        diff_rows.append({"class": cls, **res_d})
    diff_df = pd.DataFrame(diff_rows)
    diff_df.to_csv(TABLES_DIR / "e3_resnet_vs_lgbm_diff.csv", index=False)

    # Disease vs NORM-only (removes comorbidity shift from negative pool)
    dvn_rows = []
    for cls in DISEASE_CLASSES:
        i = SUPERCLASSES.index(cls)
        sub_mask = (y_test[:, i] == 1) | norm_only_test
        y_sub = (y_test[sub_mask, i] == 1).astype(int)
        a_sub = ages_test[sub_mask]
        mr = age_match_class(y_sub, a_sub, tolerance=DEFAULT_MATCH_TOL, seed=42)
        for m_name, tp in [("lgbm_features", lgb_tp), ("resnet1d_3seed_ensemble", ens_tp)]:
            full_a = float(roc_auc_score(y_sub, tp[sub_mask, i]))
            mat_a = float(roc_auc_score(y_sub[mr.matched_indices], tp[sub_mask, i][mr.matched_indices]))
            dvn_rows.append(
                {
                    "model": m_name,
                    "class": cls,
                    "n_matched_pairs": mr.n_matched_pairs,
                    "full_auroc_vs_norm_only": full_a,
                    "matched_auroc_vs_norm_only": mat_a,
                    "drop_vs_norm_only": full_a - mat_a,
                }
            )
    pd.DataFrame(dvn_rows).to_csv(TABLES_DIR / "e3_disease_vs_norm_only.csv", index=False)

    plot_models = ["age_only", "lgbm_features", "resnet1d_3seed_ensemble"]
    plot_e1_e2_e3_comparison(
        e3_df[e3_df["model"].isin(plot_models)],
        FIGURES_DIR / "fig03_e1_e2_e3_shortcut_gaps.png",
    )

    # =========================================================================
    # E4: Error Rates by Age Group + Probability-Age Correlations + Failure ECGs
    # =========================================================================
    print("Running E4 (error rates by age group, prob-age correlations, and failure ECGs)...")
    e4_frames = []
    e4_alt_frames = []
    saved_thresholds = {}
    for m_name in ["age_only", "lgbm_features", "resnet1d_3seed_ensemble"]:
        vp, tp = model_preds[m_name]
        thr = select_validation_thresholds(y_val, vp)
        saved_thresholds[m_name] = thr

        err_df = compute_age_group_errors(df_test, y_test, tp, thr)
        err_df["model"] = m_name
        e4_frames.append(err_df)

        err_alt = compute_age_group_errors(df_test, y_test, tp, thr, age_bins=ALT_AGE_BINS)
        err_alt["model"] = m_name
        e4_alt_frames.append(err_alt)

    e4_all = pd.concat(e4_frames, ignore_index=True)
    e4_all.to_csv(TABLES_DIR / "e4_errors_by_age.csv", index=False)
    pd.concat(e4_alt_frames, ignore_index=True).to_csv(
        TABLES_DIR / "sensitivity_e4_alt_age_bins.csv", index=False
    )
    with open(TABLES_DIR / "val_thresholds.json", "w") as f:
        json.dump(saved_thresholds, f, indent=2)

    plot_e4_errors_by_age(e4_all, FIGURES_DIR / "fig04_e4_errors_by_age.png")

    # Reproducible probability-vs-age Pearson r table (all Fold 10 & strictly healthy NORM-only)
    corr_rows = []
    for m_name in ["lgbm_features", "resnet1d_3seed_ensemble"] + seed_models:
        tp = model_preds[m_name][1]
        for i, cls in enumerate(SUPERCLASSES):
            r_all, lo_all, hi_all = _bootstrap_pearson_r(tp[:, i], ages_test, pts_test)
            r_nrm, lo_nrm, hi_nrm = _bootstrap_pearson_r(
                tp[norm_only_test, i], ages_test[norm_only_test], pts_test[norm_only_test]
            )
            corr_rows.append(
                {
                    "model": m_name,
                    "class": cls,
                    "r_all": r_all,
                    "r_all_ci_low": lo_all,
                    "r_all_ci_high": hi_all,
                    "r_norm_only": r_nrm,
                    "r_norm_only_ci_low": lo_nrm,
                    "r_norm_only_ci_high": hi_nrm,
                }
            )
    pd.DataFrame(corr_rows).to_csv(TABLES_DIR / "e4_prob_age_correlations.csv", index=False)

    failures_df = select_failure_examples(
        df_test,
        y_test,
        model_preds["resnet1d_3seed_ensemble"][1],
        saved_thresholds["resnet1d_3seed_ensemble"],
        n_per_type=3,
    )
    failures_df.to_csv(TABLES_DIR / "e4_failure_examples.csv", index=False)
    for row_i, row in failures_df.iterrows():
        sig = signals[test_global_idx[int(row["test_row_idx"])]]
        title = (
            f"{row['failure_type']} | ecg_id={row['ecg_id']} | age={row['age']:.0f}y | "
            f"true={row['true_labels']} | P({row['target_class']})={row['pred_prob']:.3f} "
            f"(thr={row['threshold']:.3f})"
        )
        plot_ecg_waveform(
            sig,
            title=title,
            save_path=FIGURES_DIR / f"fig06_failure_{row_i}_{row['failure_type']}_ecg{row['ecg_id']}.png",
        )

    # =========================================================================
    # E5: Linear Age Probe on Penultimate Embeddings (+ PTB-XL+ Feature Reference)
    # =========================================================================
    print("Running E5 (Ridge linear age probe: trained seeds vs untrained + PTB-XL+ reference)...")
    probe_rows = []
    pred_trained_s42 = None
    pred_untrained = None

    probe_targets = [("untrained", "emb_resnet1d_untrained.npz")] + [
        (f"resnet1d_seed{s}", f"emb_resnet1d_seed{s}.npz") for s in SEEDS
    ]
    for label, fname in probe_targets:
        ed = np.load(ARTIFACTS_DIR / fname)
        res = run_linear_age_probe(
            ed["train_emb"],
            ages_train,
            ed["val_emb"],
            ages_val,
            ed["test_emb"],
            ages_test,
            pts_test,
        )
        probe_rows.append(
            {
                "model": label,
                "best_alpha": res["best_alpha"],
                "val_mae": res["val_mae"],
                "r2": res["r2"][0],
                "r2_ci_low": res["r2"][1],
                "r2_ci_high": res["r2"][2],
                "mae": res["mae"][0],
                "mae_ci_low": res["mae"][1],
                "mae_ci_high": res["mae"][2],
            }
        )
        if label == "untrained":
            pred_untrained = res["test_pred"]
        elif label == f"resnet1d_seed{SEEDS[0]}":
            pred_trained_s42 = res["test_pred"]

    feat_df, _ = load_ptbxl_plus_features(df["ecg_id"].values)
    imp = SimpleImputer(strategy="median")
    X_tr_f = imp.fit_transform(feat_df.loc[train_mask].values)
    X_va_f = imp.transform(feat_df.loc[val_mask].values)
    X_te_f = imp.transform(feat_df.loc[test_mask].values)
    res_feat = run_linear_age_probe(
        X_tr_f, ages_train, X_va_f, ages_val, X_te_f, ages_test, pts_test
    )
    probe_rows.append(
        {
            "model": "ptbxl_plus_features",
            "best_alpha": res_feat["best_alpha"],
            "val_mae": res_feat["val_mae"],
            "r2": res_feat["r2"][0],
            "r2_ci_low": res_feat["r2"][1],
            "r2_ci_high": res_feat["r2"][2],
            "mae": res_feat["mae"][0],
            "mae_ci_low": res_feat["mae"][1],
            "mae_ci_high": res_feat["mae"][2],
        }
    )

    probe_df = pd.DataFrame(probe_rows)
    probe_df.to_csv(TABLES_DIR / "e5_linear_age_probe.csv", index=False)
    plot_e5_age_probe(
        ages_test,
        pred_trained_s42,
        pred_untrained,
        probe_df,
        FIGURES_DIR / "fig05_e5_linear_age_probe.png",
    )

    # =========================================================================
    # Sensitivity Checks: ±0/±1/±2/±5y & Excl. age==300 (WITH Paired ResNet - LGB Test)
    # =========================================================================
    print("Running sensitivity checks (±0/±1/±2/±5y & excluding age==300, including paired ResNet-LGB)...")
    sens_tol_rows = []
    for tol in SENSITIVITY_MATCH_TOLS:
        for i, cls in enumerate(SUPERCLASSES):
            mres = age_match_class(y_test[:, i], ages_test, tolerance=tol, seed=42)
            mask = np.zeros(len(df_test), dtype=bool)
            mask[mres.matched_indices] = True
            res = patient_bootstrap_shortcut_gap(
                y_test[:, i], ens_tp[:, i], pts_test, mask, n_bootstrap=500
            )
            paired = _paired_resnet_vs_lgbm_drop(
                y_test[:, i],
                lgb_tp[:, i],
                [sp[:, i] for sp in resnet_test_list],
                ens_tp[:, i],
                mask,
                boot_indices,
            )
            sens_tol_rows.append(
                {
                    "tolerance": tol,
                    "tolerance_label": f"±{int(tol)}y",
                    "class": cls,
                    "n_matched_pairs": mres.n_matched_pairs,
                    "age_only_matched_auroc": mres.age_only_matched_auroc,
                    "full_auroc": res["full_auroc"][0],
                    "matched_auroc": res["matched_auroc"][0],
                    "gap_auroc": res["gap_auroc"][0],
                    "gap_ci_low": res["gap_auroc"][1],
                    "gap_ci_high": res["gap_auroc"][2],
                    **paired,
                }
            )
    sens_tol_df = pd.DataFrame(sens_tol_rows)
    sens_tol_df.to_csv(TABLES_DIR / "sensitivity_matching_tolerances.csv", index=False)
    plot_sensitivity_tolerances(sens_tol_df, FIGURES_DIR / "fig07_sensitivity_tolerances.png")

    non_capped = ~df_test["is_age_capped"].values
    groups_nc = _build_patient_groups(pts_test[non_capped])
    rng_nc = np.random.default_rng(BOOTSTRAP_SEED)
    boot_idx_nc = [
        np.concatenate([groups_nc[p] for p in rng_nc.integers(0, len(groups_nc), size=len(groups_nc))])
        for _ in range(N_BOOTSTRAP)
    ]

    sens_cap_rows = []
    for i, cls in enumerate(SUPERCLASSES):
        mres = age_match_class(
            y_test[non_capped, i], ages_test[non_capped], tolerance=DEFAULT_MATCH_TOL, seed=42
        )
        mask = np.zeros(int(non_capped.sum()), dtype=bool)
        mask[mres.matched_indices] = True
        res = patient_bootstrap_shortcut_gap(
            y_test[non_capped, i],
            ens_tp[non_capped, i],
            pts_test[non_capped],
            mask,
            n_bootstrap=500,
        )
        paired_nc = _paired_resnet_vs_lgbm_drop(
            y_test[non_capped, i],
            lgb_tp[non_capped, i],
            [sp[non_capped, i] for sp in resnet_test_list],
            ens_tp[non_capped, i],
            mask,
            boot_idx_nc,
        )
        sens_cap_rows.append(
            {
                "class": cls,
                "n_test_uncapped": int(non_capped.sum()),
                "n_matched_pairs": mres.n_matched_pairs,
                "full_auroc": res["full_auroc"][0],
                "matched_auroc": res["matched_auroc"][0],
                "gap_auroc": res["gap_auroc"][0],
                "gap_ci_low": res["gap_auroc"][1],
                "gap_ci_high": res["gap_auroc"][2],
                **paired_nc,
            }
        )
    sens_cap_df = pd.DataFrame(sens_cap_rows)
    sens_cap_df.to_csv(TABLES_DIR / "sensitivity_exclude_age300.csv", index=False)

    run_matching_seed_sensitivity(y_test, ages_test, lgb_tp, resnet_test_list, n_seeds=20)

    print("\n=== Core Evaluation Complete ===")
    print("E3 Paired Bootstrap (ResNet 3-seed avg − LightGBM) [95% CI] and [Bonferroni 99% CI]:")
    for _, r in diff_df.iterrows():
        print(
            f"  {r['class']:5s}: diff={r['diff_3seed_avg_minus_lgbm']:+.4f} "
            f"95%=[{r['diff_3seed_avg_ci95_low']:+.4f}, {r['diff_3seed_avg_ci95_high']:+.4f}] | "
            f"99%=[{r['diff_3seed_avg_ci99_low']:+.4f}, {r['diff_3seed_avg_ci99_high']:+.4f}]"
        )
    print("\nSensitivity Excluding age==300 (ResNet 3-seed avg − LightGBM):")
    for _, r in sens_cap_df.iterrows():
        print(
            f"  {r['class']:5s}: LGB={r['lgbm_drop']:.4f}, ResNet_avg={r['resnet_3seed_avg_drop']:.4f} | "
            f"diff={r['diff_3seed_avg_minus_lgbm']:+.4f} "
            f"95%=[{r['diff_3seed_avg_ci95_low']:+.4f}, {r['diff_3seed_avg_ci95_high']:+.4f}] | "
            f"99%=[{r['diff_3seed_avg_ci99_low']:+.4f}, {r['diff_3seed_avg_ci99_high']:+.4f}]"
        )


if __name__ == "__main__":
    main()
