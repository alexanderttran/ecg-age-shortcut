"""Step 4: Run E1–E5, sensitivity checks, failure ECG examples, and save all tables & figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ALT_AGE_BINS,
    ARTIFACTS_DIR,
    CACHE_DIR,
    DEFAULT_MATCH_TOL,
    FIGURES_DIR,
    SEEDS,
    SENSITIVITY_MATCH_TOLS,
    SUPERCLASSES,
    TABLES_DIR,
    ensure_dirs,
)
from src.evaluation.error_analysis import (
    compute_age_group_errors,
    select_failure_examples,
    select_validation_thresholds,
)
from src.evaluation.matching import age_match_class
from src.evaluation.metrics import (
    patient_bootstrap_metrics,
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

    # Load all model predictions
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

    # Mean-probability summary across 3 ResNet seeds (alongside per-seed metrics below)
    model_preds["resnet1d_3seed_mean"] = (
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

    # 3-seed mean ± std table for ResNet1D
    seed_sub = e12_df[e12_df["model"].isin([f"resnet1d_seed{s}" for s in SEEDS])]
    seed_agg = (
        seed_sub.groupby("class")[["auroc", "auprc"]]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    seed_agg.columns = ["_".join(c).rstrip("_") for c in seed_agg.columns]
    seed_agg.to_csv(TABLES_DIR / "e2_resnet1d_3seed_spread.csv", index=False)

    # =========================================================================
    # E3: Age-Matched Evaluation (±2 years) & Shortcut Gap (E2 - E3)
    # =========================================================================
    print("Running E3 (age-matched evaluation ±2y and paired bootstrap shortcut gaps)...")
    match_diag_rows = []
    matched_masks = {}
    for i, cls in enumerate(SUPERCLASSES):
        mres = age_match_class(y_test[:, i], ages_test, tolerance=DEFAULT_MATCH_TOL, seed=42)
        mask = np.zeros(len(df_test), dtype=bool)
        mask[mres.matched_indices] = True
        matched_masks[cls] = mask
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
            }
        )
    match_diag_df = pd.DataFrame(match_diag_rows)
    match_diag_df.to_csv(TABLES_DIR / "e3_matching_diagnostics.csv", index=False)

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

    plot_models = ["age_only", "lgbm_features", "resnet1d_3seed_mean"]
    plot_e1_e2_e3_comparison(
        e3_df[e3_df["model"].isin(plot_models)],
        FIGURES_DIR / "fig03_e1_e2_e3_shortcut_gaps.png",
    )

    # =========================================================================
    # E4: Error Rates by Age Group (Validation-Tuned Thresholds) & Failure ECGs
    # =========================================================================
    print("Running E4 (error rates by age group + qualitative failure ECG examples)...")
    e4_frames = []
    e4_alt_frames = []
    saved_thresholds = {}
    for m_name in ["age_only", "lgbm_features", "resnet1d_3seed_mean"]:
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

    # Qualitative failure examples from ResNet1D (3-seed mean)
    failures_df = select_failure_examples(
        df_test,
        y_test,
        model_preds["resnet1d_3seed_mean"][1],
        saved_thresholds["resnet1d_3seed_mean"],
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
    # E5: Linear Age Probe on Penultimate Embeddings (Trained vs Untrained)
    # =========================================================================
    print("Running E5 (Ridge linear age probe: trained seeds vs untrained network)...")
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
    # Sensitivity Checks: Matching Tolerances (±1, ±2, ±5y) & Excl. age==300
    # =========================================================================
    print("Running sensitivity checks (±1/±2/±5y tolerances & excluding age==300)...")
    sens_tol_rows = []
    resnet_tp = model_preds["resnet1d_3seed_mean"][1]
    for tol in SENSITIVITY_MATCH_TOLS:
        for i, cls in enumerate(SUPERCLASSES):
            mres = age_match_class(y_test[:, i], ages_test, tolerance=tol, seed=42)
            mask = np.zeros(len(df_test), dtype=bool)
            mask[mres.matched_indices] = True
            res = patient_bootstrap_shortcut_gap(
                y_test[:, i], resnet_tp[:, i], pts_test, mask, n_bootstrap=500
            )
            sens_tol_rows.append(
                {
                    "tolerance": tol,
                    "tolerance_label": f"±{int(tol)}y",
                    "class": cls,
                    "n_matched_pairs": mres.n_matched_pairs,
                    "full_auroc": res["full_auroc"][0],
                    "matched_auroc": res["matched_auroc"][0],
                    "gap_auroc": res["gap_auroc"][0],
                    "gap_ci_low": res["gap_auroc"][1],
                    "gap_ci_high": res["gap_auroc"][2],
                }
            )
    sens_tol_df = pd.DataFrame(sens_tol_rows)
    sens_tol_df.to_csv(TABLES_DIR / "sensitivity_matching_tolerances.csv", index=False)
    plot_sensitivity_tolerances(sens_tol_df, FIGURES_DIR / "fig07_sensitivity_tolerances.png")

    # Sensitivity: exclude de-identified age==300 records
    non_capped = ~df_test["is_age_capped"].values
    sens_cap_rows = []
    for i, cls in enumerate(SUPERCLASSES):
        mres = age_match_class(
            y_test[non_capped, i], ages_test[non_capped], tolerance=DEFAULT_MATCH_TOL, seed=42
        )
        mask = np.zeros(int(non_capped.sum()), dtype=bool)
        mask[mres.matched_indices] = True
        res = patient_bootstrap_shortcut_gap(
            y_test[non_capped, i],
            resnet_tp[non_capped, i],
            pts_test[non_capped],
            mask,
            n_bootstrap=500,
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
            }
        )
    pd.DataFrame(sens_cap_rows).to_csv(TABLES_DIR / "sensitivity_exclude_age300.csv", index=False)

    print("\n=== Core Evaluation Complete ===")
    print("Key E1/E2 Macro AUROC:")
    for m in ["age_only", "age_sex", "lgbm_features", "resnet1d_3seed_mean"]:
        r = e12_df[(e12_df["model"] == m) & (e12_df["class"] == "MACRO")].iloc[0]
        print(f"  {m:20s}: {r['auroc']:.4f} (95% CI [{r['auroc_ci_low']:.4f}, {r['auroc_ci_high']:.4f}])")

    print("\nKey E3 ResNet1D (3-seed mean) Shortcut Gaps (Full -> Matched, Gap):")
    for _, r in e3_df[e3_df["model"] == "resnet1d_3seed_mean"].iterrows():
        print(
            f"  {r['class']:5s}: {r['full_auroc']:.4f} -> {r['matched_auroc']:.4f} | "
            f"gap = {r['gap_auroc']:+.4f} [{r['gap_ci_low']:+.4f}, {r['gap_ci_high']:+.4f}]"
        )

    print("\nKey E5 Linear Age Probe (R² / MAE):")
    for _, r in probe_df.iterrows():
        print(
            f"  {r['model']:18s}: R²={r['r2']:.4f} [{r['r2_ci_low']:.4f}, {r['r2_ci_high']:.4f}] | "
            f"MAE={r['mae']:.2f}y [{r['mae_ci_low']:.2f}, {r['mae_ci_high']:.2f}]"
        )


if __name__ == "__main__":
    main()
