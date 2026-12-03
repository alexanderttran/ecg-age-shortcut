"""Publication-ready visualization helpers for EDA, E1–E5, sensitivity checks, and ECG examples."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import AGE_BINS, DISEASE_CLASSES, LEAD_NAMES, SAMPLING_RATE, SUPERCLASSES

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)


def plot_age_distributions(df: pd.DataFrame, save_path: Path) -> None:
    """Week 7 first look: age distribution of each disease superclass vs NORM + prevalence by age."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True, sharey=True)
    norm_ages = df.loc[df["is_norm_only"] == 1, "age_clean"]

    for ax, cls in zip(axes.flat, DISEASE_CLASSES):
        cls_ages = df.loc[df[cls] == 1, "age_clean"]
        sns.kdeplot(norm_ages, ax=ax, label=f"NORM-only (n={len(norm_ages)}, med={norm_ages.median():.0f}y)", fill=True, alpha=0.25, color="#2b7bba")
        sns.kdeplot(cls_ages, ax=ax, label=f"{cls} (n={len(cls_ages)}, med={cls_ages.median():.0f}y)", fill=True, alpha=0.25, color="#d95f02")
        ax.set_title(f"Age Distribution: {cls} vs NORM-only")
        ax.set_xlabel("Age (years)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8.5, loc="upper left")

    fig.suptitle("PTB-XL Age Distributions by Diagnostic Superclass (All Splits)", y=1.01, fontsize=13)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_prevalence_by_age(df: pd.DataFrame, save_path: Path) -> None:
    """Plot superclass prevalence across age groups."""
    rows = []
    ages = df["age_clean"].values
    for lo, hi, label in AGE_BINS:
        m = (ages >= lo) & (ages < hi)
        for cls in SUPERCLASSES:
            rows.append({"age_group": label, "class": cls, "prevalence": float(df.loc[m, cls].mean())})
    prev_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(data=prev_df, x="age_group", y="prevalence", hue="class", ax=ax)
    ax.set_title("Superclass Prevalence Across Age Groups in PTB-XL")
    ax.set_xlabel("Age Group (years)")
    ax.set_ylabel("Prevalence (proportion of ECGs)")
    ax.set_ylim(0, 1.0)
    ax.legend(title="Superclass", ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_e1_e2_e3_comparison(gap_df: pd.DataFrame, save_path: Path) -> None:
    """Two-panel figure: (left) Full vs Age-Matched AUROC; (right) AUROC Drop (E2 - E3) with 95% CI."""
    models = gap_df["model"].unique().tolist()
    classes = [c for c in SUPERCLASSES if c in gap_df["class"].values]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Panel 1: Full vs Matched AUROC per class for each model
    x = np.arange(len(classes))
    width = 0.8 / max(len(models), 1)
    palette = sns.color_palette("Set2", n_colors=len(models))

    for m_idx, model in enumerate(models):
        sub = gap_df[gap_df["model"] == model].set_index("class").reindex(classes)
        offset = (m_idx - (len(models) - 1) / 2) * width
        ax1.bar(
            x + offset,
            sub["full_auroc"],
            width=width * 0.9,
            color=palette[m_idx],
            alpha=0.85,
            label=f"{model} (full)",
        )
        ax1.scatter(
            x + offset,
            sub["matched_auroc"],
            color="black",
            marker="D",
            s=28,
            zorder=5,
            label="age-matched (±2y)" if m_idx == 0 else None,
        )

    ax1.axhline(0.5, color="gray", linestyle="--", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(classes)
    ax1.set_ylim(0.45, 1.0)
    ax1.set_ylabel("AUROC")
    ax1.set_title("E1/E2/E3: Standard (bars) vs. Age-Matched (markers) AUROC")
    ax1.legend(fontsize=8, loc="lower right")

    # Panel 2: AUROC drop under age matching (E2 - E3) with 95% CI error bars
    for m_idx, model in enumerate(models):
        sub = gap_df[gap_df["model"] == model].set_index("class").reindex(classes)
        offset = (m_idx - (len(models) - 1) / 2) * width
        yerr_lo = np.maximum(0, sub["gap_auroc"] - sub["gap_ci_low"])
        yerr_hi = np.maximum(0, sub["gap_ci_high"] - sub["gap_auroc"])
        ax2.errorbar(
            x + offset,
            sub["gap_auroc"],
            yerr=[yerr_lo, yerr_hi],
            fmt="o",
            capsize=3,
            color=palette[m_idx],
            label=model,
            markersize=6,
            linewidth=1.5,
        )

    ax2.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(classes)
    ax2.set_ylabel("AUROC Drop (Full − Age-Matched)")
    ax2.set_title("AUROC Drop Under Age Matching (E2 − E3) with 95% CI")
    ax2.legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_e4_errors_by_age(err_df: pd.DataFrame, save_path: Path) -> None:
    """Plot FPR on NORM-only patients and FNR on diseased patients across age groups with Wilson 95% CIs."""
    sub = err_df[err_df["class"] == "ANY_DISEASE"].copy()
    age_order = [b[2] for b in AGE_BINS if b[2] in sub["age_group"].values]
    models = sub["model"].unique().tolist()
    x = np.arange(len(age_order))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)

    # Annotate sample sizes on x-axis labels
    first_m = sub[sub["model"] == models[0]].set_index("age_group").reindex(age_order)
    xlabels_fp = [f"{ag}\n(n={int(first_m.loc[ag, 'n_norm_only'])})" for ag in age_order]
    xlabels_fn = [f"{ag}\n(n={int(first_m.loc[ag, 'n_diseased'])})" for ag in age_order]

    for m_idx, model in enumerate(models):
        m_df = sub[sub["model"] == model].set_index("age_group").reindex(age_order)
        dx = (m_idx - (len(models) - 1) / 2) * 0.08
        if "fpr_ci_low" in m_df.columns:
            yerr_fp = [
                np.maximum(0, m_df["fpr_norm_only"] - m_df["fpr_ci_low"]),
                np.maximum(0, m_df["fpr_ci_high"] - m_df["fpr_norm_only"]),
            ]
            yerr_fn = [
                np.maximum(0, m_df["fnr_diseased"] - m_df["fnr_ci_low"]),
                np.maximum(0, m_df["fnr_ci_high"] - m_df["fnr_diseased"]),
            ]
        else:
            yerr_fp = yerr_fn = None

        ax1.errorbar(
            x + dx, m_df["fpr_norm_only"], yerr=yerr_fp, marker="o", capsize=3, label=model
        )
        ax2.errorbar(
            x + dx, m_df["fnr_diseased"], yerr=yerr_fn, marker="s", capsize=3, label=model
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels_fp)
    ax1.set_title("FPR on Healthy (NORM-only) Patients by Age (95% Wilson CI)")
    ax1.set_xlabel("Age Group (years)")
    ax1.set_ylabel("Error Rate")
    ax1.set_ylim(-0.02, 1.04)
    ax1.legend(fontsize=8.5, loc="upper left")

    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels_fn)
    ax2.set_title("FNR on Diseased Patients by Age (95% Wilson CI)")
    ax2.set_xlabel("Age Group (years)")
    ax2.legend(fontsize=8.5, loc="upper right")

    fig.suptitle("E4: False-Positive and False-Negative Rates Across Age Groups (Fold 10)", y=1.02)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_e5_age_probe(
    age_true: np.ndarray,
    age_pred_trained: np.ndarray,
    age_pred_untrained: np.ndarray,
    probe_df: pd.DataFrame,
    save_path: Path,
) -> None:
    """Scatter of true vs linearly probed age + R²/MAE bar comparison (trained vs untrained)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    ax1.scatter(age_true, age_pred_untrained, alpha=0.25, s=12, label="Untrained ResNet", color="#8c8c8c")
    ax1.scatter(age_true, age_pred_trained, alpha=0.35, s=12, label="Trained ResNet (seed 42)", color="#1f77b4")
    lims = [15, 95]
    ax1.plot(lims, lims, "k--", linewidth=1.0, label="Identity")
    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_xlabel("True Age (years)")
    ax1.set_ylabel("Ridge-Probed Age (years)")
    ax1.set_title("E5: Linear Age Probe on Penultimate Embeddings")
    ax1.legend(fontsize=8.5)

    x = np.arange(len(probe_df))
    yerr_lo = np.maximum(0, probe_df["r2"] - probe_df["r2_ci_low"])
    yerr_hi = np.maximum(0, probe_df["r2_ci_high"] - probe_df["r2"])
    ax2.bar(x, probe_df["r2"], yerr=[yerr_lo, yerr_hi], capsize=4, color="#2b7bba", alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(probe_df["model"], rotation=20, ha="right")
    ax2.set_ylabel("Probe R² (Fold 10)")
    ax2.set_title("Age Decodability (R² with 95% Patient Bootstrap CI)")
    ax2.set_ylim(min(0.0, float(probe_df["r2_ci_low"].min()) - 0.05), 1.0)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_sensitivity_tolerances(sens_df: pd.DataFrame, save_path: Path) -> None:
    """Plot AUROC drop (E2 - E3) across matching tolerances ±0, ±1, ±2, ±5 years."""
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    sns.barplot(data=sens_df, x="class", y="gap_auroc", hue="tolerance_label", ax=ax)
    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.9)
    ax.set_title("Sensitivity Check: 1D ResNet AUROC Drop (E2 − E3) Across Matching Tolerances")
    ax.set_xlabel("Superclass")
    ax.set_ylabel("AUROC Drop (Full − Age-Matched)")
    ax.legend(title="Tolerance")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_ecg_waveform(
    signal_12x1000: np.ndarray,
    title: str,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plot a 10-second 12-lead ECG in a clean 6x2 layout."""
    t = np.arange(signal_12x1000.shape[1]) / float(SAMPLING_RATE)
    fig, axes = plt.subplots(6, 2, figsize=(12, 8), sharex=True)
    for i in range(12):
        ax = axes[i % 6, i // 6]
        ax.plot(t, signal_12x1000[i], linewidth=0.8, color="#1a1a1a")
        ax.set_ylabel(LEAD_NAMES[i], rotation=0, labelpad=18, fontsize=9, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.5)
        if i % 6 == 5:
            ax.set_xlabel("Time (s)")

    fig.suptitle(title, fontsize=11.5, y=0.995)
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
    return fig
