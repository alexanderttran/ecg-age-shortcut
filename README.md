# Diagnosis or Age? Auditing Age Shortcuts in Deep Learning ECG Classifiers

**CS 184A/284A — Fall 2026 | Alexander Tran**

This repository audits whether deep learning ECG classifiers trained on **PTB-XL (v1.0.3, 100 Hz)** rely purely on diagnostic waveform pathology or partly exploit age-correlated signal across all five diagnostic superclasses (`NORM`, `MI`, `STTC`, `CD`, `HYP`).

---

## Key Findings (Fold 10: 2,198 ECGs / 1,904 Patients, 1,000× Patient Bootstrap CIs)

> **Statistical note on bootstrap intervals:** All 95% and 99% patient-level bootstrap confidence intervals resample Fold-10 patients (`patient_id`) while treating the trained model weights as fixed, capturing test-set sampling variability rather than retraining variance; retraining variation across random initializations is reported separately via the 3-seed sample standard deviation (`ddof=1`).

### E1 & E2: Standard Fold-10 Performance vs. Age-Only Ceiling (AUROC)

| Model | NORM | MI | STTC | CD | HYP | **Macro AUROC (95% CI / Spread)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Age-only Logistic Regression (E1) | 0.785 | 0.702 | 0.679 | 0.643 | 0.642 | **0.6900** `[0.6740, 0.7050]` |
| Age + Sex Logistic Regression | 0.768 | 0.691 | 0.680 | 0.634 | 0.640 | **0.6824** `[0.6661, 0.6979]` |
| LightGBM on 733 PTB-XL+ Features (no age/sex) | 0.951 | 0.941 | 0.938 | 0.934 | 0.919 | **0.9365** `[0.9301, 0.9432]` |
| 1D ResNet (3 individual seeds, mean ± std, `ddof=1`) | 0.943 | 0.915 | 0.928 | 0.908 | 0.896 | **0.9182 ± 0.0033** (`0.9149`–`0.9215`) |
| 1D ResNet (3-seed probability ensemble) | 0.948 | 0.923 | 0.934 | 0.916 | 0.903 | **0.9247** `[0.9175, 0.9319]` |

*(Note: `age_sex` scores slightly below `age_only` due to a real sex–prevalence reversal in PTB-XL Fold 10: `P(NORM | sex=1)` is `0.506` vs. `0.372` in folds 1–8, but `0.419` vs. `0.456` in Fold 10.)*

### E3: AUROC Drop Under Age Matching (`E2 − E3`, ±2 Years) — 1D ResNet vs. LightGBM

Comparing the **1D ResNet** directly against **LightGBM** (trained on 733 PTB-XL+ ECG measurements without explicit `age` or `sex` inputs) shows that **LightGBM drops almost as much as the 1D ResNet under age matching on several classes**. To account for testing across 5 superclasses, we report both 95% CIs and **Bonferroni-adjusted 99% CIs** (`α = 0.05 / 5 = 0.01`, see `results/tables/e3_resnet_vs_lgbm_diff.csv`):

| Superclass | LightGBM Drop | 1D ResNet 3-Seed Avg Drop (`ddof=1`) | Excess (`ResNet Avg − LightGBM`) | 95% CI | **Bonferroni 99% CI** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MI** | `+0.0209` | `+0.0308 ± 0.0026` | **`+0.0099`** | `[+0.0033, +0.0165]` | **`[+0.0007, +0.0196]`** (sig. for 3-seed avg; see note) |
| **CD** | `+0.0165` | `+0.0225 ± 0.0013` | `+0.0060` | `[+0.0006, +0.0118]` | `[-0.0004, +0.0136]` (borderline) |
| **HYP** | `+0.0108` | `+0.0170 ± 0.0015` | `+0.0063` | `[-0.0023, +0.0150]` | `[-0.0042, +0.0187]` (n.s.) |
| **NORM** | `+0.0298` | `+0.0305 ± 0.0017` | `+0.0007` | `[-0.0045, +0.0061]` | `[-0.0056, +0.0078]` (n.s.) |
| **STTC** | `+0.0288` | `+0.0281 ± 0.0022` | `-0.0007` | `[-0.0070, +0.0054]` | `[-0.0087, +0.0066]` (n.s.) |

**Methodological interpretation:**
1. **Negative-pool spectrum shift:** Age-matching removes younger, healthier negatives (`NORM`-only share among negatives drops from `55.3% → 39.1%` for `MI`, `54.4% → 36.5%` for `STTC`, `53.6% → 37.9%` for `CD`, and `47.1% → 35.6%` for `HYP`), concentrating harder comorbid older negatives. Restricting negatives to `NORM`-only (removing comorbidities; `results/tables/e3_disease_vs_norm_only.csv`) shrinks `STTC`'s drop from `~0.028` to `+0.0074` (LightGBM) and `+0.0089` (ResNet).
2. **Neither model is age-blind:** Even without explicit demographic columns, ECG measurements encode age strongly (Ridge regression on the 733 PTB-XL+ features predicts age with `R² = 0.563, MAE = 9.21y`), and both models' predicted `MI` probabilities correlate with age even within strictly healthy `NORM`-only patients (`r = +0.185 [0.132, 0.238]` for LightGBM; `r = +0.176 [0.118, 0.234]` for ResNet ensemble; `results/tables/e4_prob_age_correlations.csv`).
3. **ResNet-specific excess (suggestive, exploratory):** Relative to LightGBM, **`MI` is significant in the main analysis for the 3-seed average** (99% CI `[+0.0007, +0.0196]`, largest mean excess across 20 matching draws: `+0.0092 ± 0.0026`), though the 3-seed ensemble's 99% CI slightly includes zero (`+0.0089`, 99% CI `[-0.0003, +0.0190]`) and the excess is sensitive to the oldest patients (point 4 below). **`CD` is borderline** (95% CI excludes zero, but 99% CI includes zero), and `NORM`, `STTC`, and `HYP` show no statistically significant excess. Because the paired `ResNet − LightGBM` tests and follow-up checks were added after seeing initial results, the `MI` excess should be interpreted as **suggestive and exploratory** rather than established.
4. **Sensitivity checks (`results/tables/sensitivity_matching_tolerances.csv`, `sensitivity_exclude_age300.csv`, `sensitivity_matching_seeds.csv`):**
   - **Across matching tolerances (`±0y, ±1y, ±2y, ±5y`):** The ResNet's own drops and the **`MI`** excess over LightGBM remain stable and significant at 99% even under exact-age matching `±0y` (`+0.0104`, 99% CI `[+0.0017, +0.0200]`), while `CD`'s 95% CI crosses zero at `±0y` (`+0.0044 [-0.0013, +0.0102]`).
   - **Across 20 random age-matching draws (`±2y`):** The `ResNet − LightGBM` excess averages `+0.0092 ± 0.0026` (`20/20` positive, range `[+0.0049, +0.0142]`) for `MI`, `+0.0065 ± 0.0049` (`19/20` positive; ResNet's own drop spread is `±0.0075` due to `n = 261`) for `HYP`, `+0.0053 ± 0.0027` (`19/20` positive) for `CD`, `+0.0024 ± 0.0013` (`19/20` positive) for `NORM`, and `-0.0005 ± 0.0029` (`9/20` positive) for `STTC`. Thus `MI`'s distinction is its larger average excess (`+0.0092` vs. `+0.0024` for `NORM`), not sign consistency alone.
   - **Excluding de-identified `age == 300` (`34` oldest Fold-10 records, capped at 90y):** ResNet's own drops shift on `STTC` (`0.027 → 0.020`) and `HYP` (`0.016 → 0.023`), and LightGBM's `MI` drop increases (`0.021 → 0.032`), narrowing the paired `MI` excess to `+0.0043 [-0.0034, +0.0123]` (no longer significant). Thus the `MI` ResNet-vs-LightGBM excess is partly driven by the oldest (`>89y`) patient cohort.

### E4, E5, and Stretch E6 Highlights

- **E4 (Errors by Age Group, 1D ResNet 3-seed ensemble `ANY_DISEASE`, with 95% Wilson CIs):** Healthy (`NORM`-only) FPR rises from **14.9%** (`56/375`, `<50`) to **23.7%** (`74/312`, `50–64`), **25.2%** (`52/206`, `65–79`), and **26.3%** (`5/19`, `80+`; wide CI due to `n = 19`). Diseased FNR drops monotonically from **22.6%** (`33/146`, `<50`) to **3.0%** (`9/302`, `80+`). LightGBM exhibits the same directional trend.
- **E5 (Linear Age Probe on Penultimate Embeddings):** Ridge regression decodes significantly more age information from trained 1D ResNet embeddings (**R² = 0.322–0.336**, **MAE = 11.6–11.8y** across 3 seeds) than from an untrained random network (**R² = 0.239**, **MAE = 12.3y**); for reference, the 733 raw PTB-XL+ tabular measurements reach **R² = 0.563** (**MAE = 9.21y**).
- **Stretch E6 (Age-Adversarial GRL, single seed 42 vs. standard seed 42; `results/tables/e6_adversarial_paired_diff.csv`):** Paired 1,000× patient-level bootstrap shows **no clear overall improvement**: paired 95% CIs cross zero for matched AUROC on all 5 classes (`NORM +0.0040 [-0.0034, +0.0110]`, `CD +0.0076 [-0.0022, +0.0177]`, `MI -0.0086 [-0.0200, +0.0032]`) and for AUROC drop on 4 of 5 classes (with only a small paired drop reduction on `NORM`, `-0.0060 [-0.0099, -0.0015]`, and overlapping age-probe `R²` CIs: `0.296 [0.258, 0.331]` vs. `0.322 [0.287, 0.354]`).

---

## Limitations & Future Work

1. **LightGBM is not an age-free control (primary limitation):** Its 733 PTB-XL+ ECG features predict age strongly (`R² = 0.563`, `MAE = 9.21y`). Therefore, `ResNet − LightGBM` measures only the ResNet's *excess* AUROC drop relative to a feature-based model that can also pick up age-correlated signal—it does not cleanly separate age-shortcut reliance from harder age-matched test cases. A stronger future control would retrain LightGBM on age-residualized features (noting that linear residualization still leaves nonlinear age interactions and can strip genuine age-associated pathology).
2. **Post-hoc multiplicity:** While `±1/±2/±5y` matching tolerances, shifted age bins, `age > 89` checks, and Stretch E6 were pre-specified in the proposal, the paired `ResNet − LightGBM` comparison, `±0y` matching, `Disease vs. NORM-only` check, and paired `age == 300` exclusion test were added after seeing initial results. Because these expand the family of comparisons, the `MI` excess finding should be treated as **suggestive and exploratory**.
3. **Single matching draw in main CIs:** The primary 1,000× patient-level bootstrap CIs resample patients within a single matching draw (`seed=42`). The 20-seed matching check (`sensitivity_matching_seeds.csv`) confirms `MI` has the largest average excess (`+0.0092 ± 0.0026`, `20/20` positive, vs. `19/20` for `NORM`, `CD`, and `HYP`, and `9/20` for `STTC`), while showing wider draw-to-draw variance on smaller classes like `HYP` (`±0.0049` for the excess; `±0.0075` for ResNet's own drop; `n = 261`).
4. **No external validation:** All results come from a single German dataset collected in 1989–1996 on Schiller AG devices (PTB-XL). External validation on multi-center cohorts (e.g., the PhysioNet/CinC 2021 Challenge datasets or MIMIC-IV-ECG) is essential future work.

---

## Data, License & Citations

This project uses two open-access PhysioNet datasets released under **CC BY 4.0** (attribution required):
- **PTB-XL (v1.0.3, CC BY 4.0):** P. Wagner, N. Strodthoff, R.-D. Bousseljot, D. Kreiseler, F. I. Lunze, W. Samek, and T. Schaeffter, *"PTB-XL, a large publicly available electrocardiography dataset,"* **Scientific Data** 7, 154 (2020). https://physionet.org/content/ptb-xl/1.0.3/
- **PTB-XL+ (v1.0.1, CC BY 4.0):** N. Strodthoff, T. Mehari, C. Nagel, P. J. Aston, A. Sundar, C. Graff, J. K. Kanters, W. Haverkamp, O. Dössel, A. Loewe, M. Bär, and T. Schaeffter, *"PTB-XL+, a comprehensive electrocardiographic feature dataset,"* **Scientific Data** 10, 279 (2023). https://doi.org/10.13026/g6h6-7g88
- **PhysioNet:** A. L. Goldberger et al., *"PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals,"* **Circulation** 101(23), e215–e220 (2000).

**Prior work referenced and built upon:**
- **PTB-XL deep learning benchmark & 1D ResNet design:** N. Strodthoff, P. Wagner, T. Schaeffter, and W. Samek, *"Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL,"* **IEEE Journal of Biomedical and Health Informatics** 25(5), 1519–1528 (2021).
- **ECG age estimation:** Z. I. Attia et al., *"Age and Sex Estimation Using Artificial Intelligence From Standard 12-Lead ECGs,"* **Circulation: Arrhythmia and Electrophysiology** 12(9), e007284 (2019).
- **Age shortcut & adversarial mitigation on MI:** S. Ibrahimi, M. W. Rivolta, and R. Sassi, *"Adversarial Multitask Learning Reduces the Correlation Between Age and Deep Learning Predictions of Myocardial Infarction from Electrocardiograms,"* **Computing in Cardiology** (2024).

---

## Repository Layout (File-by-File Description)

### Top-Level Files
- `project.ipynb` — Self-contained final demo notebook (`< 1 min` runtime, `< 5 MB` bundled assets) running live inference on 180 test ECGs and presenting E1–E6 results.
- `project.html` — Static HTML export of the executed `project.ipynb` for browser viewing without running Jupyter.
- `README.md` — Project overview, key empirical findings, statistical caveats, file inventory, and reproduction instructions.
- `requirements.txt` — Cross-platform Python package dependencies for installing the environment on Windows, macOS, or Linux.
- `requirements-lock.txt` — Exact `pip freeze` provenance snapshot of the Windows/CUDA Python 3.12 environment used to produce all saved results.
- `.gitignore` — Excludes virtual environments, raw/cached datasets (`/data/`), large checkpoints (`/checkpoints/`, `/artifacts/`), and local PDFs.

### Source Code (`src/`)
- `src/__init__.py` — Package marker for `src`.
- `src/config.py` — Central constants: paths, 5 diagnostic superclasses, patient-level fold splits, random seeds, matching tolerances, and age bins.
- `src/data/__init__.py` — Package marker for data loading modules.
- `src/data/download.py` — Stream-downloads PTB-XL v1.0.3 (extracting metadata and 100 Hz signals only) and PTB-XL+ v1.0.1 feature CSVs from PhysioNet.
- `src/data/preprocessing.py` — Aggregates SCP-ECG codes into 5 superclasses, audits/cleans ages (`300 → 90` with cap flag), verifies zero patient overlap, caches normalized 100 Hz signals, and aligns PTB-XL+ features without demographic columns.
- `src/data/dataset.py` — PyTorch `Dataset` serving standardized `(12, 1000)` ECG tensors, 5-class multi-label targets, and ages.
- `src/models/__init__.py` — Package marker for model definitions.
- `src/models/baselines.py` — Trains per-class `age_only` / `age_sex` logistic regression baselines and LightGBM classifiers on PTB-XL+ features.
- `src/models/resnet1d.py` — 1D ResNet (`ResNet1D`) with dual avg+max pooling and an exposed 128-dim penultimate embedding layer.
- `src/models/adversarial.py` — Stretch E6 `GradientReversalLayer` and `AdversarialResNet1D` with an age-regression adversary.
- `src/evaluation/__init__.py` — Package marker for evaluation modules.
- `src/evaluation/metrics.py` — Multi-label AUROC/AUPRC, 1,000× patient-level bootstrap CIs (full, matched, single-model drops), and two-model paired drop difference CIs (95% and Bonferroni 99%).
- `src/evaluation/matching.py` — Deterministic 1-to-1 nearest-neighbor age matching without replacement within `±tolerance` years.
- `src/evaluation/error_analysis.py` — Validation-tuned Youden's J thresholds, age-group FPR/FNR with 95% Wilson CIs, and qualitative failure case selection.
- `src/evaluation/probing.py` — Ridge regression linear age probe (`R²`, `MAE` with 95% patient-level bootstrap CIs) on penultimate embeddings.
- `src/visualization/__init__.py` — Package marker for plotting utilities.
- `src/visualization/plots.py` — Generates publication-ready EDA, E1–E5, tolerance sensitivity, and 12-lead ECG waveform figures.

### Pipeline Scripts (`src/scripts/`)
- `src/scripts/__init__.py` — Package marker for pipeline scripts.
- `src/scripts/01_prepare_data.py` — Downloads PTB-XL & PTB-XL+, audits ages, caches 100 Hz arrays, and plots Week 7 EDA figures.
- `src/scripts/02_train_baselines.py` — Trains and saves `age_only`, `age_sex`, and LightGBM feature baselines.
- `src/scripts/03_train_resnet.py` — Trains `ResNet1D` across 3 seeds (`42`, `123`, `456`) with early stopping on fold 9 and extracts trained/untrained embeddings.
- `src/scripts/04_run_evaluation.py` — Runs E1–E5, paired ResNet-vs-LightGBM tests (95% & Bonferroni 99% CIs), probability–age correlations, spectrum-shift diagnostics, sensitivity checks, and saves all tables/figures.
- `src/scripts/05_run_stretch.py` — Runs Stretch E6 adversarial GRL mitigation (with paired bootstrap vs. seed 42) and auto-generated report flag analysis.
- `src/scripts/06_export_demo.py` — Exports the stratified 180-ECG Fold-10 subset and compact `fp16` demo weights (`demo_assets/`, `< 5 MB`).

### Unit Tests (`src/tests/`)
- `src/tests/__init__.py` — Package marker for test suite.
- `src/tests/test_preprocessing.py` — Tests SCP superclass aggregation, age cleaning/capping, zero patient leakage enforcement, and train-only lead standardization.
- `src/tests/test_matching.py` — Tests 1-to-1 matching without replacement, `±tolerance` invariant, and post-match age balance (`AUROC ≈ 0.50`).
- `src/tests/test_metrics.py` — Tests patient-level bootstrap CIs for multi-label AUROC/AUPRC, single-model full-vs-matched drops, and two-model paired drop differences (95% & 99% CIs).
- `src/tests/test_models.py` — Tests `ResNet1D` output/embedding shapes, GRL gradient sign reversal, and `AdversarialResNet1D` forward pass.

### Bundled Demo Assets (`demo_assets/`, 4.51 MB total)
- `demo_assets/demo_test_sample.npz` — Stratified sample of 180 Fold-10 100 Hz 12-lead ECGs (`int16` compressed) plus train-fold lead normalization stats.
- `demo_assets/demo_test_metadata.csv` — Metadata and 5-class labels for the 180 bundled Fold-10 test ECGs.
- `demo_assets/resnet1d_demo_c24_fp16.pt` — Compact trained `ResNet1D` (`base_channels=24`, `float16`, Fold-10 Macro AUROC `0.9108`) for live notebook inference.
- `demo_assets/age_only_models.joblib` — Serialized per-class `age_only` logistic regression models.

### Saved Tables & Figures (`results/`)
- `results/tables/data_audit.json` — Dataset counts, missing/de-identified age audit (`293` records at `age == 300`), and PTB-XL+ feature coverage.
- `results/tables/lgbm_feature_importance.csv` — LightGBM gain-based feature importances across all 5 superclasses.
- `results/tables/resnet1d_training_summary.json` — Per-seed best epoch, runtime, validation AUROC, and Fold-10 AUROC for the 3 ResNet seeds.
- `results/tables/e1_e2_standard_metrics.csv` — Fold-10 per-class and macro AUROC/AUPRC with 95% patient-level bootstrap CIs for all models.
- `results/tables/e2_resnet1d_3seed_spread.csv` — Mean, sample std (`ddof=1`), min, and max Fold-10 AUROC/AUPRC across the 3 ResNet seeds.
- `results/tables/e3_matching_diagnostics.csv` — Age-matching pair counts, mean age balance, `age_only` matched AUROC, and negative-pool `% NORM-only` shift.
- `results/tables/e3_age_matched_gaps.csv` — Full AUROC, age-matched AUROC (`±2y`), and `E2 − E3` drops with 95% patient bootstrap CIs for all models.
- `results/tables/e3_resnet1d_3seed_spread.csv` — Per-seed mean, std (`ddof=1`), min, and max for E3 full, matched, and drop AUROCs.
- `results/tables/e3_resnet_vs_lgbm_diff.csv` — Paired 1,000× patient bootstrap for `(ResNet drop − LightGBM drop)` with 95% and Bonferroni 99% CIs.
- `results/tables/e3_disease_vs_norm_only.csv` — Disease vs. `NORM`-only full and age-matched AUROC drops (isolating comorbidity spectrum shift).
- `results/tables/e4_errors_by_age.csv` — Age-group FPR (`NORM`-only) and FNR (diseased) with exact counts and 95% Wilson CIs.
- `results/tables/e4_prob_age_correlations.csv` — Pearson `r(pred_prob, age)` on all Fold-10 ECGs and on `NORM`-only ECGs with 95% patient bootstrap CIs.
- `results/tables/e4_failure_examples.csv` — Metadata and predicted probabilities for the 6 selected older-healthy FP and younger-diseased FN failure cases.
- `results/tables/val_thresholds.json` — Fold-9 Youden's J decision thresholds used in E4.
- `results/tables/e5_linear_age_probe.csv` — Ridge age-probe `R²` and `MAE` (95% CIs) for untrained ResNet, 3 trained ResNet seeds, and raw PTB-XL+ features.
- `results/tables/e6_adversarial_mitigation.csv` — Full, matched, and drop AUROCs comparing single-seed `resnet1d_seed42` and `resnet1d_adv_grl_seed42`.
- `results/tables/e6_adversarial_paired_diff.csv` — Paired 1,000× patient bootstrap differences (`adv_grl_seed42 − base_seed42`) with 95% CIs.
- `results/tables/e6_adversarial_age_probe.csv` — Ridge linear age-probe `R²` and `MAE` (95% CIs) on adversarial GRL embeddings.
- `results/tables/sensitivity_matching_tolerances.csv` — E3 drops and paired ResNet-vs-LightGBM excess across `±0y, ±1y, ±2y, ±5y` tolerances.
- `results/tables/sensitivity_matching_seeds.csv` — E3 drop and ResNet-vs-LightGBM excess stability across 20 independent random age-matching draws (`±2y`).
- `results/tables/sensitivity_exclude_age300.csv` — E3 drops and paired ResNet-vs-LightGBM excess when excluding de-identified `age == 300` records.
- `results/tables/sensitivity_e4_alt_age_bins.csv` — E4 error rates recomputed with shifted age boundaries (`<45, 45–59, 60–74, 75+`).
- `results/tables/stretch_autogenerated_report_gaps.csv` — E3 AUROC drops stratified by `initial_autogenerated_report` vs. human-initial reports.
- `results/figures/fig01_age_distributions.png` — Week 7 EDA: age KDE plots of `MI`, `STTC`, `CD`, and `HYP` vs. `NORM`-only.
- `results/figures/fig02_prevalence_by_age.png` — Week 7 EDA: superclass prevalence across `<50`, `50–64`, `65–79`, and `80+` age bins.
- `results/figures/fig03_e1_e2_e3_shortcut_gaps.png` — Full vs. age-matched AUROC and `E2 − E3` drops with 95% CIs across models.
- `results/figures/fig04_e4_errors_by_age.png` — FPR (`NORM`-only) and FNR (diseased) across age groups with sample sizes and 95% Wilson CIs.
- `results/figures/fig05_e5_linear_age_probe.png` — Scatter of true vs. probed age and `R²` bar plot across untrained ResNet, trained seeds, and PTB-XL+ features.
- `results/figures/fig06_failure_0_older_healthy_fp_ecg1186.png` — 12-lead ECG failure example: 86y `NORM`-only patient (`ecg_id=1186`) falsely flagged for `MI` (`P=0.881`).
- `results/figures/fig06_failure_1_older_healthy_fp_ecg6776.png` — 12-lead ECG failure example: 84y `NORM`-only patient (`ecg_id=6776`) falsely flagged for `MI` (`P=0.857`).
- `results/figures/fig06_failure_2_older_healthy_fp_ecg7053.png` — 12-lead ECG failure example: 77y `NORM`-only patient (`ecg_id=7053`) falsely flagged for `MI` (`P=0.683`).
- `results/figures/fig06_failure_3_younger_diseased_fn_ecg3248.png` — 12-lead ECG failure example: 34y `NORM,CD` patient (`ecg_id=3248`) missed for `CD` (`P=0.005`).
- `results/figures/fig06_failure_4_younger_diseased_fn_ecg20369.png` — 12-lead ECG failure example: 43y `HYP` patient (`ecg_id=20369`) missed for `HYP` (`P=0.005`).
- `results/figures/fig06_failure_5_younger_diseased_fn_ecg2909.png` — 12-lead ECG failure example: 48y `NORM,CD` patient (`ecg_id=2909`) missed for `CD` (`P=0.005`).
- `results/figures/fig07_sensitivity_tolerances.png` — 1D ResNet AUROC drops across `±0y`, `±1y`, `±2y`, and `±5y` matching tolerances.

---

## Quick Start

### 1. Environment Setup (Python 3.12 recommended)

**Windows (PowerShell, with CUDA 12.4 GPU):**
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux (`bash`):**
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```
*(Exact Windows/CUDA package versions used to generate all saved results are recorded in `requirements-lock.txt`; use `requirements.txt` for cross-platform installation.)*

### 2. Run the Self-Contained Demo Notebook (`< 1 min`, `< 5 MB` bundled assets)

```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -m jupyter notebook project.ipynb
```
```bash
# macOS / Linux (with .venv activated)
jupyter notebook project.ipynb
```

### 3. Reproduce the Full Pipeline & Tests from Scratch

```powershell
# Windows (PowerShell)
.\.venv\Scripts\python.exe -m pytest src/tests/ -v
.\.venv\Scripts\python.exe src/scripts/01_prepare_data.py
.\.venv\Scripts\python.exe src/scripts/02_train_baselines.py
.\.venv\Scripts\python.exe src/scripts/03_train_resnet.py
.\.venv\Scripts\python.exe src/scripts/04_run_evaluation.py
.\.venv\Scripts\python.exe src/scripts/05_run_stretch.py
.\.venv\Scripts\python.exe src/scripts/06_export_demo.py
```
```bash
# macOS / Linux (with .venv activated)
pytest src/tests/ -v && python src/scripts/01_prepare_data.py && python src/scripts/02_train_baselines.py && python src/scripts/03_train_resnet.py && python src/scripts/04_run_evaluation.py && python src/scripts/05_run_stretch.py && python src/scripts/06_export_demo.py
```
