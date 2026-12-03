# Diagnosis or Age? Auditing Age Shortcuts in Deep Learning ECG Classifiers

**CS 184A/284A — Fall 2026 | Alexander Tran**

This repository audits whether deep learning ECG classifiers trained on **PTB-XL (v1.0.3, 100 Hz)** rely purely on diagnostic waveform pathology or partly exploit age-correlated signal across all five diagnostic superclasses (`NORM`, `MI`, `STTC`, `CD`, `HYP`).

## Key Findings (Fold 10: 2,198 ECGs / 1,904 Patients, 1,000× Patient Bootstrap CIs)

### E1 & E2: Standard Fold-10 Performance vs. Age-Only Ceiling (AUROC)

| Model | NORM | MI | STTC | CD | HYP | **Macro AUROC (95% CI / Spread)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Age-only Logistic Regression (E1) | 0.785 | 0.702 | 0.679 | 0.643 | 0.642 | **0.6900** `[0.6740, 0.7050]` |
| Age + Sex Logistic Regression | 0.768 | 0.691 | 0.680 | 0.634 | 0.640 | **0.6824** `[0.6661, 0.6979]` |
| LightGBM on 733 PTB-XL+ Features (no age/sex) | 0.951 | 0.941 | 0.938 | 0.934 | 0.919 | **0.9365** `[0.9301, 0.9432]` |
| 1D ResNet (3 individual seeds, mean ± std, `ddof=1`) | 0.943 | 0.915 | 0.928 | 0.908 | 0.896 | **0.9182 ± 0.0033** (`0.9149`–`0.9215`) |
| 1D ResNet (3-seed probability ensemble) | 0.948 | 0.923 | 0.934 | 0.916 | 0.903 | **0.9247** `[0.9175, 0.9319]` |

*(Note: `age_sex` scores slightly lower than `age_only` because of a real sex–prevalence shift in Fold 10: `P(NORM | sex=1)` is `0.506` vs. `0.372` in train folds 1–8, but reverses to `0.419` vs. `0.456` in Fold 10.)*

### E3: AUROC Drop Under Age Matching (`E2 − E3`, ±2 Years) — 1D ResNet vs. LightGBM

A crucial finding emerges when comparing the **1D ResNet** directly against **LightGBM** (which uses 733 PTB-XL+ clinical ECG measurements and never receives explicit `age` or `sex` inputs): **LightGBM drops almost as much as the 1D ResNet under age matching on several classes.**

| Superclass | LightGBM Drop (`E2 − E3`) | 1D ResNet 3-Seed Avg Drop (mean ± std) | 1D ResNet 3-Seed Ensemble Drop | **Excess Drop (ResNet Avg − LightGBM, 95% CI)** |
| :--- | :---: | :---: | :---: | :---: |
| **NORM** | `+0.0298` | `+0.0305 ± 0.0017` | `+0.0297` | `+0.0007` `[-0.0045, +0.0061]` (n.s.) |
| **STTC** | `+0.0288` | `+0.0281 ± 0.0022` | `+0.0270` | `-0.0007` `[-0.0070, +0.0054]` (n.s.) |
| **MI** | `+0.0209` | `+0.0308 ± 0.0026` | `+0.0298` | **`+0.0099`** **`[+0.0033, +0.0165]`** |
| **CD** | `+0.0165` | `+0.0225 ± 0.0013` | `+0.0224` | **`+0.0060`** **`[+0.0006, +0.0118]`** |
| **HYP** | `+0.0108` | `+0.0170 ± 0.0015` | `+0.0158` | `+0.0063` `[-0.0023, +0.0150]` (n.s.) |

**Methodological interpretation (why raw `E2 − E3` is not purely a ResNet age shortcut):**
1. **Negative-pool spectrum shift:** Age-matching disease cases removes younger, healthier negatives (`NORM`-only share among negatives drops from `55.3% → 39.1%` for `MI`, `54.4% → 36.5%` for `STTC`, `53.6% → 37.9%` for `CD`, and `47.1% → 35.6%` for `HYP`), concentrating older comorbid negatives that are inherently harder to separate. When restricting negatives to `NORM`-only (removing comorbidities, see `results/tables/e3_disease_vs_norm_only.csv`), the `STTC` drop shrinks from `~0.028` to `+0.0074` (LightGBM) and `+0.0089` (ResNet).
2. **Neither model is age-blind:** Even without explicit demographic columns, physiological ECG features carry strong age signal (Ridge regression on the 733 PTB-XL+ features predicts age with `R² = 0.563, MAE = 9.21y`), and both models' predicted probabilities still correlate with age among strictly healthy `NORM`-only patients (`r = +0.185` / `+0.176` for `MI`).
3. **ResNet-specific excess drop:** After benchmarking against LightGBM via paired 1,000× patient-level bootstrap, only **`MI`** (`+0.0099 [+0.0033, +0.0165]`) and **`CD`** (`+0.0060 [+0.0006, +0.0118]`) show a statistically significant excess AUROC drop for the 1D ResNet over LightGBM.
4. **Sensitivity checks:** Conclusions hold across `±0y` (exact age, eliminating `NORM`'s `+0.96y` residual offset at `±2y`), `±1y`, `±2y`, and `±5y` tolerances, and when excluding the `293` de-identified `age == 300` records (`34` in Fold 10).

### E4, E5, and Stretch E6 Highlights

- **E4 (Errors by Age Group, 1D ResNet 3-seed ensemble `ANY_DISEASE`, with 95% Wilson CIs):** Healthy (`NORM`-only) FPR rises from **14.9%** (`56/375`, `<50`) to **23.7%** (`74/312`, `50–64`), **25.2%** (`52/206`, `65–79`), and **26.3%** (`5/19`, `80+`; note small `n=19` sample size). Diseased FNR drops monotonically from **22.6%** (`33/146`, `<50`) to **3.0%** (`9/302`, `80+`). LightGBM exhibits the same directional trend.
- **E5 (Linear Age Probe on Penultimate Embeddings):** Ridge regression decodes significantly more age information from trained 1D ResNet embeddings (**R² = 0.322–0.336**, **MAE = 11.6–11.8y** across 3 seeds) than from an untrained random network (**R² = 0.239**, **MAE = 12.3y**); for reference, the 733 raw PTB-XL+ tabular measurements reach **R² = 0.563** (**MAE = 9.21y**).
- **Stretch E6 (Age-Adversarial GRL, seed 42 vs. standard seed 42):** Attaching a Gradient Reversal Layer (`lambda_adv = 0.5`) lowers linear age-probe **R²** from `0.322 → 0.296` (`MAE: 11.69y → 11.99y`) and improves age-matched AUROC on `NORM` (`0.9139 → 0.9178`, drop `0.0307 → 0.0247`) and `CD` (`0.8814 → 0.8890`, drop `0.0228 → 0.0198`), with a slight trade-off on `MI` and `STTC`.

## Quick Start

### 1. Environment Setup (Python 3.12 recommended)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run the Self-Contained Demo Notebook (< 1 min, < 5 MB bundled assets)

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook notebooks/demo.ipynb
```

### 3. Reproduce the Full Pipeline from Scratch

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
.\.venv\Scripts\python.exe scripts/01_prepare_data.py
.\.venv\Scripts\python.exe scripts/02_train_baselines.py
.\.venv\Scripts\python.exe scripts/03_train_resnet.py
.\.venv\Scripts\python.exe scripts/04_run_evaluation.py
.\.venv\Scripts\python.exe scripts/05_run_stretch.py
.\.venv\Scripts\python.exe scripts/06_export_demo.py
```
