# Diagnosis or Age? Auditing Age Shortcuts in Deep Learning ECG Classifiers

**CS 184A/284A — Fall 2026 | Alexander Tran**

This repository audits whether deep learning ECG classifiers trained on **PTB-XL (v1.0.3, 100 Hz)** detect diagnostic waveform pathology or partly rely on the patient's age as a shortcut across all five diagnostic superclasses (`NORM`, `MI`, `STTC`, `CD`, `HYP`).

## Key Findings (Fold 10: 2,198 ECGs / 1,904 Patients, 1,000× Patient Bootstrap CIs)

### E1 & E2: Standard Performance vs. Age-Only Ceiling (AUROC)

| Model | NORM | MI | STTC | CD | HYP | **Macro AUROC (95% CI)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Age-only Logistic Regression (E1) | 0.785 | 0.702 | 0.679 | 0.643 | 0.642 | **0.6900** `[0.6740, 0.7050]` |
| Age + Sex Logistic Regression | 0.768 | 0.691 | 0.680 | 0.634 | 0.640 | **0.6824** `[0.6661, 0.6979]` |
| LightGBM on 733 PTB-XL+ Features (no age/sex) | 0.951 | 0.941 | 0.938 | 0.934 | 0.919 | **0.9365** `[0.9301, 0.9432]` |
| 1D ResNet (3-seed mean; per-seed `0.9182 ± 0.0027`) | 0.948 | 0.923 | 0.934 | 0.916 | 0.903 | **0.9247** `[0.9175, 0.9319]` |

### E3: Age-Matched Shortcut Gap (`E2 − E3`, ±2 Years) — 1D ResNet (3-Seed Mean)

| Superclass | Full AUROC | Age-Matched AUROC | **Shortcut Gap (`E2 − E3`)** | 95% Patient Bootstrap CI |
| :--- | :---: | :---: | :---: | :---: |
| **MI** | 0.9226 | 0.8927 | **+0.0298** | `[+0.0196, +0.0399]` |
| **NORM** | 0.9481 | 0.9184 | **+0.0297** | `[+0.0221, +0.0386]` |
| **STTC** | 0.9338 | 0.9067 | **+0.0270** | `[+0.0162, +0.0372]` |
| **CD** | 0.9161 | 0.8937 | **+0.0224** | `[+0.0139, +0.0324]` |
| **HYP** | 0.9031 | 0.8873 | **+0.0158** | `[-0.0002, +0.0316]` |

### E4, E5, and Stretch E6 Highlights

- **E4 (Errors by Age Group, 1D ResNet `ANY_DISEASE`):** False-positive rate on healthy (`NORM`-only) patients rises monotonically from **14.9%** (`<50`) to **26.3%** (`80+`), while false-negative rate on diseased patients drops from **22.6%** (`<50`) to **3.0%** (`80+`).
- **E5 (Linear Age Probe on Penultimate Embeddings):** Ridge regression decodes age significantly better from trained 1D ResNet embeddings (**R² = 0.322–0.336**, **MAE = 11.6–11.8y** across 3 seeds) than from an untrained random network (**R² = 0.239**, **MAE = 12.3y**).
- **Stretch E6 (Age-Adversarial GRL):** Attaching a Gradient Reversal Layer (`lambda_adv = 0.5`) lowers linear age-probe **R²** to **0.296** (`MAE = 11.99y`) and reduces shortcut gaps on `NORM` (`0.0247`), `CD` (`0.0198`), and `HYP` (`0.0111`), while exposing a trade-off on `MI`/`STTC`.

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
