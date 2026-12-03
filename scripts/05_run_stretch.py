"""Step 5 (Stretch Goals):
1. E6 Mitigation: Age-adversarial 1D ResNet (Gradient Reversal Layer) evaluated on E2, E3, E5.
2. Metadata Flag Audit: Shortcut size on auto-generated vs. non-auto-generated reports in Fold 10.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ARTIFACTS_DIR,
    CACHE_DIR,
    CHECKPOINTS_DIR,
    DEFAULT_MATCH_TOL,
    SUPERCLASSES,
    TABLES_DIR,
    ensure_dirs,
)
from src.data.dataset import ECGDataset
from src.evaluation.matching import age_match_class
from src.evaluation.metrics import compute_multilabel_metrics, patient_bootstrap_shortcut_gap
from src.evaluation.probing import run_linear_age_probe
from src.models.adversarial import AdversarialResNet1D


@torch.no_grad()
def _eval_adv(model: AdversarialResNet1D, loader: DataLoader, device: torch.device):
    model.eval()
    probs_list, embs_list = [], []
    for x, _, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits, _, emb = model(x)
            probs = torch.sigmoid(logits)
        probs_list.append(probs.float().cpu().numpy())
        embs_list.append(emb.float().cpu().numpy())
    return np.concatenate(probs_list, axis=0), np.concatenate(embs_list, axis=0)


def main() -> None:
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(CACHE_DIR / "metadata_clean.csv")
    signals = np.load(CACHE_DIR / "signals_100hz.npy", mmap_mode="r")
    stats = np.load(CACHE_DIR / "lead_stats.npz")
    mean, std = stats["mean"], stats["std"]

    train_idx = np.where((df["split"] == "train").values)[0]
    val_idx = np.where((df["split"] == "val").values)[0]
    test_idx = np.where((df["split"] == "test").values)[0]

    y_all = df[SUPERCLASSES].values.astype(np.float32)
    age_all = df["age_clean"].values.astype(np.float32)
    age_mean = float(age_all[train_idx].mean())
    age_std = float(age_all[train_idx].std())

    train_ds = ECGDataset(signals, train_idx, y_all[train_idx], age_all[train_idx], mean, std)
    val_ds = ECGDataset(signals, val_idx, y_all[val_idx], age_all[val_idx], mean, std)
    test_ds = ECGDataset(signals, test_idx, y_all[test_idx], age_all[test_idx], mean, std)

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0, pin_memory=pin)
    train_eval_loader = DataLoader(train_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=pin)

    # =========================================================================
    # Stretch 1 (E6): Age-Adversarial 1D ResNet (Gradient Reversal Layer)
    # =========================================================================
    ckpt_adv = CHECKPOINTS_DIR / "resnet1d_adv_seed42.pt"
    model = AdversarialResNet1D(in_channels=12, num_classes=len(SUPERCLASSES), lambda_adv=0.5).to(device)
    if ckpt_adv.exists():
        print("=== Stretch E6: Loading existing Age-Adversarial 1D ResNet checkpoint (seed=42) ===")
        model.load_state_dict(torch.load(ckpt_adv, map_location=device, weights_only=True))
    else:
        print("=== Stretch E6: Training Age-Adversarial 1D ResNet (lambda_adv=0.5, seed=42) ===")
        torch.manual_seed(42)
        np.random.seed(42)
        cls_loss_fn = nn.BCEWithLogitsLoss()
        age_loss_fn = nn.SmoothL1Loss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        epochs = 30
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

        best_val = -1.0
        best_state = None
        no_improve = 0
        y_val_int = y_all[val_idx].astype(int)
        t0 = time.time()

        for epoch in range(1, epochs + 1):
            model.train()
            for x, y, age in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                age_z = (age.to(device, non_blocking=True) - age_mean) / age_std
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    logits, age_pred, _ = model(x)
                    loss = cls_loss_fn(logits, y) + 0.3 * age_loss_fn(age_pred, age_z)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            scheduler.step()
            vp, _ = _eval_adv(model, val_loader, device)
            val_macro = compute_multilabel_metrics(y_val_int, vp)["auroc"]["MACRO"]
            if val_macro > best_val:
                best_val = val_macro
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
            if epoch % 5 == 0 or epoch == 1 or no_improve == 0:
                print(f"  [adv] Epoch {epoch:02d}/{epochs} | val_macro_auroc={val_macro:.4f}")
            if no_improve >= 7:
                break

        print(f"  Adversarial training done in {time.time() - t0:.1f}s (best val={best_val:.4f}).")
        model.load_state_dict(best_state)
        torch.save(best_state, ckpt_adv)

    _, tr_emb = _eval_adv(model, train_eval_loader, device)
    vp, va_emb = _eval_adv(model, val_loader, device)
    tp, te_emb = _eval_adv(model, test_loader, device)
    np.savez_compressed(ARTIFACTS_DIR / "preds_resnet1d_adv_seed42.npz", val_probs=vp, test_probs=tp)

    df_test = df.iloc[test_idx].reset_index(drop=True)
    y_test = df_test[SUPERCLASSES].values.astype(int)
    ages_test = df_test["age_clean"].values
    pts_test = df_test["patient_id"].values

    # Compare apples-to-apples: single-seed ResNet1D (seed 42) vs single-seed Adversarial ResNet1D (seed 42)
    base_s42_tp = np.load(ARTIFACTS_DIR / "preds_resnet1d_seed42.npz")["test_probs"]
    e6_rows = []
    for m_label, m_tp in [("resnet1d_seed42", base_s42_tp), ("resnet1d_adv_grl_seed42", tp)]:
        for i, cls in enumerate(SUPERCLASSES):
            mres = age_match_class(y_test[:, i], ages_test, tolerance=DEFAULT_MATCH_TOL, seed=42)
            mask = np.zeros(len(df_test), dtype=bool)
            mask[mres.matched_indices] = True
            gap = patient_bootstrap_shortcut_gap(y_test[:, i], m_tp[:, i], pts_test, mask)
            e6_rows.append(
                {
                    "model": m_label,
                    "class": cls,
                    "full_auroc": gap["full_auroc"][0],
                    "matched_auroc": gap["matched_auroc"][0],
                    "gap_auroc": gap["gap_auroc"][0],
                    "gap_ci_low": gap["gap_auroc"][1],
                    "gap_ci_high": gap["gap_auroc"][2],
                }
            )
    e6_df = pd.DataFrame(e6_rows)
    e6_df.to_csv(TABLES_DIR / "e6_adversarial_mitigation.csv", index=False)

    probe_adv = run_linear_age_probe(
        tr_emb, age_all[train_idx], va_emb, age_all[val_idx], te_emb, ages_test, pts_test
    )
    pd.DataFrame(
        [
            {
                "model": "resnet1d_adv_grl",
                "r2": probe_adv["r2"][0],
                "r2_ci_low": probe_adv["r2"][1],
                "r2_ci_high": probe_adv["r2"][2],
                "mae": probe_adv["mae"][0],
                "mae_ci_low": probe_adv["mae"][1],
                "mae_ci_high": probe_adv["mae"][2],
            }
        ]
    ).to_csv(TABLES_DIR / "e6_adversarial_age_probe.csv", index=False)
    print(
        f"  E6 Adversarial Probe: R²={probe_adv['r2'][0]:.4f}, MAE={probe_adv['mae'][0]:.2f}y"
    )

    # =========================================================================
    # Stretch 2: Auto-generated report metadata flag analysis
    # =========================================================================
    print("\n=== Stretch 2: Auto-generated report vs. non-auto-generated shortcut analysis ===")
    # Use 3-seed mean ResNet predictions
    s_preds = [np.load(ARTIFACTS_DIR / f"preds_resnet1d_seed{s}.npz")["test_probs"] for s in [42, 123, 456]]
    resnet_tp = np.mean(s_preds, axis=0)

    meta_rows = []
    if "initial_autogenerated_report" in df_test.columns:
        auto_flag = df_test["initial_autogenerated_report"].fillna(False).astype(bool).values
        for group_name, gmask in [("autogenerated_report", auto_flag), ("human_initial_report", ~auto_flag)]:
            for i, cls in enumerate(SUPERCLASSES):
                y_sub = y_test[gmask, i]
                p_sub = resnet_tp[gmask, i]
                a_sub = ages_test[gmask]
                pt_sub = pts_test[gmask]
                mres = age_match_class(y_sub, a_sub, tolerance=DEFAULT_MATCH_TOL, seed=42)
                if mres.n_matched_pairs < 20:
                    continue
                mm = np.zeros(len(y_sub), dtype=bool)
                mm[mres.matched_indices] = True
                gap = patient_bootstrap_shortcut_gap(y_sub, p_sub, pt_sub, mm, n_bootstrap=500)
                meta_rows.append(
                    {
                        "report_group": group_name,
                        "class": cls,
                        "n_ecgs": int(gmask.sum()),
                        "n_matched_pairs": mres.n_matched_pairs,
                        "full_auroc": gap["full_auroc"][0],
                        "matched_auroc": gap["matched_auroc"][0],
                        "gap_auroc": gap["gap_auroc"][0],
                        "gap_ci_low": gap["gap_auroc"][1],
                        "gap_ci_high": gap["gap_auroc"][2],
                    }
                )
    pd.DataFrame(meta_rows).to_csv(TABLES_DIR / "stretch_autogenerated_report_gaps.csv", index=False)
    print("Saved Stretch E6 and metadata flag tables.")


if __name__ == "__main__":
    main()
