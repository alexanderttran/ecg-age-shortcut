"""Step 3: Train 1D ResNet on raw 12-lead 100 Hz ECGs across 3 seeds and extract embeddings."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    ARTIFACTS_DIR,
    CACHE_DIR,
    CHECKPOINTS_DIR,
    SEEDS,
    SUPERCLASSES,
    TABLES_DIR,
    ensure_dirs,
)
from src.data.dataset import ECGDataset
from src.evaluation.metrics import compute_multilabel_metrics
from src.models.resnet1d import ResNet1D


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict_and_embed(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_list = []
    embs_list = []
    for batch in loader:
        x = batch[0].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            logits, emb = model(x, return_embedding=True)
            probs = torch.sigmoid(logits)
        probs_list.append(probs.float().cpu().numpy())
        embs_list.append(emb.float().cpu().numpy())
    return np.concatenate(probs_list, axis=0), np.concatenate(embs_list, axis=0)


def train_single_seed(
    seed: int,
    train_loader: DataLoader,
    train_eval_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    y_val: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
    epochs: int = 35,
    lr: float = 1e-3,
    patience: int = 7,
) -> dict:
    seed_everything(seed)
    model = ResNet1D(in_channels=12, num_classes=len(SUPERCLASSES)).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    best_val_auroc = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        val_probs, _ = predict_and_embed(model, val_loader, device)
        val_macro = compute_multilabel_metrics(y_val, val_probs)["auroc"]["MACRO"]

        if val_macro > best_val_auroc:
            best_val_auroc = val_macro
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch % 5 == 0 or epoch == 1 or no_improve == 0:
            print(
                f"  [seed {seed}] Epoch {epoch:02d}/{epochs} | "
                f"loss={running_loss / max(n_batches, 1):.4f} | val_macro_auroc={val_macro:.4f}"
                + (" *" if no_improve == 0 else "")
            )

        if no_improve >= patience:
            print(f"  [seed {seed}] Early stopping at epoch {epoch} (best={best_epoch}, val={best_val_auroc:.4f}).")
            break

    elapsed = time.time() - t0
    model.load_state_dict(best_state)
    torch.save(best_state, CHECKPOINTS_DIR / f"resnet1d_seed{seed}.pt")

    train_probs, train_emb = predict_and_embed(model, train_eval_loader, device)
    val_probs, val_emb = predict_and_embed(model, val_loader, device)
    test_probs, test_emb = predict_and_embed(model, test_loader, device)

    test_metrics = compute_multilabel_metrics(y_test, test_probs)
    print(
        f"  [seed {seed}] Done in {elapsed:.1f}s | Fold 10 Macro AUROC = {test_metrics['auroc']['MACRO']:.4f} | "
        + " ".join(f"{c}={test_metrics['auroc'][c]:.3f}" for c in SUPERCLASSES)
    )

    np.savez_compressed(
        ARTIFACTS_DIR / f"preds_resnet1d_seed{seed}.npz",
        val_probs=val_probs,
        test_probs=test_probs,
    )
    np.savez_compressed(
        ARTIFACTS_DIR / f"emb_resnet1d_seed{seed}.npz",
        train_emb=train_emb,
        val_emb=val_emb,
        test_emb=test_emb,
    )
    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "val_macro_auroc": float(best_val_auroc),
        "test_macro_auroc": float(test_metrics["auroc"]["MACRO"]),
        "test_auroc_per_class": test_metrics["auroc"],
        "train_seconds": float(elapsed),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=7)
    args = parser.parse_args()

    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training 1D ResNet on device: {device}")

    df = pd.read_csv(CACHE_DIR / "metadata_clean.csv")
    signals = np.load(CACHE_DIR / "signals_100hz.npy", mmap_mode="r")
    stats = np.load(CACHE_DIR / "lead_stats.npz")
    mean, std = stats["mean"], stats["std"]

    train_idx = np.where((df["split"] == "train").values)[0]
    val_idx = np.where((df["split"] == "val").values)[0]
    test_idx = np.where((df["split"] == "test").values)[0]

    y_all = df[SUPERCLASSES].values.astype(np.float32)
    age_all = df["age_clean"].values.astype(np.float32)

    train_ds = ECGDataset(signals, train_idx, y_all[train_idx], age_all[train_idx], mean, std)
    val_ds = ECGDataset(signals, val_idx, y_all[val_idx], age_all[val_idx], mean, std)
    test_ds = ECGDataset(signals, test_idx, y_all[test_idx], age_all[test_idx], mean, std)

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=pin)
    train_eval_loader = DataLoader(train_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=pin)

    # Extract untrained (randomly initialized) network embeddings for E5 control
    print("Extracting untrained 1D ResNet embeddings (E5 control)...")
    seed_everything(0)
    untrained = ResNet1D(in_channels=12, num_classes=len(SUPERCLASSES)).to(device)
    _, u_tr = predict_and_embed(untrained, train_eval_loader, device)
    _, u_va = predict_and_embed(untrained, val_loader, device)
    _, u_te = predict_and_embed(untrained, test_loader, device)
    np.savez_compressed(
        ARTIFACTS_DIR / "emb_resnet1d_untrained.npz",
        train_emb=u_tr,
        val_emb=u_va,
        test_emb=u_te,
    )

    summaries = []
    for seed in SEEDS:
        print(f"\n=== Training 1D ResNet (seed={seed}) ===")
        s = train_single_seed(
            seed=seed,
            train_loader=train_loader,
            train_eval_loader=train_eval_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            y_val=y_all[val_idx].astype(int),
            y_test=y_all[test_idx].astype(int),
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            patience=args.patience,
        )
        summaries.append(s)

    macro_vals = [s["test_macro_auroc"] for s in summaries]
    print(
        f"\n=== 1D ResNet 3-Seed Summary ===\n"
        f"  Fold 10 Macro AUROC: {np.mean(macro_vals):.4f} ± {np.std(macro_vals, ddof=1):.4f} "
        f"(min={np.min(macro_vals):.4f}, max={np.max(macro_vals):.4f})"
    )
    with open(TABLES_DIR / "resnet1d_training_summary.json", "w") as f:
        json.dump(summaries, f, indent=2)


if __name__ == "__main__":
    main()
