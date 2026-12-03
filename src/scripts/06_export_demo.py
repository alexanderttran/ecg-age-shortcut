"""Step 6: Export compact demo assets (<5 MB total) for the <1 min self-contained demo notebook.

Trains a compact 1D ResNet (base_channels=24, ~930k params -> ~1.8 MB in fp16) if not cached,
bundles a stratified sample of 180 Fold-10 test ECGs (~2.0 MB compressed int16), and verifies
the entire demo_assets/ folder stays strictly under 5 MB.
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    CACHE_DIR,
    CHECKPOINTS_DIR,
    DEMO_ASSETS_DIR,
    SUPERCLASSES,
    TABLES_DIR,
    ensure_dirs,
)
from src.data.dataset import ECGDataset
from src.evaluation.metrics import compute_multilabel_metrics
from src.models.resnet1d import ResNet1D


def _train_or_load_compact_resnet(
    df: pd.DataFrame,
    signals: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    base_channels: int = 24,
) -> dict:
    ckpt_path = CHECKPOINTS_DIR / f"resnet1d_demo_c{base_channels}.pt"
    if ckpt_path.exists():
        return torch.load(ckpt_path, map_location="cpu", weights_only=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training compact demo ResNet1D (base_channels={base_channels}) on {device}...")
    torch.manual_seed(42)
    np.random.seed(42)

    train_idx = np.where((df["split"] == "train").values)[0]
    val_idx = np.where((df["split"] == "val").values)[0]
    test_idx = np.where((df["split"] == "test").values)[0]
    y_all = df[SUPERCLASSES].values.astype(np.float32)
    age_all = df["age_clean"].values.astype(np.float32)

    train_ds = ECGDataset(signals, train_idx, y_all[train_idx], age_all[train_idx], mean, std)
    val_ds = ECGDataset(signals, val_idx, y_all[val_idx], age_all[val_idx], mean, std)
    test_ds = ECGDataset(signals, test_idx, y_all[test_idx], age_all[test_idx], mean, std)

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0, pin_memory=pin)

    model = ResNet1D(in_channels=12, num_classes=len(SUPERCLASSES), base_channels=base_channels).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 25
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    best_val = -1.0
    best_state = None
    no_improve = 0
    y_val_int = y_all[val_idx].astype(int)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        model.eval()
        vp = []
        with torch.no_grad():
            for x, _, _ in val_loader:
                x = x.to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    vp.append(torch.sigmoid(model(x)).float().cpu().numpy())
        val_macro = compute_multilabel_metrics(y_val_int, np.concatenate(vp, axis=0))["auroc"]["MACRO"]
        if val_macro > best_val:
            best_val = val_macro
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= 6:
            break

    model.load_state_dict(best_state)
    model.eval()
    tp = []
    with torch.no_grad():
        for x, _, _ in test_loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                tp.append(torch.sigmoid(model(x)).float().cpu().numpy())
    test_macro = compute_multilabel_metrics(y_all[test_idx].astype(int), np.concatenate(tp, axis=0))["auroc"]["MACRO"]
    print(f"  Compact ResNet1D done in {time.time() - t0:.1f}s | Fold 10 Macro AUROC = {test_macro:.4f}")
    torch.save(best_state, ckpt_path)
    return best_state


def main() -> None:
    ensure_dirs()
    df = pd.read_csv(CACHE_DIR / "metadata_clean.csv")
    signals = np.load(CACHE_DIR / "signals_100hz.npy", mmap_mode="r")
    stats = np.load(CACHE_DIR / "lead_stats.npz")

    test_mask = (df["split"] == "test").values
    test_global_idx = np.where(test_mask)[0]
    df_test = df.loc[test_mask].reset_index(drop=True)

    # Always include failure example ECGs if available, then fill to 180 stratified by superclass
    rng = np.random.default_rng(42)
    selected_local = set()

    fail_path = TABLES_DIR / "e4_failure_examples.csv"
    if fail_path.exists():
        fail_df = pd.read_csv(fail_path)
        for idx in fail_df["test_row_idx"].values:
            selected_local.add(int(idx))

    target_total = 180
    per_cls = 36
    for cls in SUPERCLASSES:
        cand = np.where(df_test[cls].values == 1)[0]
        rng.shuffle(cand)
        added = 0
        for c in cand:
            if int(c) not in selected_local:
                selected_local.add(int(c))
                added += 1
            if added >= per_cls or len(selected_local) >= target_total:
                break

    selected_local = sorted(selected_local)[:target_total]
    selected_global = test_global_idx[selected_local]

    # Store signals as int16 scaled by 1000 (1 uV resolution, matches WFDB 16-bit storage)
    sub_sigs = np.array(signals[selected_global], dtype=np.float32)
    sub_sigs_i16 = np.clip(np.round(sub_sigs * 1000.0), -32768, 32767).astype(np.int16)

    np.savez_compressed(
        DEMO_ASSETS_DIR / "demo_test_sample.npz",
        signals_int16=sub_sigs_i16,
        scale=np.float32(1000.0),
        lead_mean=stats["mean"],
        lead_std=stats["std"],
    )

    keep_meta_cols = [
        "ecg_id",
        "patient_id",
        "age_clean",
        "sex",
        "is_age_capped",
        "is_norm_only",
    ] + SUPERCLASSES
    df_test.iloc[selected_local][keep_meta_cols].to_csv(
        DEMO_ASSETS_DIR / "demo_test_metadata.csv", index=False
    )

    # Export compact float16 weights for demo ResNet1D (base_channels=24)
    state = _train_or_load_compact_resnet(df, signals, stats["mean"], stats["std"], base_channels=24)
    fp16_state = {k: (v.half() if v.is_floating_point() else v) for k, v in state.items()}
    torch.save(fp16_state, DEMO_ASSETS_DIR / "resnet1d_demo_c24_fp16.pt")

    # Copy compact age-only models
    shutil.copy2(CHECKPOINTS_DIR / "age_only_models.joblib", DEMO_ASSETS_DIR / "age_only_models.joblib")

    # Check total size of demo_assets/
    total_bytes = sum(p.stat().st_size for p in DEMO_ASSETS_DIR.rglob("*") if p.is_file())
    total_mb = total_bytes / (1024 * 1024)
    print(f"\nExported {len(selected_local)} stratified test ECGs + compact weights to {DEMO_ASSETS_DIR}")
    for p in sorted(DEMO_ASSETS_DIR.iterdir()):
        if p.is_file():
            print(f"  {p.name:30s}: {p.stat().st_size / 1024:7.1f} KB")
    print(f"Total demo_assets size: {total_mb:.2f} MB (limit: 5.00 MB)")
    if total_mb >= 5.0:
        raise RuntimeError(f"demo_assets exceeds 5 MB limit ({total_mb:.2f} MB)!")


if __name__ == "__main__":
    main()
