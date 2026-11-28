"""PyTorch Dataset wrapper for 100 Hz 12-lead ECGs."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.preprocessing import standardize_signals


class ECGDataset(Dataset):
    """Dataset returning standardized (12, 1000) ECG tensor, 5-class label vector, and clean age."""

    def __init__(
        self,
        signals: np.ndarray,
        indices: np.ndarray,
        labels: np.ndarray,
        ages: np.ndarray,
        lead_mean: np.ndarray,
        lead_std: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
    ) -> None:
        self.signals = signals
        self.indices = np.asarray(indices, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.ages = np.asarray(ages, dtype=np.float32)
        self.lead_mean = np.asarray(lead_mean, dtype=np.float32)
        self.lead_std = np.asarray(lead_std, dtype=np.float32)
        self.sample_weights = (
            np.asarray(sample_weights, dtype=np.float32)
            if sample_weights is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        raw_sig = np.array(self.signals[self.indices[idx]], dtype=np.float32, copy=True)
        norm_sig = standardize_signals(raw_sig, self.lead_mean, self.lead_std)
        x = torch.from_numpy(norm_sig)
        y = torch.from_numpy(self.labels[idx])
        age = torch.tensor(self.ages[idx], dtype=torch.float32)
        if self.sample_weights is not None:
            w = torch.tensor(self.sample_weights[idx], dtype=torch.float32)
            return x, y, age, w
        return x, y, age
