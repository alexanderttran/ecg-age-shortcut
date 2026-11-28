"""1D ResNet architecture for 12-lead 100 Hz ECG multi-label classification."""

from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn as nn


class ResBlock1D(nn.Module):
    """Standard 1D residual block with two convolutions and optional strided skip."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride=stride, padding=pad, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, stride=1, padding=pad, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.act(out + self.shortcut(x))
        return out


class ResNet1D(nn.Module):
    """1D ResNet following PTB-XL benchmarks (Strodthoff et al., 2021).

    Uses concatenated adaptive avg + max pooling (as in fastai/Strodthoff et al.)
    followed by a 128-dim penultimate embedding layer exposed for linear age probing.
    """

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        base_channels: int = 64,
        embedding_dim: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim

        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        self.layer1 = self._make_stage(base_channels, base_channels, kernel_size=7, stride=1, dropout=dropout)
        self.layer2 = self._make_stage(base_channels, base_channels * 2, kernel_size=7, stride=2, dropout=dropout)
        self.layer3 = self._make_stage(base_channels * 2, base_channels * 4, kernel_size=5, stride=2, dropout=dropout)
        self.layer4 = self._make_stage(base_channels * 4, base_channels * 8, kernel_size=5, stride=2, dropout=dropout)

        pooled_dim = base_channels * 8 * 2  # avg + max concat
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        self.embedding_head = nn.Sequential(
            nn.BatchNorm1d(pooled_dim),
            nn.Dropout(0.5),
            nn.Linear(pooled_dim, embedding_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(embedding_dim),
        )
        self.classifier_drop = nn.Dropout(0.25)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    @staticmethod
    def _make_stage(
        in_ch: int,
        out_ch: int,
        kernel_size: int,
        stride: int,
        dropout: float,
    ) -> nn.Sequential:
        return nn.Sequential(
            ResBlock1D(in_ch, out_ch, kernel_size=kernel_size, stride=stride, dropout=dropout),
            ResBlock1D(out_ch, out_ch, kernel_size=kernel_size, stride=1, dropout=dropout),
        )

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        avg_p = self.avg_pool(h).squeeze(-1)
        max_p = self.max_pool(h).squeeze(-1)
        pooled = torch.cat([avg_p, max_p], dim=1)
        return self.embedding_head(pooled)

    def forward(
        self,
        x: torch.Tensor,
        return_embedding: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        emb = self.extract_embedding(x)
        logits = self.classifier(self.classifier_drop(emb))
        if return_embedding:
            return logits, emb
        return logits
