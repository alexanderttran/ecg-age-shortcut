"""Stretch goal (E6): Age-adversarial 1D ResNet with Gradient Reversal Layer."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from src.models.resnet1d import ResNet1D


class _GradientReversalFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_adv: float) -> torch.Tensor:
        ctx.lambda_adv = float(lambda_adv)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambda_adv * grad_output, None


class GradientReversalLayer(nn.Module):
    """Identity in forward pass; multiplies gradient by -lambda_adv in backward pass."""

    def __init__(self, lambda_adv: float = 1.0) -> None:
        super().__init__()
        self.lambda_adv = float(lambda_adv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _GradientReversalFn.apply(x, self.lambda_adv)


class AdversarialResNet1D(nn.Module):
    """1D ResNet with a GRL-attached age regression adversary on the penultimate embedding."""

    def __init__(
        self,
        in_channels: int = 12,
        num_classes: int = 5,
        base_channels: int = 64,
        embedding_dim: int = 128,
        dropout: float = 0.2,
        lambda_adv: float = 0.5,
    ) -> None:
        super().__init__()
        self.backbone = ResNet1D(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
            embedding_dim=embedding_dim,
            dropout=dropout,
        )
        self.grl = GradientReversalLayer(lambda_adv=lambda_adv)
        self.age_head = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, emb = self.backbone(x, return_embedding=True)
        rev_emb = self.grl(emb)
        age_pred = self.age_head(rev_emb).squeeze(-1)
        return logits, age_pred, emb
