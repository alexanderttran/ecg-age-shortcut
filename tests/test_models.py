"""Unit tests for 1D ResNet and Gradient Reversal Layer."""

import torch

from src.models.adversarial import AdversarialResNet1D, GradientReversalLayer
from src.models.resnet1d import ResNet1D


def test_resnet1d_shapes():
    model = ResNet1D(in_channels=12, num_classes=5, base_channels=32, embedding_dim=64)
    x = torch.randn(4, 12, 1000)
    logits, emb = model(x, return_embedding=True)
    assert logits.shape == (4, 5)
    assert emb.shape == (4, 64)


def test_grl_reverses_gradient():
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    grl = GradientReversalLayer(lambda_adv=0.5)
    y = grl(x).sum()
    y.backward()
    assert torch.allclose(x.grad, torch.tensor([-0.5, -0.5, -0.5]))


def test_adversarial_resnet_forward():
    model = AdversarialResNet1D(base_channels=32, embedding_dim=64, lambda_adv=0.5)
    x = torch.randn(4, 12, 1000)
    logits, age_pred, emb = model(x)
    assert logits.shape == (4, 5)
    assert age_pred.shape == (4,)
    assert emb.shape == (4, 64)
