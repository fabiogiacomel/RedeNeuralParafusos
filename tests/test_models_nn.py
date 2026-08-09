"""
Testes unitários para a arquitetura da rede neural ScrewClassifierNet.
"""

import numpy as np
import pytest
import torch

from screw_detector.models_nn import ScrewClassifierNet, create_model


def test_model_architecture_and_parameters():
    """Valida o número de parâmetros (< 100k) e o forward pass."""
    model = create_model(num_classes=5, feature_dim=5)
    num_params = model.count_parameters()

    # O teto estabelecido na especificação é < 100.000 parâmetros
    assert num_params < 100000, f"Modelo possui {num_params} parâmetros, excedendo o teto de 100k."
    assert num_params > 5000, "Modelo possui parâmetros insuficientes para capacidade adequada."

    # Teste de forward pass com batch de 8 amostras
    dummy_patch = torch.randn(8, 1, 32, 32, dtype=torch.float32)
    dummy_feat = torch.randn(8, 5, dtype=torch.float32)

    logits, pose_4d = model(dummy_patch, dummy_feat)

    assert isinstance(logits, torch.Tensor)
    assert logits.shape == (8, 5)
    assert isinstance(pose_4d, torch.Tensor)
    assert pose_4d.shape == (8, 4)
    assert not torch.isnan(logits).any()


def test_softmax_probabilities():
    """Valida que as saídas do softmax somam 1.0."""
    model = create_model(num_classes=5, feature_dim=5)
    model.eval()

    dummy_patch = torch.randn(4, 1, 32, 32)
    dummy_feat = torch.randn(4, 5)

    with torch.no_grad():
        logits, pose_4d = model(dummy_patch, dummy_feat)
        probs = torch.softmax(logits, dim=1)

    sums = torch.sum(probs, dim=1)
    assert torch.allclose(sums, torch.ones(4), atol=1e-5)
