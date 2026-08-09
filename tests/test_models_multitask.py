"""
Testes unitários para a arquitetura multi-tarefa ScrewPoseAndClassNet.
"""

import numpy as np
import pytest
import torch

from screw_detector.models_nn import ScrewPoseAndClassNet, create_model


def test_multitask_forward_pass_and_parameters():
    """Valida as duas cabeças de saída e a contagem de parâmetros (< 50.000)."""
    model = create_model(num_classes=5, feature_dim=5)
    num_params = model.count_parameters()

    assert num_params < 50000, f"Modelo possui {num_params} parâmetros, excedendo o teto de 50k."
    assert num_params > 10000

    # Batch dummy de 4 amostras
    dummy_patch = torch.randn(4, 1, 32, 32, dtype=torch.float32)
    dummy_feat = torch.randn(4, 5, dtype=torch.float32)

    logits, pose_4d = model(dummy_patch, dummy_feat)

    # Validação do formato das saídas
    assert isinstance(logits, torch.Tensor)
    assert logits.shape == (4, 5)

    assert isinstance(pose_4d, torch.Tensor)
    assert pose_4d.shape == (4, 4)

    assert not torch.isnan(logits).any()
    assert not torch.isnan(pose_4d).any()
