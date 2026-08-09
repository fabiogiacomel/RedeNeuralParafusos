"""
Testes unitários para o gerador de dataset sintético e Domain Randomization.
"""

import numpy as np
import pytest
import torch

from screw_detector.dataset_generator import ScrewDatasetGenerator, ScrewDataset, CLASS_NAMES, CLASS_TO_IDX


def test_generator_single_samples():
    """Valida a geração individual para cada uma das 5 classes."""
    generator = ScrewDatasetGenerator(seed=123)

    for class_name in CLASS_NAMES:
        patch, feat, label, pose = generator.generate_single_sample(class_name)

        # Validação do patch 32x32
        assert isinstance(patch, np.ndarray)
        assert patch.shape == (32, 32)
        assert patch.dtype == np.float32
        assert 0.0 <= patch.min() <= patch.max() <= 1.0

        # Validação do vetor de características 5-d
        assert isinstance(feat, np.ndarray)
        assert feat.shape == (5,)
        assert feat.dtype == np.float32

        # Validação do rótulo
        assert label == CLASS_TO_IDX[class_name]

        # Validação do alvo de pose 4-d [sin, cos, dx, dy]
        assert isinstance(pose, np.ndarray)
        assert pose.shape == (4,)
        assert pose.dtype == np.float32


def test_dataset_and_dataloader():
    """Valida a criação e batching do PyTorch Dataset/DataLoader."""
    generator = ScrewDatasetGenerator(seed=456)
    train_loader, val_loader, test_loader = generator.create_dataloaders(
        num_samples_per_class=20,
        batch_size=16,
        splits=(0.70, 0.15, 0.15)
    )

    for patches, features, labels, poses in train_loader:
        assert patches.shape == (16, 1, 32, 32)
        assert patches.dtype == torch.float32
        assert features.shape == (16, 5)
        assert features.dtype == torch.float32
        assert labels.shape == (16,)
        assert labels.dtype == torch.long
        assert poses.shape == (16, 4)
        assert poses.dtype == torch.float32
        break
