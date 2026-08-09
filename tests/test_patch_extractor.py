"""
Testes unitários para o extrator de patches 32x32 e tratamento de bordas com BORDER_REFLECT_101.
"""

import numpy as np
import pytest
import cv2

from screw_detector.config import DetectorConfig
from screw_detector.patch_extractor import PatchExtractor


def test_normal_patch_extraction():
    """Valida a extração de patch no centro da imagem."""
    config = DetectorConfig(patch_size=(32, 32))
    extractor = PatchExtractor(config)

    img = np.random.randint(0, 256, (200, 200, 3), dtype=np.uint8)
    patch = extractor.extract_patch(img, cx=100.0, cy=100.0, radius=20.0)

    assert isinstance(patch, np.ndarray)
    assert patch.shape == (32, 32)
    assert patch.dtype == np.float32
    assert 0.0 <= patch.min() <= patch.max() <= 1.0


def test_boundary_patch_extraction_with_padding():
    """Valida a extração de patches em posições extremas de borda (evitando crashes)."""
    config = DetectorConfig(patch_size=(32, 32))
    extractor = PatchExtractor(config)

    h, w = 150, 150
    img = np.full((h, w), 128, dtype=np.uint8)
    cv2.circle(img, (2, 2), 20, 255, -1)

    # 1. Canto superior esquerdo (cx=2, cy=2 com raio 20 cruza bordas x < 0 e y < 0)
    patch_top_left = extractor.extract_patch(img, cx=2.0, cy=2.0, radius=20.0)
    assert patch_top_left.shape == (32, 32)
    assert patch_top_left.dtype == np.float32
    assert 0.0 <= patch_top_left.min() <= patch_top_left.max() <= 1.0

    # 2. Canto inferior direito (cx=148, cy=148 com raio 25 cruza bordas x > w e y > h)
    patch_bottom_right = extractor.extract_patch(img, cx=148.0, cy=148.0, radius=25.0)
    assert patch_bottom_right.shape == (32, 32)
    assert patch_bottom_right.dtype == np.float32
    assert 0.0 <= patch_bottom_right.min() <= patch_bottom_right.max() <= 1.0


def test_grayscale_and_bgr_inputs():
    """Valida que o patch extractor aceita imagens 2D (grayscale) e 3D (BGR)."""
    config = DetectorConfig(patch_size=(32, 32))
    extractor = PatchExtractor(config)

    gray = np.ones((100, 100), dtype=np.uint8) * 100
    bgr = np.ones((100, 100, 3), dtype=np.uint8) * 100

    patch_gray = extractor.extract_patch(gray, 50.0, 50.0, 15.0)
    patch_bgr = extractor.extract_patch(bgr, 50.0, 50.0, 15.0)

    assert patch_gray.shape == (32, 32)
    assert patch_bgr.shape == (32, 32)
    assert np.allclose(patch_gray, patch_bgr)
