"""
Testes unitários para o módulo de pré-processamento.
"""

import numpy as np
import pytest
import cv2

from screw_detector.config import DetectorConfig
from screw_detector.preprocessor import ImagePreprocessor, PreprocessedImage


@pytest.fixture
def sample_image():
    """Gera uma imagem de teste 200x200 com gradiente e um círculo."""
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.circle(img, (100, 100), 30, (200, 200, 200), -1)
    return img


def test_preprocessor_image_types(sample_image):
    config = DetectorConfig()
    preprocessor = ImagePreprocessor(config)

    # 1. Teste com imagem BGR 3D
    prep_bgr = preprocessor.preprocess(sample_image)
    assert isinstance(prep_bgr, PreprocessedImage)
    assert prep_bgr.gray.shape == (200, 200)
    assert prep_bgr.blurred.shape == (200, 200)
    assert prep_bgr.grad_x.shape == (200, 200)
    assert prep_bgr.grad_y.shape == (200, 200)
    assert prep_bgr.grad_magnitude.shape == (200, 200)
    assert prep_bgr.grad_angle.shape == (200, 200)

    # 2. Teste com imagem em escala de cinza 2D
    gray_img = cv2.cvtColor(sample_image, cv2.COLOR_BGR2GRAY)
    prep_gray = preprocessor.preprocess(gray_img)
    assert prep_gray.original_bgr.shape == (200, 200, 3)
    assert prep_gray.gray.shape == (200, 200)

    # 3. Teste com imagem float [0.0, 1.0]
    float_img = (sample_image / 255.0).astype(np.float32)
    prep_float = preprocessor.preprocess(float_img)
    assert prep_float.gray.dtype == np.uint8


def test_sobel_gradient_values():
    config = DetectorConfig()
    preprocessor = ImagePreprocessor(config)

    # Cria imagem com uma borda vertical nítida (preto na esquerda, branco na direita)
    edge_img = np.zeros((100, 100), dtype=np.uint8)
    edge_img[:, 50:] = 255

    prep = preprocessor.preprocess(edge_img)

    # Ao redor de x=50, o gradiente horizontal (grad_x) deve ter valor positivo elevado
    assert np.max(prep.grad_x[:, 48:52]) > 100.0
    # O gradiente vertical (grad_y) deve ser próximo de zero ao longo da borda vertical
    assert np.mean(np.abs(prep.grad_y[:, 48:52])) < 20.0
    # A magnitude do gradiente na borda deve ser alta
    assert np.max(prep.grad_magnitude) > 100.0


def test_invalid_input_error():
    config = DetectorConfig()
    preprocessor = ImagePreprocessor(config)

    with pytest.raises(ValueError):
        preprocessor.preprocess(np.array([]))

    with pytest.raises(FileNotFoundError):
        preprocessor.preprocess("caminho_inexistente_12345.png")
