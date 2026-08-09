"""
Testes unitários para o cálculo de características (simetria radial, contraste interno, gradiente).
"""

import math
import numpy as np
import pytest
import cv2

from screw_detector.config import DetectorConfig
from screw_detector.preprocessor import ImagePreprocessor
from screw_detector.geometry import RawCandidate
from screw_detector.features import FeatureExtractor


def generate_synthetic_screw(radius: int = 24, screw_type: str = "phillips") -> np.ndarray:
    """Gera uma imagem sintética 100x100 de cabeça de parafuso metálico com ranhura central."""
    img = np.full((100, 100), 50, dtype=np.uint8)  # Fundo cinza escuro (PCB)
    cx, cy = 50, 50

    # Cabeça circular metálica prateada (intensidade 200)
    cv2.circle(img, (cx, cy), radius, 200, -1)
    # Borda externa com chanfro
    cv2.circle(img, (cx, cy), radius, 120, 1)

    if screw_type == "phillips":
        # Cruz central escura (ranhura)
        slot_w = max(2, int(0.2 * radius))
        slot_len = int(0.65 * radius)
        cv2.rectangle(img, (cx - slot_len, cy - slot_w // 2), (cx + slot_len, cy + slot_w // 2), 30, -1)
        cv2.rectangle(img, (cx - slot_w // 2, cy - slot_len), (cx + slot_w // 2, cy + slot_len), 30, -1)
    elif screw_type == "slotted":
        # Ranhura fenda simples
        slot_w = max(2, int(0.2 * radius))
        slot_len = int(0.7 * radius)
        cv2.rectangle(img, (cx - slot_len, cy - slot_w // 2), (cx + slot_len, cy + slot_w // 2), 30, -1)
    elif screw_type == "torx":
        # Estrela de 6 pontas central
        for angle in [0, 60, 120]:
            rad = math.radians(angle)
            dx = int(0.55 * radius * math.cos(rad))
            dy = int(0.55 * radius * math.sin(rad))
            cv2.line(img, (cx - dx, cy - dy), (cx + dx, cy + dy), 30, max(2, int(0.18 * radius)))

    return img


def test_radial_symmetry_rotation_invariance():
    """Valida a invariância rotacional do score de simetria radial."""
    config = DetectorConfig()
    extractor = FeatureExtractor(config)

    base_screw = generate_synthetic_screw(radius=25, screw_type="phillips")

    # Calcula simetria na orientação base
    sym_base = extractor.compute_radial_symmetry(base_screw, 50.0, 50.0, 25.0)
    assert sym_base > 0.70  # Parafuso Phillips deve ter alta simetria radial

    # Rotaciona em 45 graus e 90 graus
    for angle in [45, 90]:
        rot_mat = cv2.getRotationMatrix2D((50, 50), angle, 1.0)
        rotated = cv2.warpAffine(base_screw, rot_mat, (100, 100))
        sym_rot = extractor.compute_radial_symmetry(rotated, 50.0, 50.0, 25.0)

        # O score de simetria deve permanecer alto e estável
        assert sym_rot > 0.65
        assert abs(sym_rot - sym_base) < 0.20


def test_internal_contrast_screw_vs_flat_circle():
    """
    Testa se o contraste interno diferencia corretamente um parafuso com ranhura
    de um círculo liso (ex: ponto de solda ou capacitor liso).
    """
    config = DetectorConfig()
    extractor = FeatureExtractor(config)

    # 1. Parafuso Phillips (centro escuro com ranhura, borda metálica clara)
    screw_img = generate_synthetic_screw(radius=25, screw_type="phillips")
    contrast_screw = extractor.compute_internal_contrast(screw_img, 50.0, 50.0, 25.0)

    # 2. Ponto de solda metálico liso (disco uniforme sem ranhura)
    flat_img = np.full((100, 100), 50, dtype=np.uint8)
    cv2.circle(flat_img, (50, 50), 25, 200, -1)
    contrast_flat = extractor.compute_internal_contrast(flat_img, 50.0, 50.0, 25.0)

    # O contraste interno do parafuso deve ser significativamente maior que o do círculo liso
    assert contrast_screw > 30.0
    assert contrast_flat < 15.0


def test_feature_vector_structure_and_score():
    """Valida o formato completo do vetor de características e o combined_math_score."""
    config = DetectorConfig()
    preprocessor = ImagePreprocessor(config)
    extractor = FeatureExtractor(config)

    screw_img = generate_synthetic_screw(radius=25, screw_type="phillips")
    prep = preprocessor.preprocess(screw_img)
    cand = RawCandidate(x=50.0, y=50.0, radius=25.0, source="hough", initial_circularity=0.95)

    feat_vec, score = extractor.calculate_features(prep, cand)

    assert len(feat_vec) == 5
    circ, radius, sym, grad, cont = feat_vec

    assert circ == 0.95
    assert radius == 25.0
    assert 0.0 <= sym <= 1.0
    assert grad > 0.0
    assert cont > 0.0

    # Score combinado normalizado entre 0.0 e 1.0
    assert 0.0 <= score <= 1.0
    assert score > 0.50  # Parafuso sintético limpo deve obter alta pontuação
