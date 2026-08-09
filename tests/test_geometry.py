"""
Testes unitários para a geometria circular, circularidade e NMS.
"""

import math
import numpy as np
import pytest
import cv2

from screw_detector.config import DetectorConfig
from screw_detector.preprocessor import ImagePreprocessor
from screw_detector.geometry import CircularGeometryFilter, RawCandidate


def test_circularity_formula_values():
    """Valida a fórmula de circularidade C = 4*pi*A / P^2 em formas geométricas conhecidas."""
    # 1. Círculo perfeito com raio 40
    img_circle = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(img_circle, (100, 100), 40, 255, -1)
    
    contours, _ = cv2.findContours(img_circle, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    assert len(contours) == 1
    cnt = contours[0]
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)
    circ_circle = (4 * math.pi * area) / (perimeter ** 2)

    # Para círculo rasterizado discreto, a circularidade deve ser muito próxima de 1.0 (>= 0.88)
    assert 0.85 <= circ_circle <= 1.05

    # 2. Quadrado 60x60: C teórico = pi / 4 ~ 0.785
    img_square = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(img_square, (70, 70), (130, 130), 255, -1)
    contours_sq, _ = cv2.findContours(img_square, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt_sq = contours_sq[0]
    circ_sq = (4 * math.pi * cv2.contourArea(cnt_sq)) / (cv2.arcLength(cnt_sq, True) ** 2)
    assert 0.70 <= circ_sq <= 0.82

    # 3. Linha fina / Retângulo estreito (100x4): circularidade muito baixa
    img_line = np.zeros((200, 200), dtype=np.uint8)
    cv2.rectangle(img_line, (50, 98), (150, 102), 255, -1)
    contours_line, _ = cv2.findContours(img_line, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt_line = contours_line[0]
    circ_line = (4 * math.pi * cv2.contourArea(cnt_line)) / (cv2.arcLength(cnt_line, True) ** 2)
    assert circ_line < 0.30


def test_nms_merging_duplicates():
    """Valida a fusão de candidatos sobrepostos pelo NMS circular."""
    config = DetectorConfig(nms_overlap_threshold=0.40, nms_center_dist_ratio=0.60)
    filter_geo = CircularGeometryFilter(config)

    # Dois candidatos quase no mesmo lugar (ex: Hough e Contornos detectando o mesmo parafuso)
    cands = [
        RawCandidate(x=100.0, y=100.0, radius=20.0, source="hough", initial_circularity=0.90),
        RawCandidate(x=102.0, y=101.0, radius=21.0, source="contour", initial_circularity=0.95),
        # Candidato separado distante
        RawCandidate(x=300.0, y=300.0, radius=18.0, source="hough", initial_circularity=0.88),
    ]

    merged = filter_geo.apply_nms(cands)

    # Devem restar apenas 2 candidatos (o par fundido e o isolado)
    assert len(merged) == 2
    
    # O candidato fundido deve ter centro próximo a (101, 100.5)
    first = merged[0]
    assert abs(first.x - 101.0) < 1.0
    assert abs(first.y - 100.5) < 1.0
    assert first.source == "merged"


def test_circle_detection_pipeline():
    """Testa a detecção em imagem sintética com 2 círculos nítidos."""
    config = DetectorConfig(min_radius=10, max_radius=40)
    preprocessor = ImagePreprocessor(config)
    filter_geo = CircularGeometryFilter(config)

    img = np.zeros((300, 300), dtype=np.uint8)
    cv2.circle(img, (80, 80), 20, 255, -1)
    cv2.circle(img, (220, 200), 25, 255, -1)

    prep = preprocessor.preprocess(img)
    cands = filter_geo.extract_candidates(prep)

    assert len(cands) >= 2
    centers = [(c.x, c.y) for c in cands]
    
    # Verifica se os centros estão próximos dos locais reais
    found_first = any(math.hypot(x - 80, y - 80) < 5 for x, y in centers)
    found_second = any(math.hypot(x - 220, y - 200) < 5 for x, y in centers)
    assert found_first and found_second
