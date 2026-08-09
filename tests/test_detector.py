"""
Testes unitários e de integração para a interface principal do detector.
"""

import json
import numpy as np
import pytest
import cv2

from screw_detector import DetectorConfig, ScrewCandidate, detect_candidates, ScrewCandidateDetector


def test_detect_candidates_output_format():
    """Valida o formato exato da saída conforme a especificação do projeto."""
    # Cria uma imagem sintética com um parafuso nítido
    img = np.full((300, 300, 3), 40, dtype=np.uint8)
    cx, cy, r = 150, 150, 22
    
    # Cabeça circular metálica
    cv2.circle(img, (cx, cy), r, (190, 190, 190), -1)
    cv2.circle(img, (cx, cy), r, (100, 100, 100), 2)
    # Cruz Phillips central
    cv2.rectangle(img, (cx - 14, cy - 3), (cx + 14, cy + 3), (25, 25, 25), -1)
    cv2.rectangle(img, (cx - 3, cy - 14), (cx + 3, cy + 14), (25, 25, 25), -1)

    candidates = detect_candidates(img)

    assert len(candidates) >= 1
    top = candidates[0]

    # Validação dos campos do ScrewCandidate
    assert isinstance(top, ScrewCandidate)
    assert top.candidate_id == 1
    assert isinstance(top.center, dict)
    assert "x" in top.center and "y" in top.center
    assert isinstance(top.center["x"], int)
    assert isinstance(top.center["y"], int)
    assert abs(top.center["x"] - cx) <= 3
    assert abs(top.center["y"] - cy) <= 3

    assert isinstance(top.radius, float)
    assert abs(top.radius - r) <= 4

    assert isinstance(top.combined_math_score, float)
    assert 0.0 <= top.combined_math_score <= 1.0

    assert isinstance(top.feature_vector, list)
    assert len(top.feature_vector) == 5
    for feat in top.feature_vector:
        assert isinstance(feat, float)

    # Patch 32x32 normalizado
    assert isinstance(top.patch_32x32, np.ndarray)
    assert top.patch_32x32.shape == (32, 32)
    assert top.patch_32x32.dtype == np.float32
    assert 0.0 <= top.patch_32x32.min() <= top.patch_32x32.max() <= 1.0

    # Teste de serialização para dicionário e JSON
    d = top.to_dict(include_patch=False)
    assert d["candidate_id"] == 1
    assert "patch_32x32" not in d

    json_str = top.to_json(include_patch=True)
    parsed_json = json.loads(json_str)
    assert parsed_json["candidate_id"] == 1
    assert len(parsed_json["patch_32x32"]) == 32
    assert len(parsed_json["patch_32x32"][0]) == 32


def test_detector_with_custom_config():
    """Testa o detector com limites de raio customizados."""
    config = DetectorConfig(
        min_radius=15,
        max_radius=30,
        min_combined_score=0.30
    )
    detector = ScrewCandidateDetector(config=config)

    img = np.full((200, 200, 3), 40, dtype=np.uint8)
    cv2.circle(img, (100, 100), 20, (200, 200, 200), -1)
    cv2.line(img, (88, 100), (112, 100), (30, 30, 30), 3)

    cands = detector.detect(img)
    assert len(cands) >= 1
    assert 15 <= cands[0].radius <= 30
