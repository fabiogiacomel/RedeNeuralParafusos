"""
Testes com imagens sintéticas realistas de placas de circuito (PCB) e impostores.
"""

import math
import numpy as np
import pytest
import cv2

from screw_detector import DetectorConfig, detect_candidates, ScrewCandidateDetector


def create_realistic_pcb_image(width: int = 640, height: int = 480):
    """
    Gera uma imagem sintética de placa de circuito impresso com componentes reais e parafusos.
    
    Retorna:
        (image, ground_truth_screws, ground_truth_impostors)
    """
    # 1. Fundo da PCB (verde escuro característico)
    img = np.full((height, width, 3), (25, 60, 20), dtype=np.uint8)

    # 2. Trilhas condutoras de circuito impresso (linhas douradas/verdes claras)
    np.random.seed(42)
    for _ in range(25):
        pt1 = (np.random.randint(20, width - 20), np.random.randint(20, height - 20))
        # Linhas ortogonais típicas de PCB
        mid_pt = (pt1[0] + np.random.randint(-150, 150), pt1[1])
        pt2 = (mid_pt[0], mid_pt[1] + np.random.randint(-150, 150))
        
        cv2.line(img, pt1, mid_pt, (35, 120, 45), 2)
        cv2.line(img, mid_pt, pt2, (35, 120, 45), 2)

    # 3. Chips e componentes retangulares (CI SMD)
    # Chip grande preto
    cv2.rectangle(img, (240, 160), (380, 280), (25, 25, 25), -1)
    # Pinos metálicos do chip
    for py in range(170, 275, 12):
        cv2.rectangle(img, (230, py), (240, py + 6), (180, 180, 180), -1)
        cv2.rectangle(img, (380, py), (390, py + 6), (180, 180, 180), -1)

    # 4. Impostor 1: Ponto de solda metálico liso (sem ranhura)
    solder_center = (480, 120)
    cv2.circle(img, solder_center, 12, (200, 200, 200), -1)
    cv2.circle(img, solder_center, 12, (160, 160, 160), 1)

    # 5. Impostor 2: Furo de montagem vazio (fundo escuro da carcaça)
    empty_hole_center = (120, 360)
    cv2.circle(img, empty_hole_center, 18, (15, 15, 15), -1)
    cv2.circle(img, empty_hole_center, 18, (60, 60, 60), 2)

    # 6. Parafuso 1: Phillips (canto superior esquerdo)
    p1_center = (100, 100)
    r1 = 18
    cv2.circle(img, p1_center, r1, (185, 185, 185), -1)
    cv2.circle(img, p1_center, r1, (110, 110, 110), 2)
    # Ranhura Phillips (+)
    cv2.rectangle(img, (p1_center[0] - 11, p1_center[1] - 2), (p1_center[0] + 11, p1_center[1] + 2), (30, 30, 30), -1)
    cv2.rectangle(img, (p1_center[0] - 2, p1_center[1] - 11), (p1_center[0] + 2, p1_center[1] + 11), (30, 30, 30), -1)

    # 7. Parafuso 2: Torx / Estrela (canto inferior direito)
    p2_center = (520, 360)
    r2 = 20
    cv2.circle(img, p2_center, r2, (195, 195, 195), -1)
    cv2.circle(img, p2_center, r2, (120, 120, 120), 2)
    for angle in [0, 60, 120]:
        rad = math.radians(angle)
        dx = int(12 * math.cos(rad))
        dy = int(12 * math.sin(rad))
        cv2.line(img, (p2_center[0] - dx, p2_center[1] - dy), (p2_center[0] + dx, p2_center[1] + dy), (35, 35, 35), 3)

    # 8. Parafuso 3: Fenda Simples (topo direito)
    p3_center = (500, 80)
    r3 = 16
    cv2.circle(img, p3_center, r3, (180, 180, 180), -1)
    cv2.circle(img, p3_center, r3, (100, 100, 100), 2)
    cv2.line(img, (p3_center[0] - 10, p3_center[1]), (p3_center[0] + 10, p3_center[1]), (25, 25, 25), 3)

    return img, [p1_center, p2_center, p3_center], [solder_center, empty_hole_center]


def test_pcb_screw_candidate_detection():
    """Valida que parafusos reais são detectados com sucesso em ambiente PCB sintético."""
    pcb_img, true_screws, impostors = create_realistic_pcb_image()

    config = DetectorConfig(
        min_radius=10,
        max_radius=35,
        min_combined_score=0.35
    )
    candidates = detect_candidates(pcb_img, config=config)

    assert len(candidates) >= 3

    # Verifica se os parafusos verdadeiros foram identificados
    detected_centers = [(c.center["x"], c.center["y"]) for c in candidates]
    
    for tx, ty in true_screws:
        match_found = any(math.hypot(cx - tx, cy - ty) < 6 for cx, cy in detected_centers)
        assert match_found, f"Parafuso em ({tx}, {ty}) não foi detectado."
