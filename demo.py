"""
Script de Demonstração da Camada 1: Detector Matemático de Candidatos a Parafusos.

Gera uma imagem realista de placa de circuito eletrônico (e-waste), executa a detecção,
exibe os resultados no console e salva as imagens de diagnóstico e o arquivo JSON estruturado.
"""

import json
import math
from pathlib import Path
import cv2
import numpy as np

from screw_detector import (
    DetectorConfig,
    ScrewCandidateDetector,
    CandidateVisualizer,
    detect_candidates,
)


def generate_e_waste_pcb_sample(width: int = 800, height: int = 600) -> np.ndarray:
    """
    Renderiza uma imagem sintética detalhada de PCB com componentes eletrônicos e parafusos.
    """
    # 1. Base da placa (PCB verde com textura sutil)
    img = np.full((height, width, 3), (28, 70, 22), dtype=np.uint8)
    noise = np.random.randint(-5, 6, (height, width, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # 2. Trilhas de cobre / conexões de circuito
    np.random.seed(101)
    for _ in range(40):
        x1, y1 = np.random.randint(30, width - 30), np.random.randint(30, height - 30)
        seg_len = np.random.randint(40, 180)
        direction = np.random.choice([0, 45, 90, 135])
        rad = math.radians(direction)
        x2 = int(x1 + seg_len * math.cos(rad))
        y2 = int(y1 + seg_len * math.sin(rad))
        cv2.line(img, (x1, y1), (x2, y2), (40, 140, 50), 2, cv2.LINE_AA)

    # 3. Circuito Integrado Principal (Microcontrolador QFP)
    chip_cx, chip_cy = 400, 300
    chip_size = 110
    cv2.rectangle(
        img,
        (chip_cx - chip_size // 2, chip_cy - chip_size // 2),
        (chip_cx + chip_size // 2, chip_cy + chip_size // 2),
        (20, 20, 20),
        -1
    )
    cv2.putText(
        img,
        "ARM CORTEX",
        (chip_cx - 45, chip_cy + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (130, 130, 130),
        1,
        cv2.LINE_AA
    )
    # Pinos metálicos nos 4 lados do CI
    for offset in range(-45, 50, 10):
        # Superior e Inferior
        cv2.rectangle(img, (chip_cx + offset - 2, chip_cy - 65), (chip_cx + offset + 2, chip_cy - 55), (190, 190, 190), -1)
        cv2.rectangle(img, (chip_cx + offset - 2, chip_cy + 55), (chip_cx + offset + 2, chip_cy + 65), (190, 190, 190), -1)
        # Esquerda e Direita
        cv2.rectangle(img, (chip_cx - 65, chip_cy + offset - 2), (chip_cx - 55, chip_cy + offset + 2), (190, 190, 190), -1)
        cv2.rectangle(img, (chip_cx + 55, chip_cy + offset - 2), (chip_cx + 65, chip_cy + offset + 2), (190, 190, 190), -1)

    # 4. Impostores Circulares (Capacitores e Pontos de Teste)
    # Capacitor eletrolítico (topo de alumínio prateado com ranhura em K)
    cap_center = (660, 460)
    cv2.circle(img, cap_center, 28, (175, 175, 175), -1)
    cv2.circle(img, cap_center, 28, (80, 80, 80), 2)
    cv2.line(img, (cap_center[0] - 12, cap_center[1] - 12), (cap_center[0] + 12, cap_center[1] + 12), (120, 120, 120), 2)
    cv2.line(img, (cap_center[0] + 12, cap_center[1] - 12), (cap_center[0] - 12, cap_center[1] + 12), (120, 120, 120), 2)

    # Pontos de teste (Test Points circulares dourados/lisos)
    for tp in [(160, 480), (620, 140), (220, 150)]:
        cv2.circle(img, tp, 10, (60, 180, 220), -1)
        cv2.circle(img, tp, 10, (30, 120, 150), 1)

    # Furo de fixação vazio (sem parafuso, apenas o furo escuro)
    cv2.circle(img, (680, 80), 22, (15, 15, 15), -1)
    cv2.circle(img, (680, 80), 22, (80, 80, 80), 2)

    # 5. Quatro Parafusos Metálicos Reais nos Cantos de Fixação
    # Parafuso 1: Phillips (+) - Canto Superior Esquerdo
    p1 = (90, 90)
    r1 = 22
    _draw_screw_head(img, p1[0], p1[1], r1, screw_type="phillips")

    # Parafuso 2: Torx (*) - Canto Inferior Esquerdo
    p2 = (110, 500)
    r2 = 24
    _draw_screw_head(img, p2[0], p2[1], r2, screw_type="torx")

    # Parafuso 3: Fenda (-) - Canto Superior Direito
    p3 = (710, 160)
    r3 = 20
    _draw_screw_head(img, p3[0], p3[1], r3, screw_type="slotted")

    # Parafuso 4: Allen/Hexagon Socket - Canto Inferior Direito
    p4 = (700, 520)
    r4 = 23
    _draw_screw_head(img, p4[0], p4[1], r4, screw_type="hex")

    return img


def _draw_screw_head(img: np.ndarray, cx: int, cy: int, radius: int, screw_type: str = "phillips"):
    """Desenha uma cabeça de parafuso realista com relevo e ranhura de acionamento."""
    # Arruela / Borda externa metálica
    cv2.circle(img, (cx, cy), radius + 2, (140, 140, 140), 1, cv2.LINE_AA)
    # Cabeça circular
    cv2.circle(img, (cx, cy), radius, (205, 205, 205), -1, cv2.LINE_AA)
    # Chanfro de sombra e iluminação
    cv2.circle(img, (cx, cy), radius, (100, 100, 100), 2, cv2.LINE_AA)
    cv2.circle(img, (cx - 1, cy - 1), radius - 3, (230, 230, 230), 1, cv2.LINE_AA)

    # Ranhuras centrais de acionamento
    if screw_type == "phillips":
        w = max(3, int(0.20 * radius))
        l = int(0.65 * radius)
        cv2.rectangle(img, (cx - l, cy - w // 2), (cx + l, cy + w // 2), (25, 25, 25), -1)
        cv2.rectangle(img, (cx - w // 2, cy - l), (cx + w // 2, cy + l), (25, 25, 25), -1)
    elif screw_type == "slotted":
        w = max(3, int(0.22 * radius))
        l = int(0.72 * radius)
        cv2.rectangle(img, (cx - l, cy - w // 2), (cx + l, cy + w // 2), (25, 25, 25), -1)
    elif screw_type == "torx":
        for angle in [0, 60, 120]:
            rad = math.radians(angle)
            dx = int(0.55 * radius * math.cos(rad))
            dy = int(0.55 * radius * math.sin(rad))
            cv2.line(img, (cx - dx, cy - dy), (cx + dx, cy + dy), (25, 25, 25), max(3, int(0.18 * radius)), cv2.LINE_AA)
    elif screw_type == "hex":
        # Soquete hexagonal interno
        hex_pts = []
        r_hex = int(0.50 * radius)
        for i in range(6):
            ang = math.radians(i * 60)
            hx = int(cx + r_hex * math.cos(ang))
            hy = int(cy + r_hex * math.sin(ang))
            hex_pts.append([hx, hy])
        pts_arr = np.array(hex_pts, np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(img, [pts_arr], (25, 25, 25))


def main():
    print("=" * 75)
    print("  DETECTOR MATEMÁTICO DE CANDIDATOS A PARAFUSOS (FASE 1 - SPRINT 1)")
    print("=" * 75)

    # 1. Gerar imagem de teste sintética
    print("\n[1/4] Gerando imagem sintética de PCB (e-waste) com parafusos e componentes...")
    pcb_image = generate_e_waste_pcb_sample(width=800, height=600)
    cv2.imwrite("pcb_sample_original.png", pcb_image)
    print("      -> Imagem salva como 'pcb_sample_original.png'")

    # 2. Configurar o detector
    config = DetectorConfig(
        min_radius=8,
        max_radius=50,
        circularity_threshold=0.65,
        min_combined_score=0.35,
    )
    detector = ScrewCandidateDetector(config=config)

    # 3. Executar a detecção
    print("\n[2/4] Executando detecção matemática (Hough + Contornos + NMS + Features)...")
    candidates = detector.detect(pcb_image)
    print(f"      -> Total de candidatos identificados: {len(candidates)}")

    # 4. Exibir tabela de resultados no console
    print("\n[3/4] Tabela de Candidatos a Parafuso:")
    print("-" * 75)
    print(f"{'ID':<4} | {'Centro (x, y)':<15} | {'Raio':<6} | {'Circ':<6} | {'Simetria':<8} | {'Gradiente':<9} | {'Contraste':<9} | {'Score'}")
    print("-" * 75)

    for c in candidates:
        cx, cy = c.center["x"], c.center["y"]
        circ, r, sym, grad, cont = c.feature_vector
        print(
            f"#{c.candidate_id:<3} | ({cx:3d}, {cy:3d}){'':<5} | "
            f"{c.radius:4.1f}px | {circ:5.2f} | {sym:7.2f} | {grad:8.2f} | {cont:8.2f} | {c.combined_math_score:6.3f}"
        )
    print("-" * 75)

    # 5. Gerar e salvar artefatos de visualização
    print("\n[4/4] Gerando arquivos de diagnóstico e saída...")
    
    # Overlay visual com anotações
    annotated_img = CandidateVisualizer.draw_candidates(pcb_image, candidates)
    cv2.imwrite("output_detections.png", annotated_img)
    print("      -> Imagem anotada salva: 'output_detections.png'")

    # Montagem dos patches 32x32
    montage = CandidateVisualizer.create_patch_montage(candidates, patches_per_row=4, scale=3)
    if montage is not None:
        cv2.imwrite("output_patches_montage.png", montage)
        print("      -> Montagem de patches 32x32 salva: 'output_patches_montage.png'")

    # JSON com estrutura conforme especificação
    json_data = [c.to_dict(include_patch=False) for c in candidates]
    with open("output_candidates.json", "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2)
    print("      -> Dados estruturados salvos: 'output_candidates.json'")

    print("\n[OK] Demonstracao concluida com sucesso!\n")


if __name__ == "__main__":
    main()
