"""
Demonstração Completa da Fase 3: Detecção + Classificação + Estimação de Pose 2D e Sub-pixel.
"""

import json
import os
import cv2
import numpy as np

from demo import generate_e_waste_pcb_sample
from screw_detector import (
    DetectorConfig,
    CandidateVisualizer,
    detect_and_estimate_screw_pose,
    export_to_onnx
)


def main():
    print("=" * 90)
    print("  FASE 3: ESTIMAÇÃO DE POSE 2D, REFINAMENTO SUB-PIXEL E ORIENTAÇÃO ANGULAR")
    print("=" * 90)

    weights_path = "weights/best_screw_pose_classifier.pth"
    if not os.path.exists(weights_path):
        print(f"[!] Pesos não encontrados em '{weights_path}'. Execute 'python train_pose.py' primeiro.")
        return

    # 1. Gerar imagem de PCB realista
    print("\n[1/4] Gerando imagem sintética de PCB (e-waste) com parafusos em orientações aleatórias...")
    pcb_image = generate_e_waste_pcb_sample(width=800, height=600)

    # 2. Executar pipeline completa (Camada 1 + Camada 2 + Camada 3)
    print("\n[2/4] Executando Detecção + Classificação + Pose 2D (Multi-Task)...")
    config = DetectorConfig(
        min_radius=8,
        max_radius=50,
        circularity_threshold=0.65,
        min_combined_score=0.35,
    )
    
    candidates = detect_and_estimate_screw_pose(
        pcb_image,
        detector_config=config,
        weights_path=weights_path,
        uncertainty_threshold=0.60
    )
    print(f"      -> Total de candidatos processados: {len(candidates)}")

    # 3. Exibir tabela formatada com coordenadas sub-pixel e ângulo theta
    print("\n[3/4] Tabela de Pose 2D e Geometria Fina para Controle Robótico:")
    print("-" * 105)
    print(
        f"{'ID':<4} | {'Centro Sub-pixel (x, y)':<24} | {'Orientacao (deg)':<18} | "
        f"{'Classe':<10} | {'Conf':<6} | {'D Ext':<7} | {'Drive':<7} | {'Status'}"
    )
    print("-" * 105)

    for c in candidates:
        sub_x, sub_y = c.subpixel_center
        pred = c.predicted_class or "N/A"
        conf = f"{c.confidence * 100:.0f}%" if c.confidence else "N/A"
        rot_str = f"{c.rotation_deg:+6.1f} deg" if pred not in ["non_screw", "uncertain"] else "    --    "
        status = "[PARAFUSO]" if pred in ["phillips", "torx", "fenda", "allen"] else "[FALSO POSITIVO]" if pred == "non_screw" else "[INCERTO]"
        
        print(
            f"#{c.candidate_id:<3} | "
            f"({sub_x:6.2f}, {sub_y:6.2f}){'':<7} | "
            f"{rot_str:<16} | "
            f"{pred.upper():<10} | "
            f"{conf:<6} | "
            f"{c.outer_diameter_px:4.1f}px | "
            f"{c.inner_drive_size_px:4.1f}px | "
            f"{status}"
        )
    print("-" * 105)

    # 4. Gerar e salvar artefatos visuais
    print("\n[4/4] Gerando arquivos de diagnóstico e saída da Fase 3...")
    
    # Imagem anotada com agulhas de orientação e centros sub-pixel
    annotated_img = CandidateVisualizer.draw_candidates(pcb_image, candidates, show_class=True)
    cv2.imwrite("output_phase3_detections.png", annotated_img)
    print("      -> Imagem com agulhas de orientação e centros sub-pixel salva: 'output_phase3_detections.png'")

    # Montagem de patches
    montage = CandidateVisualizer.create_patch_montage(candidates, patches_per_row=4, scale=3)
    if montage is not None:
        cv2.imwrite("output_phase3_montage.png", montage)
        print("      -> Montagem de patches salva: 'output_phase3_montage.png'")

    # JSON com dados completos de pose e dimensões
    json_data = [c.to_dict(include_patch=False) for c in candidates]
    with open("output_phase3_candidates.json", "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2)
    print("      -> Dados de pose 2D salvos: 'output_phase3_candidates.json'")

    # Exportar modelo ONNX multi-tarefa
    export_to_onnx(weights_path=weights_path, output_onnx_path="weights/screw_pose_classifier.onnx")

    print("\n[OK] Pipeline Fase 3 concluida com sucesso!\n")


if __name__ == "__main__":
    main()
