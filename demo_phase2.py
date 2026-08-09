"""
Demonstração Completa da Fase 2: Detecção Geométrica + Classificação Inteligente por Rede Neural.
"""

import json
import os
import cv2
import numpy as np

from demo import generate_e_waste_pcb_sample
from screw_detector import (
    DetectorConfig,
    CandidateVisualizer,
    detect_and_classify_screws,
    export_to_onnx
)


def main():
    print("=" * 80)
    print("  FASE 2: DETECTOR GEOMÉTRICO & CLASSIFICADOR HÍBRIDO DE PARAFUSOS (CNN+MLP)")
    print("=" * 80)

    weights_path = "weights/best_screw_classifier.pth"
    if not os.path.exists(weights_path):
        print(f"[!] Pesos não encontrados em '{weights_path}'. Execute 'python train.py' primeiro.")
        return

    # 1. Gerar imagem sintética realista de PCB
    print("\n[1/4] Gerando imagem sintética de PCB (e-waste) com parafusos e componentes...")
    pcb_image = generate_e_waste_pcb_sample(width=800, height=600)
    cv2.imwrite("pcb_sample_original.png", pcb_image)

    # 2. Executar pipeline combinada (Camada 1 + Camada 2)
    print("\n[2/4] Executando detecção matemática (Camada 1) + inferência neural (Camada 2)...")
    config = DetectorConfig(
        min_radius=8,
        max_radius=50,
        circularity_threshold=0.65,
        min_combined_score=0.35,
    )
    
    candidates = detect_and_classify_screws(
        pcb_image,
        detector_config=config,
        weights_path=weights_path,
        uncertainty_threshold=0.60
    )
    print(f"      -> Total de candidatos processados e classificados: {len(candidates)}")

    # 3. Exibir tabela formatada
    print("\n[3/4] Tabela de Classificação Inteligente:")
    print("-" * 85)
    print(f"{'ID':<4} | {'Centro (x, y)':<15} | {'Raio':<6} | {'Math Score':<11} | {'Classe Predita':<15} | {'Confiança':<10} | {'Status'}")
    print("-" * 85)

    for c in candidates:
        cx, cy = c.center["x"], c.center["y"]
        pred = c.predicted_class or "N/A"
        conf = f"{c.confidence * 100:.1f}%" if c.confidence else "N/A"
        status = "[PARAFUSO]" if pred in ["phillips", "torx", "fenda", "allen"] else "[FALSO POSITIVO]" if pred == "non_screw" else "[INCERTO]"
        
        print(
            f"#{c.candidate_id:<3} | ({cx:3d}, {cy:3d}){'':<5} | "
            f"{c.radius:4.1f}px | {c.combined_math_score:10.3f}  | "
            f"{pred.upper():<15} | {conf:<10} | {status}"
        )
    print("-" * 85)

    # 4. Gerar e salvar artefatos visuais
    print("\n[4/4] Gerando arquivos de diagnóstico e saída...")
    
    # Overlay visual colorido por classe
    annotated_img = CandidateVisualizer.draw_candidates(pcb_image, candidates, show_class=True)
    cv2.imwrite("output_phase2_detections.png", annotated_img)
    print("      -> Imagem com predições neurais salva: 'output_phase2_detections.png'")

    # Montagem de patches com bordas temáticas
    montage = CandidateVisualizer.create_patch_montage(candidates, patches_per_row=4, scale=3)
    if montage is not None:
        cv2.imwrite("output_phase2_montage.png", montage)
        print("      -> Montagem de patches classificados salva: 'output_phase2_montage.png'")

    # JSON exportado
    json_data = [c.to_dict(include_patch=False) for c in candidates]
    with open("output_phase2_candidates.json", "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2)
    print("      -> Dados estruturados salvos: 'output_phase2_candidates.json'")

    # Exportar também ONNX
    onnx_path = export_to_onnx(weights_path=weights_path, output_onnx_path="weights/screw_classifier.onnx")

    print("\n[OK] Pipeline Fase 2 concluida com sucesso!\n")


if __name__ == "__main__":
    main()
