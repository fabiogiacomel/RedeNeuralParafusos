"""
Demonstração Completa da Fase 4: Projeção 3D (RGB-D), Vetor Normal e Geração de Targets Robóticos (ROS2).
"""

import json
import math
import os
import cv2
import numpy as np

from demo import generate_e_waste_pcb_sample
from screw_detector import (
    PinholeCameraModel,
    CandidateVisualizer,
    generate_disassembly_targets
)


def generate_synthetic_rgbd_scene(
    width: int = 800,
    height: int = 600,
    base_depth_m: float = 0.35,
    pitch_deg: float = 6.0,
    roll_deg: float = -5.0,
    depth_noise_std_m: float = 0.0015
):
    """
    Gera um par RGB + Mapa de Profundidade (metros) simulando uma PCB fisicamente inclinada na esteira.
    """
    rgb_img = generate_e_waste_pcb_sample(width=width, height=height)

    # Criação do plano 3D com inclinação física
    cam = PinholeCameraModel(fx=600.0, fy=600.0, cx=width / 2.0, cy=height / 2.0, width=width, height=height)

    # Vetor normal desejado a partir dos ângulos de inclinação
    pitch_rad = math.radians(pitch_deg)
    roll_rad = math.radians(roll_deg)
    
    # n_x = sin(roll), n_y = -sin(pitch), n_z = cos(roll)*cos(pitch)
    nx = math.sin(roll_rad)
    ny = -math.sin(pitch_rad)
    nz = math.cos(roll_rad) * math.cos(pitch_rad)
    normal = np.array([nx, ny, nz], dtype=np.float64)
    normal = normal / np.linalg.norm(normal)

    u_grid, v_grid = np.meshgrid(np.arange(width), np.arange(height))
    
    # Z(u, v) a partir da equação do plano 3D passando pelo ponto central (0, 0, base_depth_m)
    # n_x * X + n_y * Y + n_z * (Z - Z0) = 0
    # n_x * (u - cx)*Z/fx + n_y * (v - cy)*Z/fy + n_z * Z = n_z * Z0
    # Z = (n_z * Z0) / [ n_z + n_x * (u - cx)/fx + n_y * (v - cy)/fy ]
    denom = normal[2] + normal[0] * (u_grid - cam.cx) / cam.fx + normal[1] * (v_grid - cam.cy) / cam.fy
    depth_map = (normal[2] * base_depth_m) / np.maximum(denom, 1e-4)

    # Adição de ruído gaussiano de sensor RGB-D (ex: Intel RealSense D435)
    noise = np.random.normal(0.0, depth_noise_std_m, (height, width))
    depth_map = np.clip(depth_map + noise, 0.10, 1.00).astype(np.float32)

    return rgb_img, depth_map, cam


def main():
    print("=" * 110)
    print("  FASE 4: PROJEÇÃO 3D (RGB-D), VETOR NORMAL DE SUPERFÍCIE E TARGETS ROBÓTICOS (ROS2)")
    print("=" * 110)

    weights_path = "weights/best_screw_pose_classifier.pth"
    if not os.path.exists(weights_path):
        print(f"[!] Pesos não encontrados em '{weights_path}'. Execute 'python train_pose.py' primeiro.")
        return

    # 1. Gerar cena RGB-D sintética com PCB inclinada
    print("\n[1/4] Gerando cena RGB-D sintética (Pitch: +6.0 deg, Roll: -5.0 deg, Z0: 0.35m, Ruído: 1.5mm)...")
    rgb_image, depth_map, camera_model = generate_synthetic_rgbd_scene(
        width=800,
        height=600,
        base_depth_m=0.35,
        pitch_deg=6.0,
        roll_deg=-5.0
    )

    # 2. Executar Pipeline Integrada de 4 Camadas
    print("\n[2/4] Executando Camadas 1, 2, 3 e 4 (Filtro Geométrico + Classificação + Pose 2D + Mapeamento 3D)...")
    targets = generate_disassembly_targets(
        image_input=rgb_image,
        depth_map_meters=depth_map,
        camera_model=camera_model,
        weights_path=weights_path,
        uncertainty_threshold=0.60
    )
    print(f"      -> Total de alvos 3D processados: {len(targets)}")

    # 3. Exibir Tabela de Comandos para o Braço Robótico
    print("\n[3/4] Tabela de Targets 3D para o Controlador Robótico (ROS2 / MoveIt):")
    print("-" * 125)
    print(
        f"{'ID':<4} | {'Classe':<10} | {'Conf':<6} | {'Posição 3D (X, Y, Z) [cm]':<28} | "
        f"{'Euler (R, P, Yaw) [deg]':<25} | {'Ferramenta':<10} | {'Torque':<6} | {'Status'}"
    )
    print("-" * 125)

    for t in targets:
        X_cm = t.position_3d_meters[0] * 100.0
        Y_cm = t.position_3d_meters[1] * 100.0
        Z_cm = t.position_3d_meters[2] * 100.0
        pos_str = f"({X_cm:+5.1f}, {Y_cm:+5.1f}, {Z_cm:5.1f})cm"

        roll_deg = math.degrees(t.orientation_euler_rad[0])
        pitch_deg = math.degrees(t.orientation_euler_rad[1])
        yaw_deg = math.degrees(t.orientation_euler_rad[2])
        rot_str = f"({roll_deg:+4.1f}, {pitch_deg:+4.1f}, {yaw_deg:+5.1f})deg"

        conf_str = f"{t.confidence * 100:.0f}%"
        tool_str = t.recommended_tool if t.recommended_tool != "NONE" else "--"
        torque_str = t.torque_direction if t.torque_direction != "NONE" else "--"

        print(
            f"#{t.target_id:<3} | "
            f"{t.candidate_class.upper():<10} | "
            f"{conf_str:<6} | "
            f"{pos_str:<28} | "
            f"{rot_str:<25} | "
            f"{tool_str:<10} | "
            f"{torque_str:<6} | "
            f"[{t.status}]"
        )
    print("-" * 125)

    # 4. Gerar e salvar artefatos visuais e arquivos ROS2
    print("\n[4/4] Gerando arquivos de diagnóstico visual e mensagens ROS2...")

    # Imagem RGB + Mapa de Profundidade lado a lado
    depth_colored = CandidateVisualizer.visualize_depth_map(depth_map)
    rgbd_side_by_side = np.hstack([rgb_image, depth_colored])
    cv2.imwrite("output_phase4_rgbd.png", rgbd_side_by_side)
    print("      -> Imagem RGB-D (RGB + Depth Map) salva: 'output_phase4_rgbd.png'")

    # Imagem com anotações de alvos 3D e vetores normais
    annotated_3d = CandidateVisualizer.draw_targets_3d(rgb_image, targets, camera_model)
    cv2.imwrite("output_phase4_3d_annotated.png", annotated_3d)
    print("      -> Imagem anotada com vetores normais e alvos 3D salva: 'output_phase4_3d_annotated.png'")

    # Exportação JSON estruturada
    json_targets = [t.to_dict() for t in targets]
    with open("output_phase4_targets.json", "w", encoding="utf-8") as f:
        json.dump(json_targets, f, indent=2)
    print("      -> Lista de alvos 3D salva: 'output_phase4_targets.json'")

    # Exportação de mensagens no padrão ROS2 PoseStamped
    ros2_msgs = [t.to_ros_message(frame_id="camera_color_optical_frame") for t in targets]
    with open("output_phase4_ros2_messages.json", "w", encoding="utf-8") as f:
        json.dump(ros2_msgs, f, indent=2)
    print("      -> Mensagens ROS2 PoseStamped salvas: 'output_phase4_ros2_messages.json'")

    print("\n[OK] Pipeline Fase 4 (Camadas 1, 2, 3 e 4) concluida com exito!\n")


if __name__ == "__main__":
    main()
