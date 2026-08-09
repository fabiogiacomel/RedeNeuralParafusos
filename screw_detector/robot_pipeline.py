"""
Pipeline Unificada de Processamento 3D e Geração de Alvos Robóticos de Desmontagem.
"""

import math
from pathlib import Path
from typing import List, Optional, Union
import numpy as np

from .camera_model import PinholeCameraModel
from .config import DetectorConfig
from .classifier_integration import detect_and_estimate_screw_pose
from .models import ScrewCandidate
from .models_robot import ScrewDisassemblyTarget
from .tool_selector import select_tool, pixel_to_mm


def generate_disassembly_targets(
    image_input: Union[str, Path, np.ndarray],
    depth_map_meters: np.ndarray,
    camera_model: Optional[PinholeCameraModel] = None,
    weights_path: str = "weights/best_screw_pose_classifier.pth",
    detector_config: Optional[DetectorConfig] = None,
    uncertainty_threshold: float = 0.60
) -> List[ScrewDisassemblyTarget]:
    """
    Executa a pipeline completa (Camadas 1, 2, 3 e 4):
    1. Filtro geométrico matemático
    2. Classificação híbrida (CNN + MLP)
    3. Pose 2D e refinamento sub-pixel
    4. Retroprojeção 3D, vetor normal de superfície e seleção mecânica de ferramentas.
    
    Args:
        image_input: Imagem RGB/BGR (caminho ou numpy array).
        depth_map_meters: Matriz 2D com as profundidades Z em metros.
        camera_model: Modelo Pinhole calibrado (K).
        weights_path: Pesos da rede multi-tarefa.
        detector_config: Configurações da detecção geométrica.
        uncertainty_threshold: Limiar de corte para incerteza.
        
    Returns:
        List[ScrewDisassemblyTarget]: Lista de alvos 3D prontos para o robô e ROS2.
    """
    # 1. Executa Camadas 1, 2 e 3
    candidates = detect_and_estimate_screw_pose(
        image_input=image_input,
        detector_config=detector_config,
        weights_path=weights_path,
        uncertainty_threshold=uncertainty_threshold
    )

    h, w = depth_map_meters.shape
    if camera_model is None:
        camera_model = PinholeCameraModel(width=w, height=h, cx=w / 2.0, cy=h / 2.0)

    targets: List[ScrewDisassemblyTarget] = []

    for cand in candidates:
        sub_x, sub_y = cand.subpixel_center if cand.subpixel_center != (0.0, 0.0) else (float(cand.center["x"]), float(cand.center["y"]))
        ix = int(round(np.clip(sub_x, 0, w - 1)))
        iy = int(round(np.clip(sub_y, 0, h - 1)))

        # Leitura da profundidade Z no centro do candidato (com interpolação/janela se necessário)
        depth_z = float(depth_map_meters[iy, ix])
        if depth_z <= 0.05 or np.isnan(depth_z):
            # Janela de fallback para profundidade válida
            local_win = depth_map_meters[max(0, iy - 3):min(h, iy + 4), max(0, ix - 3):min(w, ix + 4)]
            valid_z = local_win[local_win > 0.05]
            depth_z = float(np.median(valid_z)) if len(valid_z) > 0 else 0.30  # 30cm padrão

        # 2. Retroprojeção para o espaço 3D (X, Y, Z) em metros
        X, Y, Z = camera_model.back_project(sub_x, sub_y, depth_z)

        # 3. Estimação do vetor normal da superfície e inclinações (Roll, Pitch)
        normal_vec, roll_rad, pitch_rad = camera_model.estimate_surface_normal(
            depth_map=depth_map_meters,
            center_px=(sub_x, sub_y),
            radius_px=cand.radius
        )

        # Yaw é a rotação da ranhura estimada em radianos
        yaw_rad = math.radians(cand.rotation_deg)
        orientation_euler_rad = (roll_rad, pitch_rad, yaw_rad)

        # 4. Conversão métrica do encaixe da ranhura (mm) e seleção da ferramenta
        d_inner_mm = pixel_to_mm(cand.inner_drive_size_px, Z, camera_model.f_mean)
        cls_name = cand.predicted_class or "uncertain"
        recommended_tool, torque_direction = select_tool(cls_name, d_inner_mm)

        # 5. Status operacional do alvo
        if cls_name in ["phillips", "torx", "fenda", "allen"]:
            status = "READY_FOR_DISASSEMBLY"
        elif cls_name == "non_screw":
            status = "NON_SCREW"
        else:
            status = "UNCERTAIN"

        targets.append(
            ScrewDisassemblyTarget(
                target_id=cand.candidate_id,
                candidate_class=cls_name,
                confidence=cand.confidence if cand.confidence is not None else 0.0,
                position_3d_meters=(X, Y, Z),
                orientation_euler_rad=orientation_euler_rad,
                surface_normal=(float(normal_vec[0]), float(normal_vec[1]), float(normal_vec[2])),
                recommended_tool=recommended_tool,
                torque_direction=torque_direction,
                status=status
            )
        )

    return targets
