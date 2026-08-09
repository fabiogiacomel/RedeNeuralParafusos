"""
Testes unitários para a pipeline robótica, ScrewDisassemblyTarget e serialização ROS2.
"""

import json
import os
import numpy as np
import pytest

from demo import generate_e_waste_pcb_sample
from screw_detector import (
    PinholeCameraModel,
    ScrewDisassemblyTarget,
    euler_to_quaternion,
    generate_disassembly_targets
)


def test_screw_disassembly_target_ros2_serialization():
    """Valida a serialização no padrão ROS2 PoseStamped."""
    target = ScrewDisassemblyTarget(
        target_id=1,
        candidate_class="phillips",
        confidence=0.985,
        position_3d_meters=(0.052, -0.018, 0.345),
        orientation_euler_rad=(0.05, -0.03, 0.392),
        surface_normal=(0.049, -0.029, 0.998),
        recommended_tool="PH2",
        torque_direction="CCW",
        status="READY_FOR_DISASSEMBLY"
    )

    ros_msg = target.to_ros_message(frame_id="camera_link")

    assert ros_msg["target_id"] == 1
    assert ros_msg["status"] == "READY_FOR_DISASSEMBLY"
    assert ros_msg["header"]["frame_id"] == "camera_link"
    assert ros_msg["pose"]["position"]["z"] == 0.345
    assert "orientation" in ros_msg["pose"]
    assert ros_msg["disassembly_command"]["tool_type"] == "PH2"
    assert ros_msg["disassembly_command"]["torque_direction"] == "CCW"

    # Validação da serialização JSON
    json_str = target.to_json()
    parsed = json.loads(json_str)
    assert parsed["recommended_tool"] == "PH2"
    assert parsed["position_3d_meters"]["z"] == 0.345


def test_euler_to_quaternion_normalization():
    """Valida que o quatérnion gerado é normalizado (norma = 1.0)."""
    qx, qy, qz, qw = euler_to_quaternion(0.1, -0.2, 0.5)
    norm = math_norm = np.sqrt(qx**2 + qy**2 + qz**2 + qw**2)
    assert np.isclose(norm, 1.0, atol=1e-3)


def test_end_to_end_robot_pipeline():
    """Valida a pipeline integrada Camada 1 + 2 + 3 + 4 gerando alvos 3D."""
    rgb_img = generate_e_waste_pcb_sample(width=800, height=600)
    
    # Gera mapa de profundidade sintético inclinado
    cam = PinholeCameraModel(fx=600.0, fy=600.0, cx=400.0, cy=300.0, width=800, height=600)
    u_grid, v_grid = np.meshgrid(np.arange(800), np.arange(600))
    depth_map = (0.35 + 0.0001 * (u_grid - 400) + 0.00015 * (v_grid - 300)).astype(np.float32)

    targets = generate_disassembly_targets(
        image_input=rgb_img,
        depth_map_meters=depth_map,
        camera_model=cam,
        weights_path="weights/best_screw_pose_classifier.pth"
    )

    assert len(targets) > 0
    
    # Verifica que pelo menos um alvo é READY_FOR_DISASSEMBLY com ferramenta válida
    ready_targets = [t for t in targets if t.status == "READY_FOR_DISASSEMBLY"]
    assert len(ready_targets) > 0

    for t in ready_targets:
        assert t.recommended_tool in ["PH1", "PH2", "T5", "T6", "T8", "T10", "SL3", "SL4", "H2", "H2.5"]
        assert t.torque_direction == "CCW"
        assert t.position_3d_meters[2] > 0.20  # Z > 20cm
        assert len(t.surface_normal) == 3
        assert np.isclose(np.linalg.norm(t.surface_normal), 1.0, atol=1e-3)
