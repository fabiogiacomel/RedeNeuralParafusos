"""
Testes unitários para primitivas de movimento, alinhamento de TCP e máquina de estados de desaparafusamento.
"""

import math
import numpy as np
import pytest

from screw_detector.models_robot import ScrewDisassemblyTarget
from screw_disassembly_sim.screw_disassembly_sim.motion_primitives import (
    rotation_matrix_to_quaternion,
    compute_approach_rotation_matrix,
    compute_pre_approach_pose,
    compute_approach_pose,
    compute_unscrew_linear_path,
    compute_retract_pose
)
from screw_disassembly_sim.screw_disassembly_sim.disassembly_executor_node import DisassemblyExecutorNode


def test_rotation_matrix_to_quaternion():
    """Valida a conversão de matriz 3x3 em quatérnion normalizado."""
    # Matriz identidade -> Quatérnion (0, 0, 0, 1)
    I = np.eye(3)
    qx, qy, qz, qw = rotation_matrix_to_quaternion(I)
    assert math.isclose(qw, 1.0, abs_tol=1e-4)
    assert math.isclose(qx, 0.0, abs_tol=1e-4)

    # Rotação de 90° em torno de Z
    R_z90 = np.array([
        [0, -1, 0],
        [1,  0, 0],
        [0,  0, 1]
    ], dtype=np.float64)
    qx, qy, qz, qw = rotation_matrix_to_quaternion(R_z90)
    norm = math.sqrt(qx**2 + qy**2 + qz**2 + qw**2)
    assert math.isclose(norm, 1.0, abs_tol=1e-4)
    assert math.isclose(qz, math.sin(math.pi / 4), abs_tol=1e-3)


def test_approach_rotation_matrix_alignment():
    """Valida que o eixo Z da ferramenta aponta estritamente em -n."""
    normal = (0.0, 0.1045, 0.9945)  # Pitch +6.0 deg
    yaw_theta = math.radians(22.5)   # Rotação da fenda de 22.5°

    R = compute_approach_rotation_matrix(normal, yaw_theta)

    # Verifica ortogonalidade R^T * R = I
    assert np.allclose(np.dot(R.T, R), np.eye(3), atol=1e-4)

    # O eixo Z do TCP (terceira coluna de R) deve ser paralelo a -normal
    z_tcp = R[:, 2]
    n_vec = np.array(normal) / np.linalg.norm(normal)
    assert math.isclose(float(np.dot(z_tcp, n_vec)), -1.0, abs_tol=1e-4)


def test_motion_primitives_distances():
    """Valida distâncias e direções dos waypoints cartesianos."""
    target_pos = (0.05, -0.02, 0.35)
    normal = (0.0, 0.0, 1.0)
    yaw = 0.0

    # 1. Pré-aproximação (offset de 10cm)
    pre_pose = compute_pre_approach_pose(target_pos, normal, yaw, retreat_distance_m=0.10)
    assert math.isclose(pre_pose["position"][2], 0.45, abs_tol=1e-4)
    dist_pre = np.linalg.norm(np.array(pre_pose["position"]) - np.array(target_pos))
    assert math.isclose(dist_pre, 0.10, abs_tol=1e-4)

    # 2. Aproximação exata (distância zero)
    app_pose = compute_approach_pose(target_pos, normal, yaw)
    assert app_pose["position"] == target_pos

    # 3. Trajetória linear de extração (1.5cm)
    path = compute_unscrew_linear_path(target_pos, normal, yaw, unscrew_depth_m=0.015, steps=10)
    assert len(path) == 11
    assert path[0]["position"] == target_pos
    assert math.isclose(path[-1]["position"][2], 0.365, abs_tol=1e-4)

    # 4. Retração de segurança (15cm)
    retract_pose = compute_retract_pose(target_pos, normal, yaw, retract_distance_m=0.15)
    assert math.isclose(retract_pose["position"][2], 0.50, abs_tol=1e-4)


def test_disassembly_executor_fsm_cycle():
    """Valida o ciclo completo da máquina de estados para múltiplos parafusos."""
    executor = DisassemblyExecutorNode("test_fsm_node")

    targets = [
        ScrewDisassemblyTarget(
            target_id=1,
            candidate_class="phillips",
            confidence=0.99,
            position_3d_meters=(0.04, -0.01, 0.34),
            orientation_euler_rad=(0.0, 0.0, 0.2),
            surface_normal=(0.0, 0.0, 1.0),
            recommended_tool="PH2",
            torque_direction="CCW",
            status="READY_FOR_DISASSEMBLY"
        ),
        ScrewDisassemblyTarget(
            target_id=2,
            candidate_class="torx",
            confidence=0.98,
            position_3d_meters=(-0.05, 0.02, 0.36),
            orientation_euler_rad=(0.0, 0.0, -0.4),
            surface_normal=(0.0, 0.0, 1.0),
            recommended_tool="T8",
            torque_direction="CCW",
            status="READY_FOR_DISASSEMBLY"
        ),
        ScrewDisassemblyTarget(
            target_id=3,
            candidate_class="non_screw",
            confidence=0.96,
            position_3d_meters=(0.10, 0.10, 0.35),
            orientation_euler_rad=(0.0, 0.0, 0.0),
            surface_normal=(0.0, 0.0, 1.0),
            recommended_tool="NONE",
            torque_direction="NONE",
            status="NON_SCREW"
        )
    ]

    executor.load_targets(targets)
    assert len(executor.targets_queue) == 2  # Apenas os 2 READY_FOR_DISASSEMBLY

    summary = executor.run_disassembly_cycle()

    assert summary["status"] == "COMPLETED"
    assert summary["total_screws_removed"] == 2
    assert summary["removed_ids"] == [1, 2]
    assert executor.current_state == DisassemblyExecutorNode.STATE_COMPLETED
    assert len(summary["log"]) > 10
