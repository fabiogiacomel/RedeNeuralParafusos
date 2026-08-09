"""
Primitivas de Movimento Cinemático e Cálculo de Trajetórias Cartesianas para Desaparafusamento.
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def rotation_matrix_to_quaternion(R: np.ndarray) -> Tuple[float, float, float, float]:
    """
    Converte uma matriz de rotação 3x3 em um quatérnion normalizado (qx, qy, qz, qw).
    """
    tr = R[0, 0] + R[1, 1] + R[2, 2]

    if tr > 0:
        S = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * S
        qx = (R[2, 1] - R[1, 2]) / S
        qy = (R[0, 2] - R[2, 0]) / S
        qz = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / S
        qx = 0.25 * S
        qy = (R[0, 1] + R[1, 0]) / S
        qz = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / S
        qx = (R[0, 1] + R[1, 0]) / S
        qy = 0.25 * S
        qz = (R[1, 2] + R[2, 1]) / S
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / S
        qx = (R[0, 2] + R[2, 0]) / S
        qy = (R[1, 2] + R[2, 1]) / S
        qz = 0.25 * S

    # Normalização
    norm = math.sqrt(qx**2 + qy**2 + qz**2 + qw**2)
    if norm > 1e-7:
        qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm

    return round(float(qx), 5), round(float(qy), 5), round(float(qz), 5), round(float(qw), 5)


def compute_approach_rotation_matrix(surface_normal: Tuple[float, float, float], yaw_theta_rad: float) -> np.ndarray:
    """
    Calcula a matriz de rotação 3x3 do TCP da parafusadeira:
    - O eixo Z do TCP aponta em direção oposta à normal da superfície (-n).
    - O eixo X do TCP alinha-se ao ângulo theta da ranhura do parafuso.
    """
    nx, ny, nz = surface_normal
    n_vec = np.array([nx, ny, nz], dtype=np.float64)
    norm = np.linalg.norm(n_vec)
    if norm > 1e-7:
        n_vec = n_vec / norm
    else:
        n_vec = np.array([0.0, 0.0, 1.0])

    # O eixo Z do TCP entra no parafuso (sentido contrário à normal de superfície)
    z_tcp = -n_vec

    # Vetor de referência ortogonal
    if abs(z_tcp[0]) < 0.9 and abs(z_tcp[1]) < 0.9:
        ref = np.array([1.0, 0.0, 0.0])
    else:
        ref = np.array([0.0, 1.0, 0.0])

    y0 = np.cross(z_tcp, ref)
    y0 = y0 / np.linalg.norm(y0)
    x0 = np.cross(y0, z_tcp)

    # Rotação em torno do eixo Z do TCP pelo ângulo da ranhura (yaw_theta_rad)
    cos_t = math.cos(yaw_theta_rad)
    sin_t = math.sin(yaw_theta_rad)
    x_tcp = cos_t * x0 + sin_t * y0
    x_tcp = x_tcp / np.linalg.norm(x_tcp)
    y_tcp = np.cross(z_tcp, x_tcp)

    R = np.column_stack([x_tcp, y_tcp, z_tcp])
    return R


def compute_pre_approach_pose(
    target_position: Tuple[float, float, float],
    surface_normal: Tuple[float, float, float],
    yaw_theta_rad: float,
    retreat_distance_m: float = 0.10
) -> Dict[str, Any]:
    """
    Calcula a pose 3D de pré-aproximação recuada ao longo do vetor normal da superfície.
    """
    X, Y, Z = target_position
    nx, ny, nz = surface_normal
    
    pre_x = X + nx * retreat_distance_m
    pre_y = Y + ny * retreat_distance_m
    pre_z = Z + nz * retreat_distance_m

    R = compute_approach_rotation_matrix(surface_normal, yaw_theta_rad)
    qx, qy, qz, qw = rotation_matrix_to_quaternion(R)

    return {
        "position": (round(pre_x, 5), round(pre_y, 5), round(pre_z, 5)),
        "orientation": (qx, qy, qz, qw),
        "distance_to_target_m": retreat_distance_m
    }


def compute_approach_pose(
    target_position: Tuple[float, float, float],
    surface_normal: Tuple[float, float, float],
    yaw_theta_rad: float
) -> Dict[str, Any]:
    """
    Calcula a pose 3D exata de contato com a cabeça do parafuso.
    """
    R = compute_approach_rotation_matrix(surface_normal, yaw_theta_rad)
    qx, qy, qz, qw = rotation_matrix_to_quaternion(R)

    return {
        "position": (round(target_position[0], 5), round(target_position[1], 5), round(target_position[2], 5)),
        "orientation": (qx, qy, qz, qw),
        "distance_to_target_m": 0.0
    }


def compute_unscrew_linear_path(
    target_position: Tuple[float, float, float],
    surface_normal: Tuple[float, float, float],
    yaw_theta_rad: float,
    unscrew_depth_m: float = 0.015,
    steps: int = 10
) -> List[Dict[str, Any]]:
    """
    Gera waypoints cartesianos lineares de alta densidade simulando o recuo de rosca sincronizado ao giro do bit.
    """
    X, Y, Z = target_position
    nx, ny, nz = surface_normal
    R = compute_approach_rotation_matrix(surface_normal, yaw_theta_rad)
    qx, qy, qz, qw = rotation_matrix_to_quaternion(R)

    waypoints = []
    for step in range(steps + 1):
        fraction = float(step) / float(steps)
        d = unscrew_depth_m * fraction
        wx = X + nx * d
        wy = Y + ny * d
        wz = Z + nz * d
        waypoints.append({
            "step": step,
            "position": (round(wx, 5), round(wy, 5), round(wz, 5)),
            "orientation": (qx, qy, qz, qw),
            "retraction_m": round(d, 5)
        })

    return waypoints


def compute_retract_pose(
    target_position: Tuple[float, float, float],
    surface_normal: Tuple[float, float, float],
    yaw_theta_rad: float,
    retract_distance_m: float = 0.15
) -> Dict[str, Any]:
    """
    Calcula a pose 3D de recuo seguro após a extração do parafuso.
    """
    return compute_pre_approach_pose(
        target_position=target_position,
        surface_normal=surface_normal,
        yaw_theta_rad=yaw_theta_rad,
        retreat_distance_m=retract_distance_m
    )
