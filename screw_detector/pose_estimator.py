"""
Módulo de Estimação de Pose 2D, Refinamento Sub-pixel, Canonicalização de Simetria e Dimensões.
"""

import math
from typing import Optional, Tuple
import numpy as np


def vector_to_angle_deg(sin_val: float, cos_val: float, eps: float = 1e-7) -> float:
    """
    Converte os componentes trigonométricos contínuos (sin, cos) em ângulo em graus [-180°, 180°].
    Garante estabilidade numérica com epsilon.
    """
    norm = math.sqrt(sin_val**2 + cos_val**2) + eps
    s_norm = sin_val / norm
    c_norm = cos_val / norm
    angle_rad = math.atan2(s_norm, c_norm)
    return math.degrees(angle_rad)


def angle_deg_to_vector(angle_deg: float) -> Tuple[float, float]:
    """Converte um ângulo em graus para o vetor unitário contínuo (sin, cos)."""
    rad = math.radians(angle_deg)
    return math.sin(rad), math.cos(rad)


def canonicalize_angle(angle_deg: float, class_name: str) -> float:
    """
    Canonicaliza o ângulo predito para o intervalo de simetria fundamental da classe do parafuso:
    - fenda: Simetria de 180° -> [-90°, +90°]
    - phillips: Simetria de 90° -> [-45°, +45°]
    - torx: Simetria de 60° -> [-30°, +30°]
    - allen: Simetria de 60° -> [-30°, +30°]
    - non_screw / uncertain: 0.0°
    """
    if class_name in ["non_screw", "uncertain"]:
        return 0.0

    if class_name == "fenda":
        period = 180.0
        half = 90.0
    elif class_name == "phillips":
        period = 90.0
        half = 45.0
    elif class_name in ["torx", "allen"]:
        period = 60.0
        half = 30.0
    else:
        period = 360.0
        half = 180.0

    canonical = ((angle_deg + half) % period) - half
    return float(canonical)


def angular_distance_with_symmetry(pred_deg: float, target_deg: float, class_name: str) -> float:
    """
    Calcula a menor distância angular em graus entre duas orientações considerando a simetria da classe.
    """
    if class_name in ["non_screw", "uncertain"]:
        return 0.0

    if class_name == "fenda":
        period = 180.0
    elif class_name == "phillips":
        period = 90.0
    elif class_name in ["torx", "allen"]:
        period = 60.0
    else:
        period = 360.0

    diff = abs(pred_deg - target_deg) % period
    min_diff = min(diff, period - diff)
    return float(min_diff)


def estimate_screw_dimensions(
    radius: float,
    class_name: str,
    patch_32x32: Optional[np.ndarray] = None
) -> Tuple[float, float]:
    """
    Calcula as dimensões estimadas da cabeça e do encaixe interno (drive size) em pixels.
    
    Retorna:
        Tuple[outer_diameter_px, inner_drive_size_px]
    """
    outer_diameter_px = 2.0 * float(radius)

    if class_name == "phillips":
        # Encaixe da cruz: ~1.3 * r
        inner_drive_size_px = 1.30 * radius
    elif class_name == "torx":
        # Encaixe da estrela: ~1.1 * r
        inner_drive_size_px = 1.10 * radius
    elif class_name == "fenda":
        # Comprimento da ranhura: ~1.44 * r
        inner_drive_size_px = 1.44 * radius
    elif class_name == "allen":
        # Largura entre faces do hexágono: ~0.96 * r
        inner_drive_size_px = 0.96 * radius
    else:
        inner_drive_size_px = 0.0

    return round(outer_diameter_px, 2), round(inner_drive_size_px, 2)
