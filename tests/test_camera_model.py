"""
Testes unitários para o módulo camera_model (Pinhole, Retroprojeção e Estimação de Vetor Normal).
"""

import math
import numpy as np
import pytest

from screw_detector.camera_model import PinholeCameraModel


def test_pinhole_camera_intrinsics_and_projection():
    """Valida a matriz K, retroprojeção 3D e projeção 2D de ida e volta."""
    cam = PinholeCameraModel(fx=600.0, fy=600.0, cx=400.0, cy=300.0, width=800, height=600)

    K = cam.K
    assert K.shape == (3, 3)
    assert K[0, 0] == 600.0
    assert K[1, 1] == 600.0
    assert K[0, 2] == 400.0
    assert K[1, 2] == 300.0

    # Ponto no centro da imagem (400, 300) a 0.50m deve ter X=0, Y=0, Z=0.50
    X, Y, Z = cam.back_project(400.0, 300.0, 0.50)
    assert math.isclose(X, 0.0, abs_tol=1e-4)
    assert math.isclose(Y, 0.0, abs_tol=1e-4)
    assert math.isclose(Z, 0.50, abs_tol=1e-4)

    # Projeção inversa de volta para 2D
    u, v = cam.project(X, Y, Z)
    assert math.isclose(u, 400.0, abs_tol=1e-4)
    assert math.isclose(v, 300.0, abs_tol=1e-4)

    # Ponto fora do eixo
    X2, Y2, Z2 = cam.back_project(500.0, 350.0, 0.60)
    u2, v2 = cam.project(X2, Y2, Z2)
    assert math.isclose(u2, 500.0, abs_tol=1e-4)
    assert math.isclose(v2, 350.0, abs_tol=1e-4)


def test_surface_normal_flat_plane():
    """Valida a estimação do vetor normal para uma superfície perfeitamente plana perpendicular à câmera."""
    cam = PinholeCameraModel(fx=600.0, fy=600.0, cx=400.0, cy=300.0, width=800, height=600)

    # Mapa de profundidade uniforme a 0.35m
    depth_map = np.ones((600, 800), dtype=np.float32) * 0.35

    normal, roll_rad, pitch_rad = cam.estimate_surface_normal(
        depth_map=depth_map,
        center_px=(400.0, 300.0),
        radius_px=25.0
    )

    # Normal deve ser (0, 0, 1)
    assert np.allclose(normal, np.array([0.0, 0.0, 1.0]), atol=1e-3)
    assert math.isclose(roll_rad, 0.0, abs_tol=1e-3)
    assert math.isclose(pitch_rad, 0.0, abs_tol=1e-3)


def test_surface_normal_tilted_plane():
    """Valida a estimação do vetor normal em um plano analiticamente inclinado."""
    cam = PinholeCameraModel(fx=600.0, fy=600.0, cx=400.0, cy=300.0, width=800, height=600)

    # Cria plano com inclinação conhecida: Z(u, v) = Z0 + a*(u-cx) + b*(v-cy)
    # Com a = 0.0002, b = 0.0003
    Z0 = 0.35
    a = 0.0002
    b = 0.00015

    u_grid, v_grid = np.meshgrid(np.arange(800), np.arange(600))
    depth_map = (Z0 + a * (u_grid - 400.0) + b * (v_grid - 300.0)).astype(np.float32)

    normal, roll_rad, pitch_rad = cam.estimate_surface_normal(
        depth_map=depth_map,
        center_px=(400.0, 300.0),
        radius_px=30.0
    )

    # O vetor normal deve ter componente Z dominante positiva e norma 1.0
    assert normal[2] > 0.90
    assert math.isclose(np.linalg.norm(normal), 1.0, abs_tol=1e-4)
    # Roll e pitch devem ser não-nulos
    assert not math.isclose(roll_rad, 0.0, abs_tol=1e-4)
    assert not math.isclose(pitch_rad, 0.0, abs_tol=1e-4)
