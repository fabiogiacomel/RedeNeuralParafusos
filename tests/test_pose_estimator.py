"""
Testes unitários para o módulo pose_estimator (conversão trigonométrica, simetria e dimensões).
"""

import math
import pytest

from screw_detector.pose_estimator import (
    vector_to_angle_deg,
    angle_deg_to_vector,
    canonicalize_angle,
    angular_distance_with_symmetry,
    estimate_screw_dimensions
)


def test_trigonometric_angle_conversions():
    """Valida a conversão contínua sin/cos <-> graus em todos os quadrantes."""
    test_angles = [0.0, 45.0, 90.0, 135.0, 180.0, -45.0, -90.0, -135.0, -180.0]

    for angle in test_angles:
        s, c = angle_deg_to_vector(angle)
        assert -1.0 <= s <= 1.0
        assert -1.0 <= c <= 1.0
        assert math.isclose(s**2 + c**2, 1.0, abs_tol=1e-5)

        reconstructed = vector_to_angle_deg(s, c)
        # Lida com equivalência periódica de 180° e -180°
        if abs(angle) == 180.0:
            assert math.isclose(abs(reconstructed), 180.0, abs_tol=1e-4)
        else:
            assert math.isclose(reconstructed, angle, abs_tol=1e-4)


def test_canonicalize_angle_per_class():
    """Valida a canonicalização de simetria angular para cada tipo de ranhura."""
    # 1. Fenda: período 180° -> [-90°, +90°]
    assert math.isclose(canonicalize_angle(0.0, "fenda"), 0.0, abs_tol=1e-4)
    assert math.isclose(canonicalize_angle(180.0, "fenda"), 0.0, abs_tol=1e-4)
    assert math.isclose(canonicalize_angle(190.0, "fenda"), 10.0, abs_tol=1e-4)
    assert math.isclose(canonicalize_angle(-100.0, "fenda"), 80.0, abs_tol=1e-4)

    # 2. Phillips: período 90° -> [-45°, +45°]
    assert math.isclose(canonicalize_angle(0.0, "phillips"), 0.0, abs_tol=1e-4)
    assert math.isclose(canonicalize_angle(90.0, "phillips"), 0.0, abs_tol=1e-4)
    assert math.isclose(canonicalize_angle(100.0, "phillips"), 10.0, abs_tol=1e-4)

    # 3. Torx / Allen: período 60° -> [-30°, +30°]
    assert math.isclose(canonicalize_angle(0.0, "torx"), 0.0, abs_tol=1e-4)
    assert math.isclose(canonicalize_angle(60.0, "torx"), 0.0, abs_tol=1e-4)
    assert math.isclose(canonicalize_angle(70.0, "allen"), 10.0, abs_tol=1e-4)

    # 4. Non-screw / uncertain: 0.0°
    assert canonicalize_angle(45.0, "non_screw") == 0.0
    assert canonicalize_angle(45.0, "uncertain") == 0.0


def test_angular_distance_with_symmetry():
    """Valida que ângulos mecanicamente simétricos possuem distância angular zero."""
    # Phillips: 0° e 90° devem ter distância 0°
    assert math.isclose(angular_distance_with_symmetry(0.0, 90.0, "phillips"), 0.0, abs_tol=1e-4)
    # Phillips: 10° e 100° devem ter distância 0°
    assert math.isclose(angular_distance_with_symmetry(10.0, 100.0, "phillips"), 0.0, abs_tol=1e-4)
    # Phillips: 10° e 15° devem ter distância 5°
    assert math.isclose(angular_distance_with_symmetry(10.0, 15.0, "phillips"), 5.0, abs_tol=1e-4)

    # Torx: 0° e 60° devem ter distância 0°
    assert math.isclose(angular_distance_with_symmetry(0.0, 60.0, "torx"), 0.0, abs_tol=1e-4)
    # Fenda: 10° e 190° devem ter distância 0°
    assert math.isclose(angular_distance_with_symmetry(10.0, 190.0, "fenda"), 0.0, abs_tol=1e-4)


def test_estimate_screw_dimensions():
    """Valida o cálculo de diâmetros externos e tamanhos de encaixe."""
    d_out, d_in = estimate_screw_dimensions(radius=20.0, class_name="phillips")
    assert d_out == 40.0
    assert d_in == 26.0

    d_out_ns, d_in_ns = estimate_screw_dimensions(radius=20.0, class_name="non_screw")
    assert d_out_ns == 40.0
    assert d_in_ns == 0.0
