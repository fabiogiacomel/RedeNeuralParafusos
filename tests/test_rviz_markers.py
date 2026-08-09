"""
Testes unitários para o gerador de marcadores 3D RViz2 (rviz_markers.py).
"""

import pytest
from screw_detector.models_robot import ScrewDisassemblyTarget
from screw_detector_ros.screw_detector_ros.rviz_markers import create_marker_array


def test_rviz_marker_generation_structure():
    """Valida a criação de esferas, setas normais e rótulos de texto 3D."""
    target1 = ScrewDisassemblyTarget(
        target_id=1,
        candidate_class="phillips",
        confidence=0.98,
        position_3d_meters=(0.05, -0.02, 0.35),
        orientation_euler_rad=(0.0, 0.0, 0.5),
        surface_normal=(0.0, 0.0, 1.0),
        recommended_tool="PH2",
        torque_direction="CCW",
        status="READY_FOR_DISASSEMBLY"
    )

    target2 = ScrewDisassemblyTarget(
        target_id=2,
        candidate_class="non_screw",
        confidence=0.95,
        position_3d_meters=(0.10, 0.05, 0.36),
        orientation_euler_rad=(0.0, 0.0, 0.0),
        surface_normal=(0.0, 0.0, 1.0),
        recommended_tool="NONE",
        torque_direction="NONE",
        status="NON_SCREW"
    )

    markers = create_marker_array([target1, target2], frame_id="camera_color_optical_frame")

    if hasattr(markers, "markers"):
        # Ambiente com ROS2 nativo
        m_list = markers.markers
        assert len(m_list) >= 4  # DeleteAll + Sphere1 + Arrow1 + Text1 + Sphere2 + Text2
    else:
        # Ambiente mock/teste
        assert len(markers) == 5  # Sphere1, Arrow1, Text1, Sphere2, Text2
        types = [m["type"] for m in markers]
        assert "SPHERE" in types
        assert "ARROW" in types
        assert "TEXT_VIEW_FACING" in types
