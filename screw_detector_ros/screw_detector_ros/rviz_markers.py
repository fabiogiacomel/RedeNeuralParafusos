"""
Gerador de Marcadores 3D para Visualização no RViz2 (visualization_msgs/msg/MarkerArray).
"""

import math
import time
from typing import Any, Dict, List, Optional

from screw_detector.models_robot import ScrewDisassemblyTarget, euler_to_quaternion

# Mapeamento de cores RGBA por classe
CLASS_COLOR_RGBA = {
    "phillips": (0.0, 0.55, 1.0, 0.90),   # Azul brilhante
    "torx":     (1.0, 0.45, 0.0, 0.90),   # Laranja
    "fenda":    (0.0, 0.85, 0.85, 0.90),  # Ciano
    "allen":    (0.1, 0.90, 0.2, 0.90),   # Verde
    "non_screw":(0.8, 0.1, 0.1, 0.60),    # Vermelho translúcido
    "uncertain":(0.6, 0.6, 0.6, 0.60),    # Cinza
}


def create_marker_array(
    targets: List[ScrewDisassemblyTarget],
    frame_id: str = "camera_color_optical_frame",
    ns_prefix: str = "screw_detector"
) -> Any:
    """
    Cria um MarkerArray do RViz2 com representação 3D dos alvos:
    1. Esferas nos centros físicos (SPHERE)
    2. Setas de aproximação normal da ferramenta (ARROW)
    3. Rótulos de texto 3D informando ID, classe e ferramenta sugerida (TEXT_VIEW_FACING)
    
    Compatível tanto com ambiente ROS2 real quanto com fallback para testes estruturados.
    """
    try:
        from visualization_msgs.msg import Marker, MarkerArray
        from geometry_msgs.msg import Point, Vector3, Quaternion
        from std_msgs.msg import ColorRGBA
        has_ros2_msgs = True
    except ImportError:
        has_ros2_msgs = False

    marker_list = []
    marker_id = 0

    # 1. Marcador DELETEALL para limpar visualizações obsoletas no RViz2
    if has_ros2_msgs:
        del_marker = Marker()
        del_marker.action = Marker.DELETEALL
        marker_list.append(del_marker)

    for target in targets:
        cls_name = target.candidate_class.lower()
        r, g, b, a = CLASS_COLOR_RGBA.get(cls_name, (0.7, 0.7, 0.7, 0.8))
        X, Y, Z = target.position_3d_meters
        nx, ny, nz = target.surface_normal

        # --- Marcador 1: Esfera no Centro 3D do Parafuso ---
        if has_ros2_msgs:
            sphere = Marker()
            sphere.header.frame_id = frame_id
            sphere.ns = f"{ns_prefix}_centers"
            sphere.id = marker_id
            sphere.type = Marker.SPHERE
            sphere.action = Marker.ADD
            sphere.pose.position = Point(x=X, y=Y, z=Z)
            sphere.pose.orientation = Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)
            sphere.scale = Vector3(x=0.012, y=0.012, z=0.012)  # Esfera de 12mm
            sphere.color = ColorRGBA(r=r, g=g, b=b, a=a)
            sphere.lifetime.sec = 1
            marker_list.append(sphere)
        else:
            marker_list.append({
                "id": marker_id,
                "type": "SPHERE",
                "ns": f"{ns_prefix}_centers",
                "position": (X, Y, Z),
                "color": (r, g, b, a)
            })
        marker_id += 1

        # --- Marcador 2: Seta de Aproximação / Vetor Normal de Superfície ---
        if target.status == "READY_FOR_DISASSEMBLY":
            arrow_len = 0.040  # 40mm
            start_x, start_y, start_z = X + nx * arrow_len, Y + ny * arrow_len, Z + nz * arrow_len
            
            if has_ros2_msgs:
                arrow = Marker()
                arrow.header.frame_id = frame_id
                arrow.ns = f"{ns_prefix}_normals"
                arrow.id = marker_id
                arrow.type = Marker.ARROW
                arrow.action = Marker.ADD
                arrow.points = [
                    Point(x=start_x, y=start_y, z=start_z),
                    Point(x=X, y=Y, z=Z)
                ]
                arrow.scale = Vector3(x=0.003, y=0.006, z=0.008)
                arrow.color = ColorRGBA(r=1.0, g=0.0, b=1.0, a=0.90)  # Magenta
                arrow.lifetime.sec = 1
                marker_list.append(arrow)
            else:
                marker_list.append({
                    "id": marker_id,
                    "type": "ARROW",
                    "ns": f"{ns_prefix}_normals",
                    "start": (start_x, start_y, start_z),
                    "end": (X, Y, Z),
                    "color": (1.0, 0.0, 1.0, 0.90)
                })
            marker_id += 1

        # --- Marcador 3: Rótulo de Texto 3D (Ferramenta & Status) ---
        text_str = f"#{target.target_id} {cls_name.upper()}"
        if target.status == "READY_FOR_DISASSEMBLY":
            text_str += f" [{target.recommended_tool}] {target.confidence * 100:.0f}%"

        if has_ros2_msgs:
            text = Marker()
            text.header.frame_id = frame_id
            text.ns = f"{ns_prefix}_labels"
            text.id = marker_id
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD
            text.pose.position = Point(x=X, y=Y, z=Z - 0.015)
            text.scale = Vector3(x=0.0, y=0.0, z=0.015)
            text.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.95)
            text.text = text_str
            text.lifetime.sec = 1
            marker_list.append(text)
        else:
            marker_list.append({
                "id": marker_id,
                "type": "TEXT_VIEW_FACING",
                "ns": f"{ns_prefix}_labels",
                "position": (X, Y, Z - 0.015),
                "text": text_str
            })
        marker_id += 1

    if has_ros2_msgs:
        marker_array = MarkerArray()
        marker_array.markers = marker_list
        return marker_array
    return marker_list
