"""
Modelos de dados para interface robótica e controladores industriais (ROS2 / MoveIt).
"""

from dataclasses import dataclass, asdict
import json
import math
import time
from typing import Any, Dict, Optional, Tuple


def euler_to_quaternion(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
    """
    Converte ângulos de Euler (Roll, Pitch, Yaw) em radianos para Quatérnion (qx, qy, qz, qw).
    """
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy

    return round(qx, 5), round(qy, 5), round(qz, 5), round(qw, 5)


@dataclass
class ScrewDisassemblyTarget:
    """
    Alvo 3D de desparafusamento para controle cinemático do braço robótico.
    """
    target_id: int
    candidate_class: str                               # "phillips", "torx", "fenda", "allen", "non_screw", "uncertain"
    confidence: float                                  # Confiança da rede neural [0.0, 1.0]
    position_3d_meters: Tuple[float, float, float]     # (X, Y, Z) em metros no referencial da câmera
    orientation_euler_rad: Tuple[float, float, float]  # (Roll, Pitch, Yaw/Theta) em radianos
    surface_normal: Tuple[float, float, float]         # Vetor normal unitário (nx, ny, nz)
    recommended_tool: str                              # "PH1", "PH2", "T8", "SL3", "H2", "NONE"
    torque_direction: str                              # "CCW" para extração, "NONE"
    status: str                                        # "READY_FOR_DISASSEMBLY", "UNCERTAIN", "NON_SCREW"

    def to_ros_message(self, frame_id: str = "camera_color_optical_frame") -> Dict[str, Any]:
        """
        Serializa o alvo no formato padrão ROS2 `geometry_msgs/PoseStamped` com metadados de processo.
        
        Args:
            frame_id: Nome do frame de coordenadas da câmera RGB-D no tf2 do ROS.
            
        Returns:
            dict: Dicionário compatível com mensagens ROS2 / JSON API.
        """
        qx, qy, qz, qw = euler_to_quaternion(
            self.orientation_euler_rad[0],
            self.orientation_euler_rad[1],
            self.orientation_euler_rad[2]
        )

        now = time.time()
        sec = int(now)
        nanosec = int((now - sec) * 1e9)

        return {
            "header": {
                "stamp": {"sec": sec, "nanosec": nanosec},
                "frame_id": frame_id
            },
            "target_id": self.target_id,
            "status": self.status,
            "screw_class": self.candidate_class,
            "confidence": round(float(self.confidence), 4),
            "pose": {
                "position": {
                    "x": self.position_3d_meters[0],
                    "y": self.position_3d_meters[1],
                    "z": self.position_3d_meters[2]
                },
                "orientation": {
                    "x": qx,
                    "y": qy,
                    "z": qz,
                    "w": qw
                }
            },
            "surface_normal": {
                "nx": round(self.surface_normal[0], 4),
                "ny": round(self.surface_normal[1], 4),
                "nz": round(self.surface_normal[2], 4)
            },
            "disassembly_command": {
                "tool_type": self.recommended_tool,
                "torque_direction": self.torque_direction,
                "approach_vector": [-self.surface_normal[0], -self.surface_normal[1], -self.surface_normal[2]]
            }
        }

    def to_dict(self) -> Dict[str, Any]:
        """Converte o alvo em dicionário serializável."""
        return {
            "target_id": self.target_id,
            "candidate_class": self.candidate_class,
            "confidence": round(float(self.confidence), 4),
            "position_3d_meters": {
                "x": round(self.position_3d_meters[0], 4),
                "y": round(self.position_3d_meters[1], 4),
                "z": round(self.position_3d_meters[2], 4)
            },
            "orientation_euler_deg": {
                "roll": round(math.degrees(self.orientation_euler_rad[0]), 2),
                "pitch": round(math.degrees(self.orientation_euler_rad[1]), 2),
                "yaw": round(math.degrees(self.orientation_euler_rad[2]), 2)
            },
            "surface_normal": [round(float(v), 4) for v in self.surface_normal],
            "recommended_tool": self.recommended_tool,
            "torque_direction": self.torque_direction,
            "status": self.status
        }

    def to_json(self, indent: int = 2) -> str:
        """Retorna representação JSON formatada."""
        return json.dumps(self.to_dict(), indent=indent)

    def __repr__(self) -> str:
        pos_str = f"({self.position_3d_meters[0]:.3f}, {self.position_3d_meters[1]:.3f}, {self.position_3d_meters[2]:.3f})m"
        yaw_deg = math.degrees(self.orientation_euler_rad[2])
        return (
            f"ScrewDisassemblyTarget(id={self.target_id}, "
            f"class={self.candidate_class.upper()}, "
            f"tool={self.recommended_tool}, "
            f"pos={pos_str}, "
            f"yaw={yaw_deg:+.1f}°, "
            f"status={self.status})"
        )
