"""
Nó Orquestrador de Desmontagem Autônoma e Máquina de Estados FSM com MoveIt 2.
"""

import math
import time
from typing import Any, Dict, List, Optional, Tuple

from screw_detector.models_robot import ScrewDisassemblyTarget
from .motion_primitives import (
    compute_pre_approach_pose,
    compute_approach_pose,
    compute_unscrew_linear_path,
    compute_retract_pose
)

try:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import PoseArray, PoseStamped
    from std_srvs.srv import Trigger
    HAS_RCLPY = True
except ImportError:
    HAS_RCLPY = False
    class Node:
        def __init__(self, node_name: str, **kwargs):
            self.node_name = node_name
        def get_logger(self):
            class Logger:
                def info(self, msg): print(f"[INFO] {msg}")
                def warn(self, msg): print(f"[WARN] {msg}")
                def error(self, msg): print(f"[ERROR] {msg}")
            return Logger()


class DisassemblyExecutorNode(Node):
    """
    Orquestrador de Desmontagem Autônoma com Máquina de Estados FSM.
    
    Estados do Ciclo de Desmontagem:
    1. STATE_HOME: Posição de observação global da PCB.
    2. STATE_INSPECT: Disparo de inspeção e recebimento dos alvos 3D.
    3. STATE_PRE_APPROACH: Movimento livre até 10cm recuado na normal da superfície.
    4. STATE_CARTESIAN_APPROACH: Avanço linear de precisão com alinhamento angular.
    5. STATE_UNSCREW_ACTION: Rotação CCW da chave com recuo linear de rosca (1.5cm).
    6. STATE_RETRACT: Retração de segurança (15cm) para fora da carcaça.
    7. STATE_NEXT_TARGET: Seleção do próximo parafuso ou retorno a STATE_HOME.
    """

    STATE_IDLE = "STATE_IDLE"
    STATE_HOME = "STATE_HOME"
    STATE_INSPECT = "STATE_INSPECT"
    STATE_PRE_APPROACH = "STATE_PRE_APPROACH"
    STATE_CARTESIAN_APPROACH = "STATE_CARTESIAN_APPROACH"
    STATE_UNSCREW_ACTION = "STATE_UNSCREW_ACTION"
    STATE_RETRACT = "STATE_RETRACT"
    STATE_NEXT_TARGET = "STATE_NEXT_TARGET"
    STATE_COMPLETED = "STATE_COMPLETED"

    def __init__(self, node_name: str = "disassembly_executor_node", **kwargs):
        super().__init__(node_name, **kwargs)
        self.current_state = self.STATE_IDLE
        self.targets_queue: List[ScrewDisassemblyTarget] = []
        self.active_target: Optional[ScrewDisassemblyTarget] = None
        self.completed_targets: List[int] = []
        self.execution_log: List[Dict[str, Any]] = []

        # Pose Home padrão (Observação)
        self.home_pose = {
            "position": (0.0, -0.30, 0.45),
            "orientation": (0.0, 0.7071, 0.0, 0.7071)
        }

        self.get_logger().info(f"Nó '{node_name}' inicializado no estado {self.current_state}.")

    def load_targets(self, targets: List[ScrewDisassemblyTarget]):
        """Carrega a fila de alvos recebidos da visão computacional."""
        self.targets_queue = [t for t in targets if t.status == "READY_FOR_DISASSEMBLY"]
        self.get_logger().info(f"Fila carregada com {len(self.targets_queue)} parafusos prontos para desaparafusamento.")

    def run_disassembly_cycle(self) -> Dict[str, Any]:
        """
        Executa a máquina de estados completa para todos os parafusos da fila.
        """
        self.current_state = self.STATE_HOME
        self.execution_log = []
        start_time = time.time()

        self.get_logger().info("=== INICIANDO CICLO DE DESMONTAGEM AUTÔNOMA ===")
        self._record_step(self.STATE_HOME, "Robô na posição de observação global", self.home_pose)

        self.current_state = self.STATE_INSPECT
        self._record_step(self.STATE_INSPECT, f"Inspeção concluída -> {len(self.targets_queue)} parafusos na fila", None)

        target_idx = 0
        while self.targets_queue:
            target_idx += 1
            self.active_target = self.targets_queue.pop(0)
            t = self.active_target
            yaw_rad = t.orientation_euler_rad[2]

            self.get_logger().info(f"\n--- Processando Parafuso #{t.target_id} [{t.candidate_class.upper()} - {t.recommended_tool}] ---")

            # 1. Pré-Aproximação (-10cm na normal)
            self.current_state = self.STATE_PRE_APPROACH
            pre_pose = compute_pre_approach_pose(
                target_position=t.position_3d_meters,
                surface_normal=t.surface_normal,
                yaw_theta_rad=yaw_rad,
                retreat_distance_m=0.10
            )
            self._record_step(
                self.STATE_PRE_APPROACH,
                f"Parafuso #{t.target_id}: Movimento livre para pré-aproximação (offset +10cm)",
                pre_pose
            )

            # 2. Aproximação Cartesiana Linear (Pilz LIN / Avanço reto)
            self.current_state = self.STATE_CARTESIAN_APPROACH
            app_pose = compute_approach_pose(
                target_position=t.position_3d_meters,
                surface_normal=t.surface_normal,
                yaw_theta_rad=yaw_rad
            )
            self._record_step(
                self.STATE_CARTESIAN_APPROACH,
                f"Parafuso #{t.target_id}: Avanço linear cartesiano de precisão (alinhamento theta={math.degrees(yaw_rad):+.1f}°)",
                app_pose
            )

            # 3. Extração Sincronizada (Torque CCW + Recuo 1.5cm)
            self.current_state = self.STATE_UNSCREW_ACTION
            unscrew_path = compute_unscrew_linear_path(
                target_position=t.position_3d_meters,
                surface_normal=t.surface_normal,
                yaw_theta_rad=yaw_rad,
                unscrew_depth_m=0.015,
                steps=8
            )
            self._record_step(
                self.STATE_UNSCREW_ACTION,
                f"Parafuso #{t.target_id}: Extração com torque {t.torque_direction} e recuo de 1.5cm ({len(unscrew_path)} waypoints)",
                {"waypoints": unscrew_path, "tool": t.recommended_tool, "torque": t.torque_direction}
            )

            # 4. Retração de Segurança (-15cm)
            self.current_state = self.STATE_RETRACT
            retract_pose = compute_retract_pose(
                target_position=t.position_3d_meters,
                surface_normal=t.surface_normal,
                yaw_theta_rad=yaw_rad,
                retract_distance_m=0.15
            )
            self._record_step(
                self.STATE_RETRACT,
                f"Parafuso #{t.target_id}: Retração de segurança concluída (+15cm)",
                retract_pose
            )
            self.completed_targets.append(t.target_id)

            # 5. Próximo Alvo
            self.current_state = self.STATE_NEXT_TARGET

        # Retorno à Home
        self.current_state = self.STATE_HOME
        self._record_step(self.STATE_HOME, "Retorno à posição Home de observação", self.home_pose)

        self.current_state = self.STATE_COMPLETED
        total_time = time.time() - start_time
        summary = {
            "status": "COMPLETED",
            "total_screws_removed": len(self.completed_targets),
            "removed_ids": self.completed_targets,
            "total_execution_time_s": round(total_time, 2),
            "steps_count": len(self.execution_log),
            "log": self.execution_log
        }
        self.get_logger().info(f"=== CICLO CONCLUÍDO: {len(self.completed_targets)} parafusos removidos com sucesso em {total_time:.2f}s ===")
        return summary

    def _record_step(self, state: str, description: str, data: Any):
        """Registra um passo de execução na timeline."""
        step_entry = {
            "timestamp": round(time.time(), 3),
            "state": state,
            "description": description,
            "data": data
        }
        self.execution_log.append(step_entry)
        self.get_logger().info(f"[{state}] {description}")
