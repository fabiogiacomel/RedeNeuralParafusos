"""
Nó Gerenciável ROS2 para Detecção, Estimação de Pose 3D e Geração de Targets Robóticos (LifecycleNode).
"""

import math
import os
import time
from typing import Any, List, Optional, Tuple
import cv2
import numpy as np

from screw_detector import (
    PinholeCameraModel,
    DetectorConfig,
    CandidateVisualizer,
    ScrewDisassemblyTarget,
    generate_disassembly_targets
)
from screw_detector.onnx_inference import ONNXRuntimeInference
from .rviz_markers import create_marker_array

# Importações condicionais para permitir execução/testes com ou sem rclpy instalado
try:
    import rclpy
    from rclpy.lifecycle import LifecycleNode, LifecyclePublisher, State, TransitionCallbackReturn
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
    from sensor_msgs.msg import Image, CameraInfo
    from geometry_msgs.msg import PoseArray, Pose, Point, Quaternion
    from visualization_msgs.msg import MarkerArray
    from std_srvs.srv import Trigger
    from cv_bridge import CvBridge
    HAS_RCLPY = True
except ImportError:
    HAS_RCLPY = False
    # Mock para testes unitários em ambientes sem ROS2 nativo
    class LifecycleNode:
        def __init__(self, node_name: str, **kwargs):
            self.node_name = node_name
        def get_logger(self):
            class Logger:
                def info(self, msg): print(f"[INFO] {msg}")
                def warn(self, msg): print(f"[WARN] {msg}")
                def error(self, msg): print(f"[ERROR] {msg}")
            return Logger()
        def declare_parameter(self, name, default): pass
        def get_parameter(self, name):
            class Param:
                def __init__(self, val): self.value = val
            return Param(None)

    class State:
        def __init__(self, state_id: int, label: str):
            self.state_id = state_id
            self.label = label

    class TransitionCallbackReturn:
        SUCCESS = 0
        FAILURE = 1
        ERROR = 2


class ScrewDetectorLifecycleNode(LifecycleNode):
    """
    Nó Gerenciável de Visão Robótica Industrial (ROS2 LifecycleNode).
    
    Estados do Ciclo de Vida:
    - Unconfigured -> Inactive (on_configure): Inicializa modelo TensorRT/CUDA, lê parâmetros e pré-aloca buffers.
    - Inactive -> Active (on_activate): Ativa os publishers e se inscreve nos tópicos de imagem RGB-D da câmera.
    - Active -> Inactive (on_deactivate): Pausa a publicação sem descarregar a GPU.
    - Inactive -> Unconfigured (on_cleanup): Libera a memória VRAM da GPU e reseta conexões.
    """

    def __init__(self, node_name: str = "screw_detector_node", **kwargs):
        super().__init__(node_name, **kwargs)
        self.bridge = CvBridge() if HAS_RCLPY else None
        
        # Parâmetros e estados internos
        self.camera_model = PinholeCameraModel()
        self.detector_config = DetectorConfig()
        self.onnx_inference: Optional[ONNXRuntimeInference] = None
        self.latest_rgb: Optional[np.ndarray] = None
        self.latest_depth: Optional[np.ndarray] = None
        self.latest_camera_info: Optional[Any] = None

        # Interfaces ROS2
        self.targets_pub = None
        self.markers_pub = None
        self.debug_image_pub = None
        self.rgb_sub = None
        self.depth_sub = None
        self.camera_info_sub = None
        self.trigger_service = None

        self.get_logger().info(f"Nó '{node_name}' instanciado no estado Unconfigured.")

    # ----------------------------------------------------------------------------------
    # Transições de Ciclo de Vida do LifecycleNode
    # ----------------------------------------------------------------------------------

    def on_configure(self, state: State) -> TransitionCallbackReturn:
        """
        Lê parâmetros, carrega modelo ONNX/TensorRT na GPU e pré-aloca buffers.
        """
        self.get_logger().info("Transição: on_configure -> Inicializando backend de inferência...")

        # Declaração e leitura de parâmetros
        self.declare_parameter("color_topic", "/camera/color/image_raw")
        self.declare_parameter("depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter("camera_info_topic", "/camera/camera_info")
        self.declare_parameter("onnx_model_path", "weights/screw_pose_classifier.onnx")
        self.declare_parameter("confidence_threshold", 0.60)
        self.declare_parameter("frame_id", "camera_color_optical_frame")
        self.declare_parameter("preferred_provider", "TensorRTExecutionProvider")
        self.declare_parameter("min_radius", 8)
        self.declare_parameter("max_radius", 50)
        self.declare_parameter("circularity_threshold", 0.65)

        self.color_topic = str(self.get_parameter("color_topic").value or "/camera/color/image_raw")
        self.depth_topic = str(self.get_parameter("depth_topic").value or "/camera/aligned_depth_to_color/image_raw")
        self.camera_info_topic = str(self.get_parameter("camera_info_topic").value or "/camera/camera_info")
        self.onnx_path = str(self.get_parameter("onnx_model_path").value or "weights/screw_pose_classifier.onnx")
        self.conf_threshold = float(self.get_parameter("confidence_threshold").value or 0.60)
        self.frame_id = str(self.get_parameter("frame_id").value or "camera_color_optical_frame")
        self.preferred_provider = str(self.get_parameter("preferred_provider").value or "TensorRTExecutionProvider")

        # Atualiza configurações geométricas
        self.detector_config = DetectorConfig(
            min_radius=int(self.get_parameter("min_radius").value or 8),
            max_radius=int(self.get_parameter("max_radius").value or 50),
            circularity_threshold=float(self.get_parameter("circularity_threshold").value or 0.65)
        )

        # Inicialização do Backend de Inferência ONNX Runtime
        try:
            if os.path.exists(self.onnx_path):
                self.onnx_inference = ONNXRuntimeInference(
                    onnx_model_path=self.onnx_path,
                    uncertainty_threshold=self.conf_threshold,
                    preferred_provider=self.preferred_provider
                )
                self.get_logger().info(f"Backend ONNX carregado com sucesso ({self.onnx_inference.active_provider}).")
            else:
                self.get_logger().warn(f"Arquivo ONNX não encontrado em '{self.onnx_path}'. Fallback para PyTorch.")
        except Exception as e:
            self.get_logger().warn(f"Aviso na inicialização do ONNX Runtime: {e}. Utilizando backend PyTorch.")

        # Criação dos LifecyclePublishers (permanecem inativos até on_activate)
        if HAS_RCLPY:
            self.targets_pub = self.create_lifecycle_publisher(PoseArray, "/screw_detector/targets", 10)
            self.markers_pub = self.create_lifecycle_publisher(MarkerArray, "/screw_detector/markers", 10)
            self.debug_image_pub = self.create_lifecycle_publisher(Image, "/screw_detector/debug_image", 10)

        self.get_logger().info("Nó configurado com sucesso (Estado: Inactive).")
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: State) -> TransitionCallbackReturn:
        """
        Ativa os publishers, inscreve-se nos tópicos de imagem e habilita o serviço.
        """
        self.get_logger().info("Transição: on_activate -> Ativando publishers e assinaturas de tópicos...")

        if HAS_RCLPY:
            # Ativação dos Lifecycle Publishers
            self.targets_pub.on_activate()
            self.markers_pub.on_activate()
            self.debug_image_pub.on_activate()

            # Subscrições de Tópicos de Câmera
            self.rgb_sub = self.create_subscription(Image, self.color_topic, self._color_callback, 10)
            self.depth_sub = self.create_subscription(Image, self.depth_topic, self._depth_callback, 10)
            self.camera_info_sub = self.create_subscription(CameraInfo, self.camera_info_topic, self._camera_info_callback, 10)

            # Serviço de Inspeção sob Demanda (One-shot Inspection)
            self.trigger_service = self.create_service(Trigger, "/screw_detector/trigger_inspection", self._trigger_inspection_callback)

        self.get_logger().info("Nó ativo e pronto para inspeção (Estado: Active).")
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: State) -> TransitionCallbackReturn:
        """
        Desativa publishers e pausa o envio de mensagens mantendo a GPU pronta.
        """
        self.get_logger().info("Transição: on_deactivate -> Pausando publicação de tópicos...")
        if HAS_RCLPY:
            self.targets_pub.on_deactivate()
            self.markers_pub.on_deactivate()
            self.debug_image_pub.on_deactivate()
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: State) -> TransitionCallbackReturn:
        """
        Libera conexões, memória de buffers e destrói instâncias da GPU.
        """
        self.get_logger().info("Transição: on_cleanup -> Liberando recursos de GPU e conexões...")
        self.onnx_inference = None
        self.latest_rgb = None
        self.latest_depth = None
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: State) -> TransitionCallbackReturn:
        """
        Desligamento completo do nó.
        """
        self.get_logger().info("Transição: on_shutdown -> Encerrando nó.")
        return TransitionCallbackReturn.SUCCESS

    # ----------------------------------------------------------------------------------
    # Callbacks de Sensores e Processamento
    # ----------------------------------------------------------------------------------

    def _color_callback(self, msg: Any):
        """Recebe frames RGB da câmera."""
        if self.bridge:
            try:
                self.latest_rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            except Exception as e:
                self.get_logger().error(f"Erro ao decodificar imagem RGB: {e}")

    def _depth_callback(self, msg: Any):
        """Recebe frames de profundidade (aligned depth) em metros ou milímetros."""
        if self.bridge:
            try:
                depth_cv = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
                # Converte para metros se formato for uint16 (mm)
                if depth_cv.dtype == np.uint16:
                    self.latest_depth = (depth_cv.astype(np.float32) / 1000.0)
                else:
                    self.latest_depth = depth_cv.astype(np.float32)
            except Exception as e:
                self.get_logger().error(f"Erro ao decodificar mapa de profundidade: {e}")

    def _camera_info_callback(self, msg: Any):
        """Atualiza dinamicamente os parâmetros intrínsecos K a partir do CameraInfo."""
        K = msg.k
        self.camera_model = PinholeCameraModel(
            fx=float(K[0]),
            fy=float(K[4]),
            cx=float(K[2]),
            cy=float(K[5]),
            width=int(msg.width),
            height=int(msg.height)
        )

    def process_inspection(self, rgb_image: np.ndarray, depth_map_meters: np.ndarray) -> List[ScrewDisassemblyTarget]:
        """
        Executa a pipeline completa (Camadas 1, 2, 3 e 4) e publica nos tópicos ROS2 se ativo.
        """
        t0 = time.perf_counter()

        targets = generate_disassembly_targets(
            image_input=rgb_image,
            depth_map_meters=depth_map_meters,
            camera_model=self.camera_model,
            detector_config=self.detector_config,
            weights_path="weights/best_screw_pose_classifier.pth",
            uncertainty_threshold=self.conf_threshold
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ready_count = sum(1 for t in targets if t.status == "READY_FOR_DISASSEMBLY")
        self.get_logger().info(f"[+] Inspeção concluída em {elapsed_ms:.1f}ms -> {len(targets)} alvos ({ready_count} prontos para desmontagem).")

        # Publicação de Tópicos ROS2 (se ativo)
        if HAS_RCLPY and self.targets_pub and self.targets_pub.is_activated:
            self._publish_targets(targets)
            self._publish_markers(targets)
            self._publish_debug_image(rgb_image, targets)

        return targets

    def _publish_targets(self, targets: List[ScrewDisassemblyTarget]):
        """Publica a lista de poses 3D no formato PoseArray."""
        msg = PoseArray()
        msg.header.frame_id = self.frame_id
        msg.header.stamp = self.get_clock().now().to_msg()

        for t in targets:
            if t.status == "READY_FOR_DISASSEMBLY":
                p = Pose()
                p.position.x = float(t.position_3d_meters[0])
                p.position.y = float(t.position_3d_meters[1])
                p.position.z = float(t.position_3d_meters[2])

                from screw_detector.models_robot import euler_to_quaternion
                qx, qy, qz, qw = euler_to_quaternion(*t.orientation_euler_rad)
                p.orientation.x = float(qx)
                p.orientation.y = float(qy)
                p.orientation.z = float(qz)
                p.orientation.w = float(qw)
                msg.poses.append(p)

        self.targets_pub.publish(msg)

    def _publish_markers(self, targets: List[ScrewDisassemblyTarget]):
        """Publica os markers 3D para renderização no RViz2."""
        marker_array = create_marker_array(targets, frame_id=self.frame_id)
        if hasattr(marker_array, "markers"):
            self.markers_pub.publish(marker_array)

    def _publish_debug_image(self, rgb_image: np.ndarray, targets: List[ScrewDisassemblyTarget]):
        """Publica o frame de vídeo com os vetores 3D e informações anotadas."""
        annotated = CandidateVisualizer.draw_targets_3d(rgb_image, targets, self.camera_model)
        if self.bridge:
            img_msg = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
            img_msg.header.frame_id = self.frame_id
            img_msg.header.stamp = self.get_clock().now().to_msg()
            self.debug_image_pub.publish(img_msg)

    def _trigger_inspection_callback(self, request: Any, response: Any) -> Any:
        """Serviço Trigger sob demanda para o manipulador robótico."""
        if self.latest_rgb is None or self.latest_depth is None:
            response.success = False
            response.message = "Imagens da câmera ainda não disponíveis."
            return response

        targets = self.process_inspection(self.latest_rgb, self.latest_depth)
        ready_count = sum(1 for t in targets if t.status == "READY_FOR_DISASSEMBLY")
        response.success = True
        response.message = f"Inspeção realizada com sucesso: {ready_count} parafusos identificados para desmontagem."
        return response


def main(args=None):
    """Ponto de entrada principal do executável ROS2."""
    if not HAS_RCLPY:
        print("[!] rclpy não está instalado neste ambiente. Para executar o nó ROS2, utilize o container Docker.")
        return

    rclpy.init(args=args)
    node = ScrewDetectorLifecycleNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
