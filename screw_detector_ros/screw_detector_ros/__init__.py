"""
Pacote ROS2 screw_detector_ros: Nó gerenciável, marcadores RViz2 e inferência acelerada.
"""

from .rviz_markers import create_marker_array
from .screw_detector_node import ScrewDetectorLifecycleNode

__all__ = ["create_marker_array", "ScrewDetectorLifecycleNode"]
