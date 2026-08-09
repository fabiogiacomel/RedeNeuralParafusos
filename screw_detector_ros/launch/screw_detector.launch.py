import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, RegisterEventHandler
from launch.events import matches_action
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode
from launch_ros.events.lifecycle import ChangeState
import lifecycle_msgs.msg


def generate_launch_description():
    pkg_dir = get_package_share_directory("screw_detector_ros")
    default_params_file = os.path.join(pkg_dir, "config", "params.yaml")

    params_file_arg = DeclareLaunchArgument(
        "params_file",
        default_value=default_params_file,
        description="Caminho para o arquivo de parâmetros YAML do screw_detector_node."
    )

    autostart_arg = DeclareLaunchArgument(
        "autostart",
        default_value="true",
        description="Se verdadeiro, transiciona automaticamente o nó para o estado Active."
    )

    # Definição do LifecycleNode
    screw_detector_node = LifecycleNode(
        package="screw_detector_ros",
        executable="screw_detector_node",
        name="screw_detector_node",
        namespace="",
        parameters=[LaunchConfiguration("params_file")],
        output="screen"
    )

    # Evento de auto-transição: Unconfigured -> Inactive (Configure)
    configure_event = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=matches_action(screw_detector_node),
            transition_id=lifecycle_msgs.msg.Transition.TRANSITION_CONFIGURE,
        )
    )

    # Evento de auto-transição: Inactive -> Active (Activate)
    activate_event = EmitEvent(
        event=ChangeState(
            lifecycle_node_matcher=matches_action(screw_detector_node),
            transition_id=lifecycle_msgs.msg.Transition.TRANSITION_ACTIVATE,
        )
    )

    return LaunchDescription([
        params_file_arg,
        autostart_arg,
        screw_detector_node,
        configure_event,
        activate_event
    ])
