import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    sim_pkg = get_package_share_directory("screw_disassembly_sim")
    detector_pkg = get_package_share_directory("screw_detector_ros")

    # 1. Simulação Gazebo com Robô e PCB
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(sim_pkg, "launch", "gazebo_cell.launch.py"))
    )

    # 2. MoveIt 2 + RViz2
    moveit_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(sim_pkg, "launch", "moveit_execution.launch.py"))
    )

    # 3. Nó de Visão Computacional (LifecycleNode do screw_detector_ros)
    vision_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(detector_pkg, "launch", "screw_detector.launch.py"))
    )

    # 4. Executor de Desmontagem Autônoma (FSM)
    executor_node = Node(
        package="screw_disassembly_sim",
        executable="disassembly_executor_node",
        name="disassembly_executor_node",
        output="screen"
    )

    return LaunchDescription([
        gazebo_launch,
        moveit_launch,
        vision_launch,
        executor_node
    ])
