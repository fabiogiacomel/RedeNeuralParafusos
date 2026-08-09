import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, Command
from launch_ros.actions import Node


def generate_launch_description():
    pkg_dir = get_package_share_directory("screw_disassembly_sim")
    world_file = os.path.join(pkg_dir, "worlds", "e_waste_cell.world")
    xacro_file = os.path.join(pkg_dir, "urdf", "ur5e_cell.urdf.xacro")

    # Inicia o servidor e cliente do Gazebo
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("gazebo_ros"), "launch", "gazebo.launch.py")
        ),
        launch_arguments={"world": world_file}.items()
    )

    # Publicador de Estado do Robô (robot_state_publisher)
    robot_description_content = Command(["xacro ", xacro_file])
    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        output="screen",
        parameters=[{"robot_description": robot_description_content}]
    )

    # Spawn do robô no Gazebo
    spawn_entity = Node(
        package="gazebo_ros",
        executable="spawn_entity.py",
        arguments=["-topic", "robot_description", "-entity", "ur5e_disassembly_cell", "-z", "0.0"],
        output="screen"
    )

    return LaunchDescription([
        gazebo_launch,
        robot_state_publisher,
        spawn_entity
    ])
