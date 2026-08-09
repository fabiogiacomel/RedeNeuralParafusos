import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.substitutions import Command


def generate_launch_description():
    pkg_dir = get_package_share_directory("screw_disassembly_sim")
    xacro_file = os.path.join(pkg_dir, "urdf", "ur5e_cell.urdf.xacro")
    moveit_params_file = os.path.join(pkg_dir, "config", "moveit_params.yaml")
    joint_limits_file = os.path.join(pkg_dir, "config", "joint_limits.yaml")

    robot_description = {"robot_description": Command(["xacro ", xacro_file])}

    # Nó MoveGroup do MoveIt 2
    move_group_node = Node(
        package="moveit_ros_move_group",
        executable="move_group",
        output="screen",
        parameters=[
            robot_description,
            moveit_params_file,
            joint_limits_file,
            {"use_sim_time": True}
        ]
    )

    # Visualização RViz2 com configuração MoveIt
    rviz_node = Node(
        package="rviz2",
        executable="rviz2",
        output="screen",
        parameters=[robot_description, {"use_sim_time": True}]
    )

    return LaunchDescription([
        move_group_node,
        rviz_node
    ])
