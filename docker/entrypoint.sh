#!/bin/bash
set -e

# Carrega o ambiente ROS2 Humble e o Workspace Local
source "/opt/ros/humble/setup.bash"
if [ -f "/root/ros2_ws/install/setup.bash" ]; then
    source "/root/ros2_ws/install/setup.bash"
fi

exec "$@"
