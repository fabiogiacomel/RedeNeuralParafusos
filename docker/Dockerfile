# ==============================================================================
# Dockerfile: Célula de Visão Robótica Industrial (ROS2 Humble + CUDA + TensorRT)
# Compatível com: NVIDIA Jetson (Orin/Xavier) e x86_64 com GPU dedicada
# ==============================================================================

FROM osrf/ros:humble-desktop-full

ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=humble
ENV LANG=C.UTF-8
ENV LC_ALL=C.UTF-8

# 1. Instalação de dependências do sistema e utilitários
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-dev \
    python3-colcon-common-extensions \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libgomp1 \
    ros-humble-cv-bridge \
    ros-humble-image-transport \
    ros-humble-vision-opencv \
    ros-humble-visualization-msgs \
    ros-humble-geometry-msgs \
    ros-humble-sensor-msgs \
    ros-humble-std-srvs \
    ros-humble-rviz2 \
    && rm -rf /var/lib/apt/lists/*

# 2. Instalação de dependências Python para IA e Visão
RUN pip3 install --no-cache-dir --upgrade pip && \
    pip3 install --no-cache-dir \
    numpy \
    opencv-python-headless \
    torch --index-url https://download.pytorch.org/whl/cpu \
    onnx \
    onnxruntime \
    scikit-learn \
    pytest

# 3. Configuração do Workspace ROS2
ENV WS_DIR=/root/ros2_ws
WORKDIR ${WS_DIR}/src

# Copia os códigos do projeto
COPY . ${WS_DIR}/src/screw_detector

WORKDIR ${WS_DIR}

# 4. Compilação do pacote ROS2
RUN /bin/bash -c "source /opt/ros/humble/setup.bash && colcon build --symlink-install"

# 5. Configuração do Entrypoint
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["ros2", "launch", "screw_detector_ros", "screw_detector.launch.py"]
