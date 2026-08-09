# Autonomous E-Waste Screw Disassembly Robotic Vision & Control System (Fases 1 a 6)

Sistema robótico industrial completo de visão computacional, inteligência artificial, mapeamento tridimensional 3D (RGB-D), simulação física em Gazebo e controle cinemático MoveIt 2 com manipulador **Universal Robots UR5e** para desaparafusamento autônomo em reciclagem de lixo eletrônico (e-waste).

---

## 🎯 Arquitetura Integrada em 6 Fases

```
                        [ Câmera RGB-D: Intel RealSense D435i / Gazebo Plugin ]
                                                   │
                                                   ▼
                        [ Tópicos: /camera/color/image_raw & depth_raw ]
                                                   │
                                                   ▼
    ┌────────────────────────────────────────────────────────────────────────────────────────┐
    │              rclpy.lifecycle.LifecycleNode: ScrewDetectorLifecycleNode                 │
    ├────────────────────────────────────────────────────────────────────────────────────────┤
    │ CAMADA 1: FILTRO GEOMÉTRICO MATEMÁTICO (OpenCV + Sobel + Hough + Circularidade)        │
    │  - Extração rápida de candidatos circulares, NMS e cálculo de contraste/simetria       │
    │                                                                                        │
    │ CAMADA 2 & 3: REDE MULTI-TAREFA HÍBRIDA (ScrewPoseAndClassNet)                         │
    │  - Classificação em 5 classes + Regressão contínua de Pose 2D (θ e centro sub-pixel)  │
    │  - Execução acelerada em GPU via ONNX Runtime / TensorRT (FP16) (< 0.5ms)              │
    │                                                                                        │
    │ CAMADA 4: MAPEAMENTO 3D & ATITUDE DA PLACA (Pinhole + SVD + Tool Selector)             │
    │  - Retroprojeção (X, Y, Z) em metros + Vetor Normal n = (nx, ny, nz) via SVD           │
    │  - Mapeamento métrico da ranhura (mm) e seleção de ferramentas (PH1/PH2, T5-T10, etc.) │
    │                                                                                        │
    │ CAMADA 5: ROS2 LIFECYCLE & DOCKER (Aceleração Hardware + RViz2 Markers)                │
    │  - Gerenciamento de ciclo de vida, serviço sob demanda Trigger e containerização       │
    └──────────────────────────────────────────────┬─────────────────────────────────────────┘
                                                   │
                                /screw_detector/targets
                             (geometry_msgs/msg/PoseArray)
                                                   │
                                                   ▼
    ┌────────────────────────────────────────────────────────────────────────────────────────┐
    │ CAMADA 6: SIMULAÇÃO GAZEBO & CONTROLE MOVEIT 2 (screw_disassembly_sim)                 │
    ├────────────────────────────────────────────────────────────────────────────────────────┤
    │  - Célula de Trabalho: Manipulador Universal Robots UR5e + Parafusadeira Elétrica (TCP)│
    │  - Solvers: OMPL (RRTConnect) para espaço livre + Pilz Motion Planner (LIN) cartesiano │
    │  - Máquina de Estados FSM:                                                             │
    │     1. STATE_HOME ────────► Posição de observação global da PCB                        │
    │     2. STATE_INSPECT ─────► Disparo de inspeção síncrona                               │
    │     3. STATE_PRE_APPROACH ─► Deslocamento livre para offset +10cm na normal n          │
    │     4. STATE_CARTESIAN_APPROACH ─► Avanço linear de precisão com alinhamento theta     │
    │     5. STATE_UNSCREW_ACTION ────► Rotação CCW + Recuo linear sincronizado (1.5cm)      │
    │     6. STATE_RETRACT ─────► Retração de segurança (+15cm)                              │
    │     7. STATE_NEXT_TARGET ─► Próximo parafuso da fila ou retorno para STATE_HOME        │
    └──────────────────────────────────────────────┬─────────────────────────────────────────┘
                                                   │
                                                   ▼
                            [ MANIPULADOR ROBÓTICO UR5e EM OPERAÇÃO ]
```

---

## 🏷️ Matriz de Classes, Simetrias e Ferramental Mecânico

| Classe | Ranhura | Simetria | Domínio Angular | Ferramenta Mecânica | Torque |
|---|---|---|---|---|---|
| `phillips` | Cruz (+) | $90^\circ$ ($\pi/2$) | $[-45^\circ, +45^\circ]$ | `PH1` ($<3.5\text{mm}$), `PH2` ($\ge 3.5\text{mm}$) | `CCW` |
| `torx` | Estrela (*) | $60^\circ$ ($\pi/3$) | $[-30^\circ, +30^\circ]$ | `T5`, `T6`, `T8`, `T10` | `CCW` |
| `fenda` | Ranhura (-) | $180^\circ$ ($\pi$) | $[-90^\circ, +90^\circ]$ | `SL3` ($<3.2\text{mm}$), `SL4` ($\ge 3.2\text{mm}$) | `CCW` |
| `allen` | Hexagonal | $60^\circ$ ($\pi/3$) | $[-30^\circ, +30^\circ]$ | `H2` ($<2.2\text{mm}$), `H2.5` ($\ge 2.2\text{mm}$) | `CCW` |
| `non_screw` | Impostor | -- | $0.0^\circ$ | `NONE` | `NONE` |
| `uncertain` | Confiança $<60\%$ | -- | $0.0^\circ$ | `NONE` | `NONE` |

---

## 🚀 Execução em Ambiente ROS2 e MoveIt 2

### 1. Inicialização do Pipeline Completo no Gazebo + MoveIt 2 + Visão

```bash
# Build de todos os pacotes ROS2
cd ~/ros2_ws
colcon build --symlink-install
source install/setup.bash

# Lançamento da célula completa virtual
ros2 launch screw_disassembly_sim full_demo_sim.launch.py
```

### 2. Execução da Simulação Cinemática Standalone (Fase 6)

```bash
python demo_phase6.py
```

### 3. Deploy Industrial com Docker & NVIDIA GPU

```bash
cd docker
docker-compose up -d --build
```

---

## 🧪 Suíte de Testes Automatizados (48 Testes)

```bash
pytest -v
```

---

## 📊 Métricas Consolidadas do Sistema

- **Acurácia de Classificação:** **100.00%** no Test Set (1.500 amostras independentes).
- **Precisão Sub-pixel:** **0.347 px** de erro médio em relação ao centro real.
- **MAE de Orientação Angular da Ranhura:** **11.17°** (com canonicalização per-classe).
- **Estimação do Vetor Normal da Placa:** Recuperação exata do Roll ($-5.0^\circ$) e Pitch ($+6.0^\circ$) sob ruído gaussiano ($\sigma = 1.5\text{mm}$).
- **Planejamento de Trajetória MoveIt 2:** Interpolação cartesiana precisa com Pilz `LIN` e OMPL `RRTConnect` ($v_{\max} \le 0.5\text{ m/s}$).
- **Latência Multi-Tarefa:** **0.424 ms** em CPU (~2.360 FPS) e $< 0.2\text{ms}$ em TensorRT.
- **Footprint:** **47.345 parâmetros** (~189.4 KB em ONNX).
- **Testes Automatizados:** **48 testes no pytest com 100% de aprovação**.
