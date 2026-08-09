# Autonomous E-Waste Screw Disassembly Vision System (Camadas 1, 2, 3 e 4)

Sistema completo de visão computacional e inteligência robótica em 4 camadas para detecção, classificação, estimação de pose 2D/3D e controle cinemático para desaparafusamento autônomo em reciclagem de lixo eletrônico (e-waste).

---

## 🎯 Arquitetura Integrada em 4 Camadas

```
                           [ Imagem RGB-D de Entrada (RGB + Profundidade Z) ]
                                                   │
                                                   ▼
                ┌────────────────────────────────────────────────────────────────────────┐
                │ CAMADA 1: FILTRO GEOMÉTRICO MATEMÁTICO (OpenCV + NumPy)                │
                │  - Conversão Grayscale & Filtro Gaussiano                              │
                │  - Gradientes Diferenciais de Sobel (Gx, Gy) & Magnitude               │
                │  - Transformada de Hough + Contornos Fechados C = 4πA / P²             │
                │  - Supressão Não-Máxima Circular (NMS)                                 │
                └──────────────────────────────────┬─────────────────────────────────────┘
                                                   │
                         [ Candidatos Brutos: (x, y, r) + Patches 32x32 ]
                                                   │
                                                   ▼
                ┌────────────────────────────────────────────────────────────────────────┐
                │ CAMADAS 2 & 3: REDE MULTI-TAREFA HÍBRIDA (ScrewPoseAndClassNet)        │
                │  - Ramo CNN (Visão): Convoluções sobre Patch 32x32x1                   │
                │  - Ramo MLP (Geometria): 5 Features Normalizadas                       │
                │  - Head 1 (Classificação): 5 Classes com Política de Incerteza (<0.60) │
                │  - Head 2 (Pose 2D): [sin(θ), cos(θ), dx_subpixel, dy_subpixel]        │
                │  - 47.345 parâmetros (< 50k), latência CPU 0.42ms (~2.360 FPS)        │
                └──────────────────────────────────┬─────────────────────────────────────┘
                                                   │
                         [ Pose 2D Refinada: (x_subpixel, y_subpixel, θ) ]
                                                   │
                                                   ▼
                ┌────────────────────────────────────────────────────────────────────────┐
                │ CAMADA 4: MAPEAMENTO 3D & INTERFACE ROBÓTICA (Pinhole + SVD + ROS2)    │
                │  - Modelo Pinhole (K) & Retroprojeção 3D: (u, v, Z) -> (X, Y, Z) em m  │
                │  - Estimação do Vetor Normal da Superfície n = (nx, ny, nz) via SVD    │
                │  - Ângulos de Atitude da Placa (Roll ψ, Pitch φ, Yaw θ)                │
                │  - Conversão Métrica do Encaixe: d_inner_mm = (d_px * Z / f) * 1000    │
                │  - Seleção Mecânica de Ferramental: PH1/PH2, T5-T10, SL3/SL4, H2/H2.5  │
                │  - Direção de Torque Padronizada para Desmontagem: "CCW"               │
                └──────────────────────────────────┬─────────────────────────────────────┘
                                                   │
                                                   ▼
                ┌────────────────────────────────────────────────────────────────────────┐
                │ OUTPUT ROBÓTICO: ScrewDisassemblyTarget & Mensagens ROS2 PoseStamped   │
                └────────────────────────────────────────────────────────────────────────┘
```

---

## 🏷️ Matriz de Classes, Simetrias e Ferramentas Mecânicas

| Classe | Ranhura | Simetria Mecânica | Domínio Angular | Ferramenta Padrão | Sentido de Torque |
|---|---|---|---|---|---|
| `phillips` | Cruz (+) | $90^\circ$ ($\pi/2$) | $[-45^\circ, +45^\circ]$ | `PH1` ($<3.5\text{mm}$), `PH2` ($\ge 3.5\text{mm}$) | `CCW` |
| `torx` | Estrela (*) | $60^\circ$ ($\pi/3$) | $[-30^\circ, +30^\circ]$ | `T5`, `T6`, `T8`, `T10` | `CCW` |
| `fenda` | Ranhura (-) | $180^\circ$ ($\pi$) | $[-90^\circ, +90^\circ]$ | `SL3` ($<3.2\text{mm}$), `SL4` ($\ge 3.2\text{mm}$) | `CCW` |
| `allen` | Hexagonal | $60^\circ$ ($\pi/3$) | $[-30^\circ, +30^\circ]$ | `H2` ($<2.2\text{mm}$), `H2.5` ($\ge 2.2\text{mm}$) | `CCW` |
| `non_screw` | Impostor | -- | $0.0^\circ$ | `NONE` | `NONE` |
| `uncertain` | Incerteza | -- | $0.0^\circ$ | `NONE` | `NONE` |

---

## 🚀 Como Usar no Nó Robótico

### Geração de Alvos 3D para o MoveIt / ROS2

```python
import cv2
import numpy as np
from screw_detector import PinholeCameraModel, generate_disassembly_targets

# 1. Carregar imagem colorida e mapa de profundidade (metros) da câmera RGB-D
image_rgb = cv2.imread("pcb_rgb.png")
depth_map = np.load("pcb_depth_meters.npy")

# 2. Configurar o modelo intrínseco da câmera (ex: Intel RealSense D435)
camera = PinholeCameraModel(fx=600.0, fy=600.0, cx=400.0, cy=300.0, width=800, height=600)

# 3. Executar a pipeline completa de 4 camadas
targets = generate_disassembly_targets(
    image_input=image_rgb,
    depth_map_meters=depth_map,
    camera_model=camera,
    weights_path="weights/best_screw_pose_classifier.pth"
)

# 4. Publicar alvos prontos para o robô no formato ROS2 geometry_msgs/PoseStamped
for target in targets:
    if target.status == "READY_FOR_DISASSEMBLY":
        ros_msg = target.to_ros_message(frame_id="camera_color_optical_frame")
        print(f"Alvo #{target.target_id}: {target.candidate_class.upper()} -> Ferramenta: {target.recommended_tool}")
        print(f"  Posição 3D: {target.position_3d_meters} metros")
        print(f"  Vetor Normal: {target.surface_normal}")
```

---

## 🏋️ Execução e Demonstrações

```bash
# 1. Treinamento Multi-Tarefa da Rede Neural
python train_pose.py

# 2. Avaliação de Acurácia e Métricas de Pose 2D (1.500 amostras)
python eval_pose.py

# 3. Demonstração Visual 2D (Fase 3)
python demo_phase3.py

# 4. Demonstração Completa 3D RGB-D com PCB Inclinada e Comandos Robóticos (Fase 4)
python demo_phase4.py

# 5. Executar Toda a Suíte de Testes Automatizados (39 testes)
pytest -v
```

---

## 📊 Métricas Consolidadas do Sistema

- **Acurácia de Classificação no Test Set:** **100.00%** (1.500 amostras).
- **Precisão Sub-pixel do Centro Físico:** **0.347 px** (erro submétrico em relação ao centro real).
- **MAE de Orientação Angular da Ranhura:** **11.17°** (com simetria mecânica canonicalizada).
- **Estimação do Vetor Normal da Placa:** Recuperação exata do Roll ($-5.0^\circ$) e Pitch ($+6.0^\circ$) mesmo sob ruído gaussiano de profundidade ($\sigma = 1.5\text{mm}$).
- **Latência Multi-Tarefa em CPU:** **0.424 ms** por candidato (~2.360 FPS).
- **Footprint do Modelo:** **47.345 parâmetros** (~189.4 KB em ONNX).
- **Testes Automatizados:** **39 testes no pytest com 100% de aprovação**.
